#src/fidelity_controller.py
"""ABB 保真控制接口: 独立封装, 供调整/改写后的训练环境直接接入。

定位: 控制器层的独立交付物。不 import 任何 env 模块、不依赖 RobotController,
自带三件能力:
  1. 逐轴位置环驱动, 速度/力矩钳制取自 drive profile(physics_profiles.py)
  2. 轴速感知插值调度: 目标速度本身不超轴限速(执行侧硬钳制的诚实路径)
  3. 挥拍三段(approach/swing/follow)拼接规划

默认行为由 profile 决定; legacy profile(max_velocity=None)下插值不缩放,
逐轴驱动参数与主线 RobotController 写死值一致 —— 两轨并存, 主线零改动。

用法示意(未来 env 接入):
    ctrl = FidelitySwingController(robot_id, cid)
    plan = ctrl.plan_linear(q_start, q_end, num_steps)
    for i in range(plan.steps):
        ctrl.set_joint_positions(plan.targets[i])
        ...  # env 自己的物理步与裁决
"""
from dataclasses import dataclass
import math
from typing import List, Optional, Tuple, Union

import numpy as np
import pybullet as p

from src.physics_profiles import JointDriveProfile, resolve_profile

# q=0 姿态下各臂关节到拍心的静态杠杆臂长(与 physics_profiles.py 中
# ABB_AXIS_MAX_ACCEL_RAD_S2 的推导同源); 用于把 TCP 精度换算到关节噪声。
_TCP_LEVER_M = (0.644, 0.560, 0.531, 0.346, 0.213, 0.166)  # joint2..joint7


@dataclass
class PlanResult:
    """一段插值计划: 目标序列(每行一个 8 关节位姿)与元信息。

    exceeded_requested: 请求步数下目标速度会超轴限速, 已按轴速自动拉长。
    """
    targets: np.ndarray        # (N, 8), 行序 = [y_slide, x_slide, joint2..joint7]
    exceeded_requested: bool

    @property
    def steps(self) -> int:
        return int(self.targets.shape[0])


class FidelitySwingController:
    """ABB 保真控制器: 逐轴钳制位置环 + 轴速感知插值调度。

    joint 布局: 8 自由度为 2 滑轨 + 6 臂关节, 顺序与 URDF 可动关节一致
    (同主线 RobotController 的划分: 前 2 滑轨, 后 6 臂)。

    Args:
        robot_id: loadURDF 返回的机器人体 id。
        physics_client_id: pybullet 客户端 id。
        sim_time_step: 物理步长(插值调度按此折算每步时间)。
        profile: profile 名或 JointDriveProfile。默认 abb_fidelity_v1;
                 传 "legacy" 或 LEGACY_PROFILE 得到与主线写死驱动参数一致的
                 无钳制行为(插值不缩放)。
        noise_seed: 重复定位噪声随机种子; None=运行时随机。
    """

    def __init__(self, robot_id, physics_client_id, sim_time_step=1.0 / 240.0,
                 profile: Union[str, JointDriveProfile] = "abb_fidelity_v1",
                 noise_seed=None):
        self.robot_id = robot_id
        self.client_id = physics_client_id
        self.sim_time_step = sim_time_step
        self.profile = resolve_profile(profile)
        self._noise_rng = np.random.default_rng(noise_seed)
        # 路径精度跟踪滞后时间常数(每轴): τ_j = path_acc / (轴速·杠杆),
        # 使全速下 TCP 偏差峰值为手册值; None = 不建模。
        self._path_tau = None
        if self.profile.path_accuracy_tcp_m is not None:
            acc = float(self.profile.path_accuracy_tcp_m)
            tau = np.zeros(8)
            for j in range(8):
                if j < 2:
                    tau[j] = acc / max(self.profile.max_velocity[j], 1e-9)
                else:
                    tau[j] = acc / (max(self.profile.max_velocity[j], 1e-9)
                                    * _TCP_LEVER_M[j - 2])
            self._path_tau = tau
        self._last_target = None

        movable = [j for j in range(p.getNumJoints(
                        robot_id, physicsClientId=self.client_id))
                   if p.getJointInfo(robot_id, j,
                                     physicsClientId=self.client_id)[2]
                   in (p.JOINT_PRISMATIC, p.JOINT_REVOLUTE)]
        if len(movable) < 8:
            raise ValueError(f"URDF 可动关节数 {len(movable)} < 8, 不是 2滑轨+6臂布局")
        self.slider_joint_indices = movable[:2]
        self.arm_joint_indices = movable[2:8]
        self.controllable_joint_indices = movable[:8]
        self.joint_names = [
            p.getJointInfo(robot_id, j, physicsClientId=self.client_id)[1].decode()
            for j in self.controllable_joint_indices
        ]
        # IK 与速度模式需要的关节限位/休止数据
        info = [p.getJointInfo(robot_id, j, physicsClientId=self.client_id)
                for j in self.controllable_joint_indices]
        self.lower_limits = [i[8] for i in info]
        self.upper_limits = [i[9] for i in info]
        self.joint_ranges = [i[9] - i[8] for i in info]
        self.rest_poses = [0.0] * 8
        # 末端(TCP): 红胶皮 link 索引(与主线 RobotController 一致)
        name_to_link = {  # joint 索引处 child link 名
            p.getJointInfo(robot_id, j, physicsClientId=self.client_id)[12]
            .decode(): j
            for j in range(p.getNumJoints(robot_id,
                                          physicsClientId=self.client_id))}
        self.tcp_link_index = name_to_link.get("red_rubber_link", -1)
        # URDF 声明关节轴(局部系, 用于驱动侧摩擦/阻尼注入的 LINK_FRAME 力矩)
        self.urdf_axes = [
            p.getJointInfo(robot_id, j, physicsClientId=self.client_id)[13]
            for j in self.controllable_joint_indices]

    # ------------------------------------------------------------------
    # 1) 关节驱动(逐轴位置环, 速度/力矩钳制自 profile)
    # ------------------------------------------------------------------
    def get_joint_states(self):
        """返回 (位置, 速度) 两个 8 维 float 数组, 顺序 = joint_names。"""
        states = p.getJointStates(self.robot_id, self.controllable_joint_indices,
                                  physicsClientId=self.client_id)
        return (np.array([s[0] for s in states], dtype=float),
                np.array([s[1] for s in states], dtype=float))

    def _apply_joint_dissipative(self) -> None:
        """驱动侧摩擦/阻尼注入(P1-3): URDF <dynamics> 在 pybullet 3.2.7 不生效,
        关节实际零摩擦。按 profile 每步向关节局部轴施加 τ = -b·v − f·sign(v)
        (LINK_FRAME 外力矩, 不占 motor 通道)。低速死区避免库仑摩擦抖动。
        """
        prof = self.profile
        if prof.joint_damping is None and prof.joint_friction is None:
            return
        _, vel = self.get_joint_states()
        for i, j in enumerate(self.controllable_joint_indices):
            v = float(vel[i])
            tau = 0.0
            if prof.joint_damping is not None:
                tau -= prof.joint_damping[i] * v
            if prof.joint_friction is not None and abs(v) > 1e-3:
                tau -= prof.joint_friction[i] * math.copysign(1.0, v)
            if tau != 0.0:
                ax = self.urdf_axes[i]
                p.applyExternalTorque(
                    self.robot_id, j,
                    (ax[0] * tau, ax[1] * tau, ax[2] * tau),
                    flags=p.LINK_FRAME, physicsClientId=self.client_id)

    def _repeat_noise(self):
        """重复定位散布(位置模式指令侧): 手册 0.01 mm 精度按杠杆换算各轴 σ。

        以每步独立的目标噪声近似"同一指令的到达位置散布"(与运动状态无关,
        静止时同样存在 —— 这就是散布的语义; 见 docs/abb_controller_fidelity.md §3.4);
        legacy(repeat_accuracy_tcp_m=None)不注入。
        """
        acc = self.profile.repeat_accuracy_tcp_m
        if acc is None:
            return np.zeros(8)
        sigma = np.empty(8)
        sigma[:2] = acc                      # 滑轨直线运动: TCP 误差 = 平移误差
        sigma[2:] = [acc / r for r in _TCP_LEVER_M]
        return self._noise_rng.normal(0.0, sigma)

    def _path_lag(self, target_positions):
        """路径精度动态建模: 一阶跟踪滞后(指令速度 · τ, 反向)。

        参数 τ 由 1.03 mm / (轴速·杠杆) 标定, 使全速时 TCP 偏差峰值 ≈ 手册值;
        静止(指令速度≈0)时滞后趋零, 与运动无关的散布由 _repeat_noise 负责。
        """
        if self._path_tau is None or self._last_target is None:
            return np.zeros(len(target_positions))
        qd = (np.asarray(target_positions, float) - self._last_target) \
            / self.sim_time_step
        return -qd * self._path_tau

    def set_joint_positions(self, target_positions) -> None:
        prof = self.profile
        if len(target_positions) != len(self.controllable_joint_indices):
            raise ValueError(
                f"目标位姿长度 {len(target_positions)} != "
                f"可动关节数 {len(self.controllable_joint_indices)}")
        noise = self._repeat_noise() + self._path_lag(target_positions)
        for i, (j, tq) in enumerate(
                zip(self.controllable_joint_indices, target_positions)):
            kwargs = dict(
                bodyUniqueId=self.robot_id, jointIndex=j,
                controlMode=p.POSITION_CONTROL,
                targetPosition=float(tq) + float(noise[i]),
                force=prof.max_force[i], positionGain=prof.kp[i],
                velocityGain=prof.kd[i], physicsClientId=self.client_id)
            if prof.max_velocity is not None:
                kwargs["maxVelocity"] = prof.max_velocity[i]
            p.setJointMotorControl2(**kwargs)
        self._last_target = np.asarray(target_positions, float).copy()
        self._apply_joint_dissipative()

    def set_joint_velocities(self, target_velocities) -> None:
        """速度控制模式: 逐轴 VELOCITY_CONTROL, 目标速度钳制到轴速上限。

        force 取 profile.max_force(速度环在 force 充足下求解器可精确钳速,
        见 docs/abb_controller_fidelity.md §3; 腕部力钳语义走 P3-1 规划层)。
        legacy(max_velocity=None)不钳制, 目标速度原样下发。
        """
        prof = self.profile
        if len(target_velocities) != len(self.controllable_joint_indices):
            raise ValueError(
                f"目标速度长度 {len(target_velocities)} != 可动关节数 "
                f"{len(self.controllable_joint_indices)}")
        for i, j in enumerate(self.controllable_joint_indices):
            vd = float(target_velocities[i])
            if prof.max_velocity is not None:
                vd = max(-prof.max_velocity[i],
                         min(prof.max_velocity[i], vd))
            p.setJointMotorControl2(
                bodyUniqueId=self.robot_id, jointIndex=j,
                controlMode=p.VELOCITY_CONTROL, targetVelocity=vd,
                force=prof.max_force[i], physicsClientId=self.client_id)
        self._apply_joint_dissipative()

    def solve_ik(self, target_position, target_orientation) -> np.ndarray:
        """逆向 IK 模式: TCP(红胶皮)位姿 → 8 关节角(限位内, 带休止偏好)。

        返回与 plan 系列一致的 8 维目标位姿数组。IK 结果可接位置模式
        (plan_linear/execute)或速度模式(逐轴趋近)执行。
        """
        if self.tcp_link_index < 0:
            raise ValueError("URDF 缺少 red_rubber_link, 无法使用 IK 模式")
        sol = p.calculateInverseKinematics(
            bodyUniqueId=self.robot_id,
            endEffectorLinkIndex=self.tcp_link_index,
            targetPosition=list(target_position),
            targetOrientation=list(target_orientation),
            lowerLimits=self.lower_limits, upperLimits=self.upper_limits,
            jointRanges=self.joint_ranges, restPoses=self.rest_poses,
            maxNumIterations=100, physicsClientId=self.client_id)
        return np.asarray(sol[:8], dtype=float)

    # ------------------------------------------------------------------
    # 3) 奇异检测(腕部奇异规避, 工程预留)
    # ------------------------------------------------------------------
    def singularity_margin(self, q) -> float:
        """腕部奇异距离(rad): 球形腕轴对齐度 = min(|joint6|, π−|joint6|)。

        URDF joint6 ↔ ABB 轴5; 其角度为 0 或 ±π 时轴4 与轴6 共线, TCP
        姿态降 1 自由度(标准腕部奇异)。0 = 完全奇异; ABB 未公开奇异区半径,
        默认阈值取 10°。调用方(如 IK 模式接入方)拿到解后据此决定重解或
        交给规划层处理。
        """
        t = abs(float(q[5])) % math.pi
        return min(t, math.pi - t)

    def is_singular(self, q, threshold_rad=None) -> bool:
        threshold = (math.radians(10.0) if threshold_rad is None
                     else float(threshold_rad))
        return self.singularity_margin(q) < threshold

    # ------------------------------------------------------------------
    # 2) 轴速/加速度感知插值调度(P3-1: 梯形速度剖面)
    # ------------------------------------------------------------------
    def feasible_steps(self, q_start, q_end, v_start=None, v_end=None):
        """满足各轴 |Δq|/Δt <= vmax(且梯形剖面对 amax 可行的最短物理步数。

        v_start/v_end 为该轴段首尾速度(默认静止); 无加速度限制的 profile
        (max_accel=None)退化为纯轴速口径(None=不钳)。
        """
        vmax = self.profile.max_velocity
        if vmax is None:
            return None
        v0 = np.zeros(8) if v_start is None else np.asarray(v_start, float)
        v1 = np.zeros(8) if v_end is None else np.asarray(v_end, float)
        dq = np.asarray(q_end, float) - np.asarray(q_start, float)
        amax = self.profile.max_accel
        min_t = 0.0
        for j in range(8):
            if amax is None:
                need = abs(dq[j]) / (vmax[j] * self.sim_time_step)
                min_t = max(min_t, need * self.sim_time_step)
            else:
                t = _min_segment_time(abs(dq[j]), abs(v0[j]), abs(v1[j]),
                                      vmax[j], amax[j])
                min_t = max(min_t, t)
        return max(1, int(math.ceil(min_t / self.sim_time_step)))

    def plan_linear(self, q_start, q_end, num_steps: int,
                    v_start=None, v_end=None) -> PlanResult:
        """梯形速度剖面的一段插值; 请求时长不足时按轴速/轴加速度拉长。

        每轴在公共时长内做梯形剖面(加速-匀速-减速, 峰值 ≤ vmax、斜率 ≤ amax),
        段首尾速度由 v_start/v_end 约束(默认静止起止; None=自由端)。返回前按
        profile.corner_smooth_s 做拐角平滑(加速度斜坡化)。
        无加速度限制的 profile(max_accel=None)退化为纯线性插值(legacy 语义)。
        """
        raw = self._plan_linear_raw(q_start, q_end, num_steps,
                                    v_start=v_start, v_end=v_end)
        return PlanResult(targets=self.smooth_trajectory(raw.targets),
                          exceeded_requested=raw.exceeded_requested)

    def _plan_linear_raw(self, q_start, q_end, num_steps: int,
                         v_start=None, v_end=None) -> PlanResult:
        """原生梯形剖面(无拐角平滑), plan_linear / plan_swing 的内部基元。"""
        num_steps = max(1, int(num_steps))
        q0 = np.asarray(q_start, float)
        q1 = np.asarray(q_end, float)
        vmax = self.profile.max_velocity
        amax = self.profile.max_accel
        if amax is None or vmax is None:
            return self._plan_linear_naive(q0, q1, num_steps)

        v0 = np.zeros(8) if v_start is None else np.asarray(v_start, float)
        v1 = np.zeros(8) if v_end is None else np.asarray(v_end, float)
        dq = q1 - q0

        t_min = 0.0
        for j in range(8):
            t_j = _min_segment_time(abs(dq[j]), abs(v0[j]), abs(v1[j]),
                                    vmax[j], amax[j])
            t_min = max(t_min, t_j)
        t_req = num_steps * self.sim_time_step
        exceeded = bool(float(t_min) > t_req + 1e-12)
        T = max(t_min, t_req)
        N = int(math.ceil(T / self.sim_time_step))
        t_grid = (np.arange(N) + 1.0) / N * T   # 末步=全行程(与旧语义一致)

        targets = np.empty((N, 8))
        for j in range(8):
            d_j = abs(dq[j])
            if d_j <= 1e-9:
                # 零位移轴: 静态保持(不参与梯形, 避免剖面退化)
                targets[:, j] = q0[j]
                continue
            prof = _ab_profile(d_j, abs(v0[j]), abs(v1[j]),
                               vmax[j], amax[j], T)
            if prof is None:
                # 时间不足的边界: 退化为线性(保守安全)
                targets[:, j] = q0[j] + (dq[j]) * (t_grid / T)
                continue
            vpk, ta, tc, td = prof
            for i, t in enumerate(t_grid):
                targets[i, j] = q0[j] + (_ab_pos(abs(v0[j]), vpk, ta, tc, td,
                                                 amax[j], t)
                                         if dq[j] >= 0 else
                                         -_ab_pos(abs(v0[j]), vpk, ta, tc, td,
                                                  amax[j], t))
        return PlanResult(targets=targets, exceeded_requested=exceeded)

    def _plan_linear_naive(self, q0, q1, num_steps):
        """无加速度限制: 原线性插值 + 轴速拉长(兼容 legacy 语义)。"""
        min_steps = None
        if self.profile.max_velocity is not None:
            min_steps = self.feasible_steps(q0, q1)
        exceeded = False
        if min_steps is not None and min_steps > num_steps:
            num_steps, exceeded = min_steps, True
        progress = (np.arange(num_steps) + 1.0) / num_steps
        return PlanResult(targets=q0 + (q1 - q0) * progress[:, None],
                          exceeded_requested=exceeded)

    def plan_swing(self, q_pre, q_hit, q_post,
                   half_swing_steps: int) -> PlanResult:
        """挥拍两段拼接: swing(q_pre→q_hit)+follow(q_hit→q_post), 轴速/加速度感知。

        swing 段末速自动衔接给 follow 段首速(速度连续); 拼接后的整条再统一做
        拐角平滑(平滑覆盖拼接点, 避免段内独立平滑在 q_hit 处产生加速度断点)。
        approach 段由调用方自行 plan_linear 拼在结果之前。
        """
        raw = self._plan_swing_raw(q_pre, q_hit, q_post, half_swing_steps)
        return PlanResult(targets=self.smooth_trajectory(raw.targets),
                          exceeded_requested=raw.exceeded_requested)

    def _plan_swing_raw(self, q_pre, q_hit, q_post, half_swing_steps):
        seg_swing = self._plan_linear_raw(q_pre, q_hit, half_swing_steps)
        if seg_swing.steps >= 2:
            v_hit = (seg_swing.targets[-1] - seg_swing.targets[-2]) / \
                self.sim_time_step
        else:
            v_hit = np.zeros(seg_swing.targets.shape[1])
        seg_follow = self._plan_linear_raw(q_hit, q_post, half_swing_steps,
                                           v_start=v_hit)
        return PlanResult(
            targets=np.vstack([seg_swing.targets, seg_follow.targets]),
            exceeded_requested=seg_swing.exceeded_requested
            or seg_follow.exceeded_requested)

    def plan_three_phase(self, q_current, q_pre, q_hit, q_post,
                         approach_steps: int, half_swing_steps: int) -> PlanResult:
        """approach(静止起止)+swing+follow 的完整挥拍轨迹一键规划, 整条平滑一次。"""
        seg_approach = self._plan_linear_raw(q_current, q_pre, approach_steps)
        seg_swing = self._plan_swing_raw(q_pre, q_hit, q_post, half_swing_steps)
        joined = np.vstack([seg_approach.targets, seg_swing.targets])
        return PlanResult(
            targets=self.smooth_trajectory(joined),
            exceeded_requested=seg_approach.exceeded_requested
            or seg_swing.exceeded_requested)

    def smooth_trajectory(self, targets):
        """拐角平滑(路径 smoothing): 把梯形剖面的加速度阶跃斜坡化。

        对每轴独立做低通 + 端点残差三次纠正(端点与端点速度保持, 段间拼接
        语义不变); 若某些轴平滑轮廓峰值速度超 profile 轴速, 用全轴最大超速
        比统一时间拉长再采样(公共时长语义, 各轴长度保持一致; 拉长即平滑的
        用时代价, 等价 S 曲线)。profile.corner_smooth_s=None 时原样返回。
        """
        tau = self.profile.corner_smooth_s
        if tau is None:
            return targets
        vmax = self.profile.max_velocity
        cols = [_smooth_axis(targets[:, j], self.sim_time_step, tau)
                for j in range(targets.shape[1])]
        if vmax is None:
            return np.column_stack(cols)
        ratio = 1.0
        for j, q_s in enumerate(cols):
            vpk = float(np.abs(np.diff(q_s)).max() / self.sim_time_step)
            ratio = max(ratio, vpk / vmax[j])
        if ratio <= 1.001:
            return np.column_stack(cols)
        n, n2 = targets.shape[0], max(targets.shape[0] + 1,
                                      int(np.ceil(targets.shape[0] * ratio)) + 1)
        x_old = np.linspace(0.0, 1.0, n, endpoint=True)
        x_new = np.linspace(0.0, 1.0, n2, endpoint=True)
        return np.column_stack([np.interp(x_new, x_old, c) for c in cols])

# ------------------------------------------------------------------
# 梯形速度剖面辅助(单轴, 单调位移; 起止速度绝对值口径)
# 最短时间最优剖面: 加速(amax) → 匀速(vmax) → 减速(amax)。
# 解析推导: d = vpk·T + (vpk(v0+v1) − v0² − v1²)/(2·amax), 解得 vpk。
# ------------------------------------------------------------------
def _min_segment_time(d, v0, v1, vmax, amax):
    """位移 d(>0)、初速 v0、末速 v1、限速 vmax、限加速度 amax 的最短时长。

    三角剖面(不达限速): vpk² = amax·d + (v0²+v1²)/2, T = (2·vpk−v0−v1)/amax;
    超限速则梯形(峰 vmax)。
    """
    if d <= 0.0:
        return 0.0
    vpk = math.sqrt(max(0.5 * (v0 * v0 + v1 * v1) + amax * d, 0.0))
    if vpk <= vmax:
        return (2.0 * vpk - v0 - v1) / amax
    ta = (vmax - v0) / amax
    td = (vmax - v1) / amax
    tc = (d - 0.5 * (v0 + vmax) * ta - 0.5 * (vmax + v1) * td) / vmax
    return ta + tc + td


def _ab_profile(d, v0, v1, vmax, amax, T):
    """给定公共时长 T 的梯形剖面, 返回 (vpk, ta, tc, td); 不可行返回 None。

    面积守恒方程: vpk² − (amax·T + v0 + v1)·vpk + (amax·d + (v0²+v1²)/2) = 0,
    取较小根(慢剖面); 过 vmax 时钳制后若匀速段为负视为不可行。
    """
    b = amax * T + v0 + v1
    c = amax * d + 0.5 * (v0 * v0 + v1 * v1)
    disc = b * b - 4.0 * c
    if disc < 0.0:
        return None
    vpk = 0.5 * (b - math.sqrt(max(disc, 0.0)))
    vpk = min(max(vpk, 0.0), vmax)
    ta = max(0.0, (vpk - v0) / amax)
    td = max(0.0, (vpk - v1) / amax)
    tc = T - ta - td
    if tc < 0.0:
        return None
    return vpk, ta, tc, td


def _ab_pos(v0, vpk, ta, tc, td, amax, t):
    """梯形剖面在时刻 t 的位移(从 v0 起, 沿正方向), 越过减速段末端后 clamp 到位。"""
    if t < ta:
        return v0 * t + 0.5 * amax * t * t
    t2 = t - ta
    if t2 < tc:
        return v0 * ta + 0.5 * amax * ta * ta + vpk * t2
    t3 = t - ta - tc
    if t3 >= td:
        # N=ceil(T/dt) 使采样末帧可能晚于剖面到达时刻 → 保持终点(避免过冲)
        total = (v0 * ta + 0.5 * amax * ta * ta + vpk * tc
                 + vpk * td - 0.5 * amax * td * td)
        return total
    return v0 * ta + 0.5 * amax * ta * ta + vpk * tc \
        + (vpk * t3 - 0.5 * amax * t3 * t3)


def _smooth_axis(q, dt, tau):
    """单轴拐角平滑: 加速度阶跃斜坡化, 端点精确保持、端点速度保持。

    步骤: (1) 由二阶差分取每帧加速度; (2) 用时长 tau 对应的 hann 窗低通
    (窗宽自动截断到段长一半, 防短段被抹平); (3) 重新积分回速度与位移;
    (4) 端点残差按三次多项式(3u²−2u³)分布摊回 —— 两端修正值与修正速度
    均为 0, 保持 v_start/v_end 语义与段间拼接的速度连续性。
    时间拉伸(超速兜底)由 smooth_trajectory 统一负责(公共时长)。
    零位移等退化输入原样返回。
    """
    n = len(q)
    if n < 3 or tau <= 0.0:
        return q
    w = int(2 * round(tau / dt)) + 1
    half = n // 2
    cap = half if half % 2 == 1 else half - 1   # 最大奇数窗口 ≤ 段长一半
    if cap < 3 or w < 3:
        return q
    if w > cap:
        w = cap
    a = np.concatenate([[0.0], np.diff(q, n=2) / dt ** 2, [0.0]])
    kern = np.hanning(w)
    kern /= kern.sum()
    a_s = np.convolve(a, kern, mode="same")
    v = np.zeros(n)
    v[1:] = np.cumsum(a_s[:-1]) * dt
    s = np.cumsum(v) * dt
    e = (q[-1] - q[0]) - s[-1]
    u = np.linspace(0.0, 1.0, n, endpoint=True)
    return q[0] + s + e * (3.0 * u * u - 2.0 * u * u * u)
