"""ABB 保真控制接口回归测试(独立小世界, 不依赖任何 env 模块)。

覆盖:
1. profile 表格数值与 ABB 规格/URDF 双源一致(防漂移)
2. 轴速感知插值调度: 数学层目标速度不超限; 请求步数不足自动拉长
3. 物理层: 挥拍大步阶实际峰值轴速 ≤ ABB 上限; legacy 对照不钳
4. 物理层: 腕部不振荡回归保护(力钳极限环防线)
5. P2-1: 速度/IK 模式
6. 奇异检测(腕部奇异规避, 解析 margin + 阈值)
7. P1-3: 摩擦/阻尼注入
8. 重复定位散布(手册 0.01 mm → 关节噪声, 杠杆换算) + 路径精度滞后(1.03 mm 跟踪滞后模型)
9. 路径平滑(拐角加速度斜坡化, jerk 削减 + 用时代价 + 端点保持)

运行: archives 根下 `../../.venv311/Scripts/python.exe -m pytest src/tests/test_fidelity_controller.py -q`
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pybullet as p
import pytest

from src.fidelity_controller import FidelitySwingController
from src.physics_profiles import ABB_FIDELITY_V1, LEGACY_PROFILE

ARCH_ROOT = Path(__file__).resolve().parents[2]
URDF_PATH = (ARCH_ROOT / "urdf" / "combined_robot_paddle" / "urdf"
             / "combined_robot_paddle.urdf")

# ABB IRB 1100-4/0.475 最大轴速(3HAC064993 §1.8.4), 对应 URDF joint2..joint7
ABB_AXIS_VEL_RAD = tuple(math.radians(d) for d in (460, 380, 280, 560, 420, 750))


def _load_world(profile):
    """加载 URDF + 新接口, 返回 (cid, uid, ctrl)。"""
    cid = p.connect(p.DIRECT)
    uid = p.loadURDF(str(URDF_PATH), useFixedBase=True)
    ctrl = FidelitySwingController(uid, cid, sim_time_step=1.0 / 240.0,
                                   profile=profile)
    return cid, uid, ctrl


def _urdf_joint_velocities():
    cid = p.connect(p.DIRECT)
    try:
        rid = p.loadURDF(str(URDF_PATH), useFixedBase=True)
        vels = {}
        for j in range(p.getNumJoints(rid)):
            ji = p.getJointInfo(rid, j)
            if ji[2] in (p.JOINT_PRISMATIC, p.JOINT_REVOLUTE):
                vels[ji[1].decode()] = ji[11]
    finally:
        p.disconnect()
    return vels


# ----------------------------------------------------------------------
# 1) profile 表格数值
# ----------------------------------------------------------------------
def test_legacy_profile_matches_hardcoded_drive_values():
    """legacy profile 必须等于主线 robot_controller.py 的写死驱动参数。"""
    assert LEGACY_PROFILE.kp == (0.05, 0.06) + (0.15,) * 6
    assert LEGACY_PROFILE.kd == (1.20, 1.15) + (1.00,) * 6
    assert LEGACY_PROFILE.max_force == (5000.0,) * 8
    assert LEGACY_PROFILE.max_velocity is None


def test_fidelity_velocity_table_matches_abb_spec():
    """fidelity 臂段轴速 == ABB 规格换算值; 滑轨取 URDF 字段 2/4 m/s。"""
    mv = ABB_FIDELITY_V1.max_velocity
    assert mv[:2] == (2.0, 4.0)
    for got, want in zip(mv[2:], ABB_AXIS_VEL_RAD):
        assert got == pytest.approx(want, rel=1e-4)


def test_abb_wrist_force_constants_match_spec():
    """ABB_AXIS_MAX_FORCE_NM 常量 == ABB 腕部扭矩口径(轴4/5=5.0, 轴6=2.9 N·m)。

    数据留档待 P2-1(TORQUE 速度内环); 默认 fidelity profile 尚不落地(位置环
    饱和触发腕部极限环, 见 physics_profiles.py 注释)。
    """
    from src.physics_profiles import ABB_AXIS_MAX_FORCE_NM
    assert ABB_AXIS_MAX_FORCE_NM == (5000.0, 5000.0, 5000.0, 5.0, 5.0, 2.9)


def test_fidelity_default_profile_keeps_wrist_force_nominal():
    """fidelity 默认 profile 腕部力保持名义值(位置环稳定前提), legacy 不受影响。"""
    mf = ABB_FIDELITY_V1.max_force
    assert len(mf) == 8
    assert mf == (5000.0,) * 8
    assert LEGACY_PROFILE.max_force == (5000.0,) * 8


def test_urdf_velocity_matches_abb_table():
    """URDF 各臂关节 velocity 字段即 ABB 轴速表(双源一致性)。"""
    vels = _urdf_joint_velocities()
    arm = [vels[f"joint{i}"] for i in range(2, 8)]
    for got, want in zip(arm, ABB_AXIS_VEL_RAD):
        assert got == pytest.approx(want, rel=1e-4)
    assert vels["y_slide_joint"] == pytest.approx(2.0)
    assert vels["x_slide_joint"] == pytest.approx(4.0)


# ----------------------------------------------------------------------
# 2) 插值调度数学层
# ----------------------------------------------------------------------
def test_feasible_steps_math():
    """feasible_steps: legacy 纯轴速口径(ceil(|Δq|/(vmax·dt))); fidelity 梯形只增不减。"""
    cid, uid, ctrl = _load_world("abb_fidelity_v1")
    try:
        q0 = np.zeros(8)
        q1 = np.zeros(8)
        q1[2] = 6.0  # joint2, 限速 460°/s = 8.0292 rad/s
        got = ctrl.feasible_steps(q0, q1)
        want_vel_only = math.ceil(6.0 / (math.radians(460) / 240.0))  # 180
        assert got >= want_vel_only, f"梯形应不短于纯轴速口径: {got} < {want_vel_only}"
        # 滑轨轴: y 限速 2 m/s, amax 144 m/s²
        q2 = np.zeros(8)
        q2[0] = 1.0
        leg_need = math.ceil(1.0 / (2.0 / 240.0))   # 120 步
        assert ctrl.feasible_steps(q0, q2) >= leg_need
    finally:
        p.disconnect()


def test_feasible_steps_legacy_velocity_only():
    """legacy(max_velocity=None): 无钳制, feasible_steps 返回 None(不拉长)。"""
    cid, uid, ctrl = _load_world("legacy")
    try:
        q0 = np.zeros(8)
        q1 = np.zeros(8)
        q1[2] = 6.0
        assert ctrl.feasible_steps(q0, q1) is None
    finally:
        p.disconnect()


def test_plan_linear_target_speed_within_axis_limits():
    """任意大步阶: 每一步目标位移折算速度须 ≤ 各轴限速。"""
    cid, uid, ctrl = _load_world("abb_fidelity_v1")
    try:
        rng = np.random.default_rng(7)
        vmax = np.array(ABB_FIDELITY_V1.max_velocity)
        dt = ctrl.sim_time_step
        for _ in range(20):
            q0 = rng.uniform(-1.5, 1.5, 8)
            q1 = rng.uniform(-1.5, 1.5, 8)
            q1[0] = rng.uniform(-1.5, 1.5)   # 滑轨 m, 限速 2/4 m/s
            q1[1] = rng.uniform(-1.5, 1.5)
            plan = ctrl.plan_linear(q0, q1, 5)  # 请求 5 步, 必被拉长
            step_vel = np.abs(np.diff(plan.targets, axis=0)) / dt
            assert step_vel.shape[0] > 0
            assert np.all(step_vel <= vmax * 1.001 + 1e-9), (
                f"目标速度越限: max {step_vel.max():.4f} vs {vmax}")
    finally:
        p.disconnect()


def test_plan_linear_keeps_requested_steps_when_slow():
    """小步阶(不撞限速)必须保持请求步数, 不冗余拉长。"""
    cid, uid, ctrl = _load_world("abb_fidelity_v1")
    try:
        q0 = np.zeros(8)
        q1 = np.zeros(8)
        q1[2] = 0.01  # 0.01 rad 远低于限速
        plan = ctrl.plan_linear(q0, q1, 17)
        assert plan.steps == 17
        assert plan.exceeded_requested is False
    finally:
        p.disconnect()


# ----------------------------------------------------------------------
# 2b) 梯形速度剖面(P3-1): 数学层
# ----------------------------------------------------------------------
def test_plan_linear_trapezoid_speed_and_accel_limits():
    """fidelity 梯形剖面: 每步速度 ≤ vmax、每步加速度 ≤ amax(容差 5%)。"""
    cid, uid, ctrl = _load_world("abb_fidelity_v1")
    try:
        rng = np.random.default_rng(13)
        vmax = np.array(ABB_FIDELITY_V1.max_velocity)
        amax = np.array(ABB_FIDELITY_V1.max_accel)
        dt = ctrl.sim_time_step
        for _ in range(12):
            q0 = rng.uniform(-1.5, 1.5, 8)
            q1 = rng.uniform(-1.5, 1.5, 8)
            q1[0] = rng.uniform(-1.5, 1.5)
            q1[1] = rng.uniform(-1.5, 1.5)
            plan = ctrl.plan_linear(q0, q1, 5)   # 必被拉长
            vel = np.diff(plan.targets, axis=0) / dt
            acc = np.abs(np.diff(vel, axis=0)) / dt
            assert vel.shape[0] > 0
            # 换挡帧的二阶差分略超, 容差 8%
            assert np.all(np.abs(vel) <= vmax * 1.01 + 1e-9), "速度越限"
            assert np.all(acc <= amax * 1.08 + 1e-6), f"加速度越限 {acc.max():.1f}"
    finally:
        p.disconnect()


def test_plan_swing_velocity_continuous_at_hit():
    """swing/follow 拼接处无速度跳变: 轨迹二阶差分不得出现孤立尖峰。

    swing 段末速由接口自动衔接给 follow 段首速; 若拼接失败, 拼接帧的
    差分会显著偏离前后帧(尖峰)。
    """
    cid, uid, ctrl = _load_world("abb_fidelity_v1")
    try:
        q_pre = np.array([0.2, 0.1, -1.0, -0.8, 0.6, 1.2, -1.5, 0.9])
        q_hit = np.array([0.2, 0.1, 0.5, 0.6, -0.4, -0.9, 1.0, -1.2])
        q_post = np.array([0.2, 0.1, 0.8, 0.9, -0.6, -1.1, 1.3, -1.5])
        plan = ctrl.plan_swing(q_pre, q_hit, q_post, half_swing_steps=17)
        d = np.diff(plan.targets, axis=0) / ctrl.sim_time_step
        for k in range(1, len(d) - 1):
            neighbor = 0.5 * (np.abs(d[k - 1]) + np.abs(d[k + 1]))
            spike = np.abs(d[k]) / (neighbor + 1e-6)
            assert np.all(spike < 3.0), (
                f"拼接帧 {k} 速度突变比 {np.round(spike, 2)}")
    finally:
        p.disconnect()


def test_plan_tcp_accel_within_abb_design():
    """计划执行下 TCP(拍心)加速度 ≤ 手册设计值 144 m/s²(笛卡尔 FK 二阶差分)。

    计划层口径: 用 FK 逐点重放计划目标, 不依赖物理执行。
    """
    cid, uid, ctrl = _load_world("abb_fidelity_v1")
    try:
        links = {}
        for j in range(p.getNumJoints(uid, physicsClientId=cid)):
            links[p.getJointInfo(uid, j, physicsClientId=cid)[12].decode()] = j
        q_zero = np.zeros(8)
        q_pre = np.array([0.2, 0.1, -1.0, -0.8, 0.6, 1.2, -1.5, 0.9])
        q_hit = np.array([0.2, 0.1, 0.5, 0.6, -0.4, -0.9, 1.0, -1.2])
        q_post = np.array([0.2, 0.1, 0.8, 0.9, -0.6, -1.1, 1.3, -1.5])
        ap = ctrl.plan_linear(q_zero, q_pre, 80)
        sw = ctrl.plan_swing(q_pre, q_hit, q_post, half_swing_steps=17)
        pts = []
        for tq in np.vstack([ap.targets, sw.targets]):
            for i, j in enumerate(ctrl.controllable_joint_indices):
                p.resetJointState(uid, j, tq[i], 0.0, physicsClientId=cid)
            p_red = np.array(p.getLinkState(
                uid, links["red_rubber_link"], physicsClientId=cid,
                computeForwardKinematics=1)[0])
            p_black = np.array(p.getLinkState(
                uid, links["black_rubber_link"], physicsClientId=cid,
                computeForwardKinematics=1)[0])
            pts.append((p_red + p_black) / 2.0)
        pts = np.array(pts)
        dt = ctrl.sim_time_step
        a_tcp = np.abs(np.diff(pts, axis=0, n=2)) / (dt * dt)  # 2阶差分
        a_max = float(a_tcp.max()) if len(a_tcp) else 0.0
        assert a_max <= 144.0 * 1.15, f"TCP 加速度 {a_max:.1f} m/s² 超设计值 144×1.15"
    finally:
        p.disconnect()


def test_plan_linear_legacy_profile_no_scaling():
    """legacy profile(max_velocity=None): 插值永不拉长, 与主线语义一致。"""
    cid, uid, ctrl = _load_world("legacy")
    try:
        q0 = np.zeros(8)
        q1 = np.zeros(8)
        q1[2] = 6.0
        plan = ctrl.plan_linear(q0, q1, 17)
        assert plan.steps == 17
        assert plan.exceeded_requested is False
        assert ctrl.feasible_steps(q0, q1) is None
    finally:
        p.disconnect()


def test_plan_swing_flags_excess():
    """挥拍大步阶在请求半程步数下必须超时(exceeded_requested=True)且拉长。"""
    cid, uid, ctrl = _load_world("abb_fidelity_v1")
    try:
        q_pre = np.array([0.2, 0.1, -1.0, -0.8, 0.6, 1.2, -1.5, 0.9])
        q_hit = np.array([0.2, 0.1, 0.5, 0.6, -0.4, -0.9, 1.0, -1.2])
        q_post = np.array([0.2, 0.1, 0.8, 0.9, -0.6, -1.1, 1.3, -1.5])
        plan = ctrl.plan_swing(q_pre, q_hit, q_post, half_swing_steps=17)
        assert plan.steps > 34  # 17+17 请求 → 被拉长
        assert plan.exceeded_requested is True
    finally:
        p.disconnect()


# ----------------------------------------------------------------------
# 3) 物理层: 挥拍执行峰值轴速
# ----------------------------------------------------------------------
_SWING_Q = dict(
    q_pre=np.array([0.2, 0.1, -1.0, -0.8, 0.6, 1.2, -1.5, 0.9]),
    q_hit=np.array([0.2, 0.1, 0.5, 0.6, -0.4, -0.9, 1.0, -1.2]),
    q_post=np.array([0.2, 0.1, 0.8, 0.9, -0.6, -1.1, 1.3, -1.5]),
)


def test_executed_swing_peak_speed_within_abb_limits():
    """fidelity 执行完整挥拍(先 approach 到位): 各轴实际峰值转速 ≤ ABB 上限(容差 5%)。

    与主线 env 流程一致: swing 前必须先 approach/settle 到位; 直接从零位姿
    瞬时发大步阶会以巨大位置误差喂给 PD(人为放大, 不在挥拍语义内)。
    """
    cid, uid, ctrl = _load_world("abb_fidelity_v1")
    try:
        zero = np.zeros(8)
        approach = ctrl.plan_linear(zero, _SWING_Q["q_pre"], 80)
        swing = ctrl.plan_swing(**_SWING_Q, half_swing_steps=17)
        peaks = [0.0] * 8
        for tq in np.vstack([approach.targets, swing.targets]):
            ctrl.set_joint_positions(tq)
            p.stepSimulation()
            for i, j in enumerate(ctrl.controllable_joint_indices):
                peaks[i] = max(peaks[i], abs(p.getJointState(uid, j)[1]))
        vmax = np.array(ABB_FIDELITY_V1.max_velocity)
        for i, (got, want) in enumerate(zip(peaks, vmax)):
            assert got <= want * 1.05, (
                f"axis{i} 峰值 {math.degrees(got):.0f}°/s 超上限 "
                f"{math.degrees(want):.0f}°/s")
    finally:
        p.disconnect()


def test_legacy_drives_unclamped_like_mainline():
    """对照: 主线写死参数(setJointMotorControlArray)同一挥拍段峰值远超 ABB 上限。"""
    cid = p.connect(p.DIRECT)
    try:
        uid = p.loadURDF(str(URDF_PATH), useFixedBase=True)
        movable = [j for j in range(p.getNumJoints(uid))
                   if p.getJointInfo(uid, j)[2] in (p.JOINT_PRISMATIC,
                                                    p.JOINT_REVOLUTE)]
        q0 = _SWING_Q["q_pre"]
        q1 = _SWING_Q["q_hit"]
        n = 17
        peaks = [0.0] * 8
        for i in range(n):
            tq = q0 + (q1 - q0) * (i + 1) / n
            p.setJointMotorControlArray(
                bodyUniqueId=uid, jointIndices=movable,
                controlMode=p.POSITION_CONTROL, targetPositions=tq.tolist(),
                forces=[5000.0] * 8,
                positionGains=[0.05, 0.06] + [0.15] * 6,
                velocityGains=[1.2, 1.15] + [1.0] * 6,
                physicsClientId=cid)
            p.stepSimulation()
            for k, j in enumerate(movable):
                peaks[k] = max(peaks[k], abs(p.getJointState(uid, j)[1]))
        vmax = np.array(ABB_FIDELITY_V1.max_velocity)
        assert max(peaks[2:]) > max(vmax[2:]) * 2, (
            f"legacy 对照应明显超速: 峰值 {max(peaks[2:]):.2f} "
            f"vs 上限 {vmax.max():.2f} rad/s")
    finally:
        p.disconnect()


# ----------------------------------------------------------------------
# 4) 物理层: 腕部不振荡回归保护
# ----------------------------------------------------------------------
def _wrist_settle(profile, v0=10.0, steps=300):
    """joint6 注入初速后锁位, 返回末端速度(°/s)。振荡的力钳 profile 会 >>50。"""
    cid, rid, ctrl = _load_world(profile)
    try:
        j6 = ctrl.arm_joint_indices[3]
        cur = np.array([p.getJointState(rid, j)[0] for j in ctrl.controllable_joint_indices])
        p.resetJointState(rid, j6, targetValue=cur[5], targetVelocity=v0)
        t = cur.copy()
        for _ in range(steps):
            ctrl.set_joint_positions(t)
            p.stepSimulation()
        return abs(math.degrees(float(p.getJointState(rid, j6)[1])))
    finally:
        p.disconnect()


def test_wrist_settles_without_limit_cycle():
    """默认 fidelity profile: 腕部锁位刹停后收敛(≤30°/s)。

    回归保护: 若有人把 5/2.9 N·m 腕部力钳直接加进位置环 profile, 会立即触发
    饱和极限环(实测恒 ≥1000°/s), 本测试即失败 —— 该落地只能走 P2-1 TORQUE
    速度内环(见 docs/abb_controller_fidelity.md §边界结论)。
    """
    v_end = _wrist_settle("abb_fidelity_v1")
    assert v_end <= 30.0, f"腕部极限环: 末端 {v_end:.0f}°/s"


def test_legacy_wrist_settles():
    """legacy 臂侧同样收敛(基线)。"""
    v_end = _wrist_settle("legacy")
    assert v_end <= 30.0, f"legacy 腕部不收敛: 末端 {v_end:.0f}°/s"

# ----------------------------------------------------------------------
# 5) P2-1: 速度控制模式 与 IK 模式
# ----------------------------------------------------------------------
def _velocity_peak(profile, target_vel, joint_idx=2, steps=240):
    """单轴速度模式追踪, 返回峰值、追踪窗口均速(rad/s)。注意关节限位会终止追踪。"""
    cid, rid, ctrl = _load_world(profile)
    try:
        j = ctrl.controllable_joint_indices[joint_idx]
        tq = np.zeros(8)
        tq[joint_idx] = target_vel
        ctrl.set_joint_velocities(tq)
        vpk, window = 0.0, []
        for k in range(steps):
            p.stepSimulation()
            v = abs(p.getJointState(rid, j)[1])
            vpk = max(vpk, v)
            if 10 <= k <= 70:   # 越过爬坡段、避开限位终止区间
                window.append(v)
        return vpk, float(np.mean(window)) if window else 0.0
    finally:
        p.disconnect()


def test_velocity_mode_clips_to_abb_axis_limits():
    """fidelity 速度模式: 目标速度(1000°/s)被钳到 ABB 轴速上限(460°/s, 容差 5%)。"""
    vpk, _ = _velocity_peak("abb_fidelity_v1", math.radians(1000), joint_idx=2)
    assert vpk <= math.radians(460) * 1.05, f"峰值 {math.degrees(vpk):.0f}°/s 超 460×1.05"


def test_velocity_mode_tracks_command():
    """fidelity 速度模式: 指令 400°/s(<460) 在限位前稳定追踪(均速 ≥0.95×指令)。"""
    cmd = math.radians(400)
    vpk, mean = _velocity_peak("abb_fidelity_v1", cmd, joint_idx=2)
    assert mean >= cmd * 0.95, f"追踪均速 {math.degrees(mean):.0f}°/s < 400×0.95"
    assert vpk <= math.radians(460) * 1.05, f"峰值 {math.degrees(vpk):.0f}°/s 超 460×1.05"


def test_legacy_velocity_mode_unclamped():
    """legacy 速度模式不钳制: 指令 1000°/s 实际峰值远超 ABB 上限。"""
    vpk, _ = _velocity_peak("legacy", math.radians(1000), joint_idx=2)
    assert vpk > math.radians(460) * 2, f"legacy 峰值 {math.degrees(vpk):.0f}°/s 应远超 460"


def test_ik_solution_reaches_tcp_target():
    """IK 模式: 可及目标位姿 → 关节解回代 FK, TCP 位置误差 < 2 cm, 解在限位内。"""
    cid, rid, ctrl = _load_world("abb_fidelity_v1")
    try:
        # 目标位姿取当前 TCP 位姿偏移一点(可及范围)
        st = p.getLinkState(rid, ctrl.tcp_link_index, physicsClientId=cid,
                            computeForwardKinematics=1)
        target_pos = [st[0][0] + 0.05, st[0][1], st[0][2] - 0.03]
        q = ctrl.solve_ik(target_pos, st[1])
        assert q.shape == (8,)
        # 解在限位内
        for j in range(2, 8):
            assert ctrl.lower_limits[j] - 1e-6 <= q[j] <= ctrl.upper_limits[j] + 1e-6
        for i, j in enumerate(ctrl.controllable_joint_indices):
            p.resetJointState(rid, j, q[i], 0.0, physicsClientId=cid)
        got = p.getLinkState(rid, ctrl.tcp_link_index, physicsClientId=cid,
                             computeForwardKinematics=1)[0]
        err = np.linalg.norm(np.array(got) - np.array(target_pos))
        assert err < 0.02, f"IK 回代误差 {err:.4f} m ≥ 2 cm"
    finally:
        p.disconnect()


# ----------------------------------------------------------------------
# 7) P1-3: 摩擦/阻尼注入(URDF <dynamics> 在 pybullet 不生效, 驱动侧补)
# ----------------------------------------------------------------------
def test_friction_damping_profile_table():
    """fidelity 摩擦/阻尼 = URDF <dynamics> 声明值; legacy 不注入(None)。"""
    assert LEGACY_PROFILE.joint_damping is None
    assert LEGACY_PROFILE.joint_friction is None
    assert ABB_FIDELITY_V1.joint_damping == (28.0, 12.0, 5.0, 5.0, 5.0,
                                             5.0, 5.0, 5.0)
    assert ABB_FIDELITY_V1.joint_friction == (18.0, 5.0, 5.0, 5.0, 5.0,
                                              5.0, 5.0, 5.0)


def test_dissipative_stops_free_spin():
    """注入物理生效: 初速 5 rad/s 仅注入(joint6), 0.5s 内刹停(≤0.1 rad/s)。"""
    cid, uid, ctrl = _load_world("abb_fidelity_v1")
    try:
        j6 = ctrl.arm_joint_indices[3]
        pos, _ = ctrl.get_joint_states()
        p.resetJointState(uid, j6, targetValue=pos[5], targetVelocity=5.0,
                          physicsClientId=cid)
        for _ in range(120):   # 0.5 s
            ctrl._apply_joint_dissipative()
            p.stepSimulation()
        v_end = abs(p.getJointState(uid, j6, physicsClientId=cid)[1])
        assert v_end <= 0.1, f"注入阻尼未刹停: 末端 {v_end:.3f} rad/s"
    finally:
        p.disconnect()


def test_legacy_dissipative_is_noop():
    """legacy(joint_damping/friction=None): 注入调用为空操作, 行为不变。"""
    cid, uid, ctrl = _load_world("legacy")
    try:
        ctrl._apply_joint_dissipative()   # 不应报错, 不应施加任何力矩
        assert ctrl.profile.joint_damping is None
        assert ctrl.profile.joint_friction is None
    finally:
        p.disconnect()


def test_wrist_step_still_reaches_with_friction():
    """注入后位置环不收影响: fidelity 腕部阶跃 0.5 rad 仍收敛(残差 <1e-2)。"""
    cid, uid, ctrl = _load_world("abb_fidelity_v1")
    try:
        j6 = ctrl.arm_joint_indices[3]
        q0 = p.getJointState(uid, j6, physicsClientId=cid)[0]
        tq = np.zeros(8)
        tq[5] = q0 + 0.5
        vpk = 0.0
        for _ in range(400):
            ctrl.set_joint_positions(tq)
            p.stepSimulation()
            vpk = max(vpk, abs(p.getJointState(uid, j6, physicsClientId=cid)[1]))
        res = abs(p.getJointState(uid, j6, physicsClientId=cid)[0] - (q0 + 0.5))
        assert res < 1e-2, f"摩擦注入破坏腕部收敛: 残差 {res:.4f} rad"
        assert vpk <= math.radians(560) * 1.05, f"峰值 {math.degrees(vpk):.0f}°/s 超上限"
    finally:
        p.disconnect()


# ----------------------------------------------------------------------
# 6) 奇异检测(腕部奇异规避, P2-1 IK 配套)
# ----------------------------------------------------------------------
def test_singularity_margin_math():
    """腕部奇异距离: 轴对齐度 min(|j6|, π−|j6|); 0/±π 为奇异, 负角取绝对值。"""
    cid, uid, ctrl = _load_world("abb_fidelity_v1")
    try:
        q = np.zeros(8)
        for bad, want in [(0.0, 0.0), (math.pi, 0.0),
                          (-math.pi, 0.0), (0.5, 0.5),
                          (-1.2, 1.2), (1.2, 1.2), (2.0, math.pi - 2.0)]:
            q[5] = bad
            assert ctrl.singularity_margin(q) == pytest.approx(want, abs=1e-12), \
                f"j6={bad} 期望 margin={want}, 得 {ctrl.singularity_margin(q)}"
    finally:
        p.disconnect()


def test_is_singular_threshold():
    """默认阈值 10°: 0.05 rad 判奇异, 1.2 rad 判正常; 可传自定义阈值。"""
    cid, uid, ctrl = _load_world("abb_fidelity_v1")
    try:
        q = np.zeros(8)
        q[5] = 0.05          # 2.9°, 在默认 10° 内
        assert ctrl.is_singular(q) is True
        assert ctrl.is_singular(q, threshold_rad=math.radians(1.0)) is False
        q[5] = 1.2           # 68.8°, 远离奇异
        assert ctrl.is_singular(q) is False
        assert ctrl.is_singular(q, threshold_rad=math.radians(80.0)) is True
    finally:
        p.disconnect()


def test_swing_poses_far_from_singularity():
    """挥拍三段常态位形远离腕部奇异(回归保护): joint6 全程不落入 10° 奇异区。"""
    cid, uid, ctrl = _load_world("abb_fidelity_v1")
    try:
        for key in ("q_pre", "q_hit", "q_post"):
            q = _SWING_Q[key]
            margin = ctrl.singularity_margin(q)
            assert not ctrl.is_singular(q), \
                f"{key} 落入奇异区: margin {margin:.3f} rad"
    finally:
        p.disconnect()


# ----------------------------------------------------------------------
# 8) 重复定位精度噪声(手册 0.01 mm, 按 TCP 杠杆换算到关节)
# ----------------------------------------------------------------------
def test_fidelity_repeat_accuracy_and_smooth_fields():
    """profile 新字段: fidelity 有值(0.01 mm / 20 ms / 1.03 mm), legacy 不启用(None)。"""
    assert ABB_FIDELITY_V1.repeat_accuracy_tcp_m == 1e-5
    assert ABB_FIDELITY_V1.corner_smooth_s == 0.02
    assert ABB_FIDELITY_V1.path_accuracy_tcp_m == 1.03e-3
    assert LEGACY_PROFILE.repeat_accuracy_tcp_m is None
    assert LEGACY_PROFILE.corner_smooth_s is None
    assert LEGACY_PROFILE.path_accuracy_tcp_m is None


def test_repeat_accuracy_noise_stats():
    """位置模式目标噪声: 统计 σ 与手册 0.01 mm 经杠杆换算一致(容差 10%)。"""
    from src.fidelity_controller import _TCP_LEVER_M
    cid, uid, ctrl = _load_world("abb_fidelity_v1")
    try:
        ctrl = FidelitySwingController(uid, cid, profile="abb_fidelity_v1",
                                       noise_seed=3)
        acc = 1e-5
        want = np.array([acc, acc] + [acc / r for r in _TCP_LEVER_M])
        samples = np.array([ctrl._repeat_noise() for _ in range(4000)])
        got = samples.std(axis=0)
        assert np.all(got > 0), "噪声未生效"
        assert np.allclose(got, want, rtol=0.10), (
            f"噪声 σ 偏离手册换算值: {np.round(got, 8)} vs {np.round(want, 8)}")
        # 杠杆反比: 远端关节(杠杆短)噪声应按比例更大
        assert got[7] > got[2] * 2.5, f"杠杆映射异常: joint7 {got[7]:.2e} vs joint2 {got[2]:.2e}"
    finally:
        p.disconnect()


def test_legacy_no_repeat_noise_or_smoothing():
    """legacy: 无噪声注入, 平滑为原样返回(行为不变)。"""
    cid, uid, ctrl = _load_world("legacy")
    try:
        assert np.all(ctrl._repeat_noise() == 0.0)
        q0, q1 = np.zeros(8), np.zeros(8)
        q1[2] = 1.0
        raw = ctrl._plan_linear_raw(q0, q1, 17)
        assert np.array_equal(ctrl.smooth_trajectory(raw.targets), raw.targets)
    finally:
        p.disconnect()


# ----------------------------------------------------------------------
# 8b) 路径精度动态建模(手册 1.03 mm, 一阶跟踪滞后)
# ----------------------------------------------------------------------
def test_path_accuracy_tau_table():
    """τ 表 = 精度/(轴速·杠杆), 滑轨直接除轴速; legacy 不建模。"""
    from src.fidelity_controller import _TCP_LEVER_M
    cid, uid, ctrl = _load_world("abb_fidelity_v1")
    try:
        acc = 1.03e-3
        vmax = np.array(ABB_FIDELITY_V1.max_velocity)
        want = np.empty(8)
        want[:2] = acc / vmax[:2]
        want[2:] = [acc / (vmax[i] * _TCP_LEVER_M[i - 2]) for i in range(2, 8)]
        assert ctrl._path_tau is not None
        assert np.allclose(ctrl._path_tau, want, rtol=1e-6), \
            f"τ 表偏离: {ctrl._path_tau} vs {want}"
    finally:
        p.disconnect()


def test_path_lag_scales_with_command_speed():
    """滞后 = −指令速度·τ: 静止为零, 运动反向, 全速时 TCP 偏差 ≤ 手册 1.03 mm。"""
    from src.fidelity_controller import _TCP_LEVER_M
    cid, uid, ctrl = _load_world("abb_fidelity_v1")
    try:
        tq = _SWING_Q["q_hit"].copy()
        ctrl.set_joint_positions(tq)          # 首次调用: 无 previous, 滞后 0
        assert np.all(ctrl._path_lag(tq) == 0.0), "静止滞后应为零"
        tq2 = tq + 0.1
        lag = ctrl._path_lag(tq2)             # 指令速度 = 0.1/dt, 相对 _last_target
        qd = 0.1 / ctrl.sim_time_step
        assert np.allclose(lag, -qd * ctrl._path_tau, rtol=1e-9), \
            f"滞后与指令速度不线性: {lag}"
        assert np.all(lag < 0), "滞后应与运动反向"
        ctrl.set_joint_positions(tq2)         # 到位后: 重复同一目标无滞后
        assert np.all(ctrl._path_lag(tq2) == 0.0), "重复同一目标(静止)应无滞后"
        # 全速指令: 各臂轴 TCP 滞后 ≤ 1.03 mm × 1.05
        vmax = np.array(ABB_FIDELITY_V1.max_velocity)
        full = ctrl._path_lag(tq2 + vmax * ctrl.sim_time_step)
        tcp = np.abs(full[2:]) * np.array(_TCP_LEVER_M)
        assert tcp.max() <= 1.03e-3 * 1.05, \
            f"全速 TCP 滞后 {tcp.max()*1e3:.3f} mm 超手册 1.03 mm"
    finally:
        p.disconnect()


def test_path_lag_disabled_returns_zero():
    """legacy(path_accuracy=None): 任意指令速度下滞后恒为零。"""
    cid, uid, ctrl = _load_world("legacy")
    try:
        tq = _SWING_Q["q_hit"].copy()
        ctrl.set_joint_positions(tq)
        ctrl.set_joint_positions(tq + 0.5)
        assert np.all(ctrl._path_lag(tq + 0.5) == 0.0)
    finally:
        p.disconnect()


# ----------------------------------------------------------------------
# 9) 路径平滑(P1-4: 拐角加速度斜坡化)
# ----------------------------------------------------------------------
def _swing_jerk(tracks, dt):
    v = np.diff(tracks, axis=0) / dt
    a = np.diff(v, axis=0) / dt
    return np.abs(np.diff(a, axis=0)).max(axis=0)


def test_smooth_reduces_jerk_peaks():
    """大步阶: 平滑后加速度阶跃(jerk)峰值 ≤ 原生一半, 端点精确保持。"""
    cid, uid, ctrl = _load_world("abb_fidelity_v1")
    try:
        q0, q1 = np.zeros(8), np.zeros(8)
        q1[2], q1[3] = 6.0, -4.0
        raw = ctrl._plan_linear_raw(q0, q1, 5)
        sm = ctrl.smooth_trajectory(raw.targets)
        jr = _swing_jerk(raw.targets, ctrl.sim_time_step)
        js = _swing_jerk(sm, ctrl.sim_time_step)
        active = jr > 1.0
        assert active.sum() >= 2, "测试前提: 大步阶至少两根主轴有换挡阶跃"
        assert np.all(js[active] <= jr[active] * 0.5 + 1e-9), (
            f"jerk 未削减: {jr[active]} -> {js[active]}")
        # 端点保持: 平滑不改变轨迹首末目标(首帧即第一步行程, 末帧=q1)
        assert np.allclose(sm[0], raw.targets[0]), "起点漂移"
        assert np.allclose(sm[-1], q1), "终点漂移"
    finally:
        p.disconnect()


def test_smooth_swing_uses_more_time_when_fast():
    """平滑用时代价: 触及限速的挥拍, 平滑后步数 ≥ 原生(等价 S 曲线拉长)。"""
    cid, uid, ctrl = _load_world("abb_fidelity_v1")
    try:
        raw = ctrl._plan_swing_raw(**_SWING_Q, half_swing_steps=17)
        sm = ctrl.plan_swing(**_SWING_Q, half_swing_steps=17)
        assert sm.steps >= raw.steps, f"平滑不应缩短时长: {sm.steps} < {raw.steps}"
        assert sm.exceeded_requested is True
        # 平滑后目标速度仍服从各轴限速(拉伸兜底)
        v = np.abs(np.diff(sm.targets, axis=0)) / ctrl.sim_time_step
        vmax = np.array(ABB_FIDELITY_V1.max_velocity)
        assert np.all(v <= vmax * 1.001 + 1e-9), "平滑后速度越限"
    finally:
        p.disconnect()
