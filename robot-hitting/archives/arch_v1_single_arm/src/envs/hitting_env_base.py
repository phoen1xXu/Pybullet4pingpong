# src/envs/hitting_env_base.py
"""v3/v4 环境公共骨架(REFACTOR_PLAN §3.4 基类抽取)。

承载 v3 与 v4 逐行雷同的: 场景搭建时序、9D 动作/10D 观测空间、
`_find_contact_step`、三相 `_execute_joint_interp`、8D 观测构造、
镜像坐标变换(`MirrorTransform`)、碰撞事件分类。
行为差异(裁决方式、奖励、回合语义)留在子类钩子。

血缘约束: `src/hitting_env_v3.py` / `src/hitting_env_v4_selfplay.py` 保留为
一行垫片, 保证历史 pickle 的 `__module__` 路径可解析。
"""
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pybullet as p
import pybullet_data

from src.scene_setup import BallisticBallLauncher
from src.trajectory_calculator import TrajectoryCalculator
from src.config import TABLE_GEOMETRY
from src.training.launch_config import LaunchConfig


class MirrorTransform:
    """绕 Z 轴 180° 的坐标镜像(Agent A 恒等, Agent B 用此变换)。

    世界系 y>0 半台(北侧)在镜像坐标下等价于"局部南侧", 使两侧共用同一策略。
    """

    @staticmethod
    def pos(pos):
        return np.array([-pos[0], -pos[1], pos[2]], dtype=np.float32)

    @staticmethod
    def vec(vec):
        return np.array([-vec[0], -vec[1], vec[2]], dtype=np.float32)


class HittingEnvBase(gym.Env):
    """挥拍击球环境的公共骨架。

    时序/空间常量单一真相源在类属性; 子类钩子见各 `_xxx` 模板方法。
    与 v3/v4 历史行为的差异点全部收敛为可覆写类常量:
    - `CONTACT_MAX_DIST`: 计划接触点离预测轨迹的容差(v3=0.20, v4=0.12)
    - `FAR_ABORTS_SWING`: 超容差是否取消挥拍(v3/v4=True; V5=False, 交物理判定)
    - `CLIP_OBS`: 观测是否裁到 `OBS_LOW/HIGH`(v3 不裁, v4 裁)
    - `RANDOMIZE_TARGET`: 是否每拍随机回球目标(v3 固定, v4 随机)
    """
    metadata = {'render_modes': ['human'], 'render_fps': 240}

    # === 时序参数 ===
    SWING_DURATION = 0.14              # 挥拍全程 (pre_hit → post_hit)
    APPROACH_MIN_TIME = 0.20           # 接近阶段最短时间, 太短则判 miss
    SIM_TIME_STEP = 1.0 / 240.0
    INITIAL_OBS_STEPS = 8

    # === 物理/几何(单一真相源 src.config.TABLE_GEOMETRY) ===
    TABLE_HEIGHT = TABLE_GEOMETRY.height
    TABLE_HALF_WIDTH = TABLE_GEOMETRY.width / 2
    TABLE_HALF_LENGTH = TABLE_GEOMETRY.length / 2
    NET_HEIGHT_FALLBACK = TABLE_GEOMETRY.net_height

    # === 球台/手臂姿态 ===
    READY_POSE = [0.0] * 8
    Q_Z180 = (0.0, 0.0, 1.0, 0.0)      # 绕 Z 轴 180°(PyBullet xyzw 序)

    # === [PATCH 5]/[PATCH 2] 空间常量 ===
    OBS_LOW = np.array([-0.8, -1.4, 0.7, 0, -10, -15, -10, -0.7, 0.5, 0.7],
                       dtype=np.float32)
    OBS_HIGH = np.array([0.8, 0.0, 2.1, 2, 10, -0.1, 10, 0.7, 1.3, 0.8],
                        dtype=np.float32)
    TARGET_X_RANGE = (-0.40, 0.40)
    TARGET_Y_RANGE = (0.55, 1.25)

    # === 子类差异默认值 ===
    CONTACT_MAX_DIST = 0.12
    # 计划接触点超容差时是否取消挥拍:
    #   True  —— 返 'missed_far_from_traj' fault, 球拍不启动(v3/v4 历史行为)
    #   False —— 容差退为诊断标签, 照常挥向策略要求的点, 成败交拍-球碰撞判定(V5)
    # 详见 `_swing_once`: 容差同时被用作"时序可信"与"该不该挥"两条判据, 后者是
    # 阶跃式惩罚(容差内再准无收益、稍偏即恒定判负且无方向信息), 学不出精度。
    FAR_ABORTS_SWING = True
    CLIP_OBS = False
    RANDOMIZE_TARGET = False
    POST_EPISODE_DWELL_STEPS = 60      # GUI 模式 episode 结束后空转步数(子类可覆写)

    def __init__(self, render_mode=None, verbose=False, launch_config=None):
        super().__init__()
        self.render_mode = render_mode
        self.verbose = verbose
        self.physics_client_id = p.connect(p.GUI if render_mode == 'human' else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())

        cfg = launch_config if launch_config is not None else LaunchConfig()
        self.trajectory_calculator = TrajectoryCalculator()
        self._create_servers()
        self._apply_launch_config(cfg)
        self.launcher = BallisticBallLauncher(
            self.server, serve_x_range=cfg.serve_x_range,
            serve_y_range=cfg.serve_y_range, sampling_mode=cfg.sampling_mode)
        self._build_spaces()

        # 场景一次性设置
        p.setGravity(0, 0, -9.8, physicsClientId=self.physics_client_id)
        p.setTimeStep(self.SIM_TIME_STEP, physicsClientId=self.physics_client_id)
        p.setPhysicsEngineParameter(numSolverIterations=50,
                                    physicsClientId=self.physics_client_id)
        p.loadURDF("plane.urdf", physicsClientId=self.physics_client_id)

        self._build_scene()

        # === 回合状态 ===
        self.return_target_2d = np.array([0.0, 1.0], dtype=np.float32)
        self._fixed_target_2d = None   # options 指定目标时非 None
        self.ball_id = None
        self.predicted_trajectory = None
        self._hit_happened = False
        self._ball_vel_after_hit = None
        self._last_contact_dist = None   # 最近一次挥拍的击球点到预测轨迹距离
        self._last_contact_idx = None    # 对应最近点的轨迹索引(排挥拍时序用)
        self._last_swing_far = False     # 本拍计划接触点是否超容差
        self._last_swing_hit = False     # 本拍拍面是否真的碰到球
        self._net_cross_vel = None     # 实测过网速度, 兜底 obs[4:7]
        self._net_cross_z = None
        self._handover_analysis = None
        self.step_count = 0
        self._current_swing_hit_world = None   # 本拍计划击球点(世界系), 供子类记录
        self._on_step = None           # GUI 逐帧采集钩子(SimRunner 交互用)
        self._sim_t = 0.0              # 帧计数时间, 仅用于 GUI 曲线横轴

    # ==================================================================
    # 子类构造钩子
    # ==================================================================
    def _create_servers(self):
        """创建场景模块(self.table_loader / self.server / robot loaders)。"""
        raise NotImplementedError

    def _apply_launch_config(self, cfg):
        """把 LaunchConfig 非 None 字段落为实例覆盖(替代历史 monkey-patch)。"""

    def _build_scene(self):
        """加载台/机器人, 建控制器与 scene_object_map, 注册球形状。"""
        raise NotImplementedError

    def _active_agent(self):
        """当前挥拍方。v3 恒为 'A'; v4 为 current_agent。"""
        return 'A'

    # ==================================================================
    # 坐标变换(局部坐标 = Agent A 视角; B 经 MirrorTransform 镜像)
    # ==================================================================
    def _world_to_local(self, agent, pos_or_vec, is_vec=False):
        if agent == 'A':
            return np.array(pos_or_vec, dtype=np.float32)
        return MirrorTransform.vec(pos_or_vec) if is_vec else MirrorTransform.pos(pos_or_vec)

    def _local_to_world(self, agent, pos_or_vec, is_vec=False):
        """agent 局部坐标转世界坐标(镜像是自逆的)。"""
        return self._world_to_local(agent, pos_or_vec, is_vec)

    def _get_controller(self, agent):
        raise NotImplementedError

    def _get_robot_id(self, agent):
        raise NotImplementedError

    def _other(self, agent):
        return 'B' if agent == 'A' else 'A'

    def _own_side_sign(self, agent):
        """agent 自己半台的 y 符号。A 在 y<0, B 在 y>0。"""
        return -1 if agent == 'A' else +1

    # ==================================================================
    # [PATCH 5] 镜像等价的姿态构造
    # ==================================================================
    def _make_target_orientation(self, agent, controller, paddle_normal_local):
        """用【局部】法向算拍面姿态, 再整体旋到世界系。

        不能直接喂镜像后的世界法向: calculate_orientation_from_normal 只约束
        法向, 绕法向的 roll 由固定世界参考轴决定, 会导致 B 落到不同 IK 分支。
        """
        orn_local = controller.calculate_orientation_from_normal(
            np.asarray(paddle_normal_local, dtype=np.float64).tolist())
        if agent == 'A':
            return list(orn_local)
        _, q = p.multiplyTransforms([0, 0, 0], list(self.Q_Z180),
                                    [0, 0, 0], list(orn_local))
        return list(q)

    # ==================================================================
    # [PATCH 2] 手臂回位
    # ==================================================================
    def _hold_ready(self, agent):
        """把指定 agent 的手臂驱动回准备姿态(每个 sim step 调用一次)。"""
        ctrl = self._get_controller(agent)
        idx = ctrl.controllable_joint_indices
        n = len(idx)
        p.setJointMotorControlArray(
            bodyUniqueId=ctrl.robot_id,
            jointIndices=idx,
            controlMode=p.POSITION_CONTROL,
            targetPositions=self.READY_POSE[:n],
            targetVelocities=[0.0] * n,
            forces=[5000] * n,
            physicsClientId=self.physics_client_id
        )

    def _hold_ready_all(self):
        self._hold_ready('A')
        self._hold_ready('B')

    # ==================================================================
    # 单步仿真(空气动力学 + 记录球穿越 y=0 时的真实速度)
    # ==================================================================
    def _sim_step(self):
        """
        [PATCH 6] 单步仿真。记录球穿越 y=0 时的真实速度, 用于兜底 obs[4:7]:
        当交接时球已越过网面, 预测轨迹不再包含 y=0 穿越点。
        """
        y_before = None
        try:
            pos0, _ = p.getBasePositionAndOrientation(
                self.ball_id, self.physics_client_id)
            y_before = pos0[1]
        except (p.error, TypeError):
            pass

        p.stepSimulation(physicsClientId=self.physics_client_id)
        self.server.update_aerodynamics()

        if y_before is not None:
            try:
                pos1, _ = p.getBasePositionAndOrientation(
                    self.ball_id, self.physics_client_id)
                if (y_before > 0.0) != (pos1[1] > 0.0):
                    vel, _ = p.getBaseVelocity(self.ball_id, self.physics_client_id)
                    self._net_cross_vel = np.array(vel, dtype=np.float32)
                    self._net_cross_z = float(pos1[2])
            except p.error:
                pass

        if self.render_mode == 'human':
            import time
            time.sleep(self.SIM_TIME_STEP)
        self._emit_snapshot()

    def _get_ball_state(self):
        """返回 (pos, vel, ang_vel), 球已消失则返回 (None, None, None)。"""
        try:
            pos, _ = p.getBasePositionAndOrientation(
                self.ball_id, self.physics_client_id)
            vel, ang = p.getBaseVelocity(self.ball_id, self.physics_client_id)
            return np.array(pos), np.array(vel), np.array(ang)
        except (p.error, TypeError):
            return None, None, None

    def _emit_snapshot(self):
        """逐物理步向 GUI 推送状态快照; 没挂回调时零开销。"""
        cb = self._on_step
        if cb is None or self.ball_id is None:
            return
        try:
            pos, _ = p.getBasePositionAndOrientation(self.ball_id,
                                                     self.physics_client_id)
            vel, _ = p.getBaseVelocity(self.ball_id, self.physics_client_id)
        except p.error:
            return
        jp, jv = self._get_controller('A').get_joint_states()
        cb({'t': self._sim_t,
            'ball_pos': list(pos), 'ball_vel': list(vel),
            'joint_pos': list(jp[:8]), 'joint_vel': list(jv[:8])})

    # ==================================================================
    # Gym API 模板
    # ==================================================================
    def _clear_ball(self):
        if self.ball_id is not None:
            self.server.remove_ball(self.ball_id)
            self.ball_id = None

    def _reset_robot_pose(self, ctrl, rid):
        """复位单个机器人到 READY_POSE, 并同步电机目标避免残留目标猛拉。"""
        joint_indices = ctrl.controllable_joint_indices
        n = len(joint_indices)
        for k, idx in enumerate(joint_indices):
            p.resetJointState(rid, idx, self.READY_POSE[k], 0.0,
                              physicsClientId=self.physics_client_id)
        p.setJointMotorControlArray(
            bodyUniqueId=rid,
            jointIndices=joint_indices,
            controlMode=p.POSITION_CONTROL,
            targetPositions=self.READY_POSE[:n],
            targetVelocities=[0.0] * n,
            forces=[5000] * n,
            physicsClientId=self.physics_client_id
        )

    def _apply_gym_seed(self, seed):
        """仅做 gymnasium 的 RNG 播种(不触发回合模板)。"""
        gym.Env.reset(self, seed=seed)

    def reset(self, seed=None, options=None):
        """回合级复位模板。子类钩子: 机器人复位/回合状态/options/发球/首次 obs。"""
        super().reset(seed=seed)
        self._clear_ball()
        self._reset_rally_robots()
        self._reset_rally_state()
        self._apply_reset_options(options)
        self.ball_id = self._launch_serve(options)
        observation = self._generate_observation(self._active_agent())
        return observation, self._reset_info()

    def _reset_rally_robots(self):
        raise NotImplementedError

    def _reset_rally_state(self):
        self._hit_happened = False
        self._ball_vel_after_hit = None
        self._sim_t = 0.0
        self._last_contact_dist = None

    def _apply_reset_options(self, options):
        self._fixed_target_2d = None

    def _launch_serve(self, options):
        return self.launcher.launch_ball()

    def _reset_info(self):
        return {'predicted_trajectory_len':
                len(self.predicted_trajectory) if self.predicted_trajectory else 0}

    def step(self, action):
        """
        一次挥拍骨架: `_swing_once` 执行挥拍 → `_adjudicate_hit` 裁决 → `_finalize_step` 收尾。

        v3/v4 直接使用本模板; V5 对抗环境覆写本方法(内部含对手回合), 复用 `_swing_once`。
        """
        self.step_count += 1
        agent = self._active_agent()
        res = self._swing_once(agent, action)
        if res[0] == 'fault':
            _, outcome, hp, sv = res
            return self._finalize_step(outcome, hp, sv, None)
        _, hp, sv = res
        outcome, landing_pos = self._adjudicate_hit(agent)
        return self._finalize_step(outcome, hp, sv, landing_pos)

    def _swing_once(self, agent, action):
        """
        一次挥拍执行(动作解包局部坐标+裁剪 → 预测轨迹找接触步 → IK 三关键位姿 →
        三相挥拍)。返回 ('swung', hit_point_local, swing_velocity_local);
        不可行时返回 ('fault', outcome, hit_point_local, swing_velocity_local)。

        本拍的两个事实另外 stash 供子类使用: `_last_swing_far`(计划接触点是否
        超容差, 诊断标签)与 `_last_swing_hit`(拍面是否真的碰到球)。
        """
        self._last_swing_hit = False   # 提前置假: 早退的 fault 分支也必须是"没碰到"
        # 1. 动作解包(局部坐标)+ 裁剪到合法盒
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        hit_point_local = np.clip(action[0:3], self._hit_box_low, self._hit_box_high)
        paddle_normal_local = np.array(action[3:6], dtype=np.float64)
        swing_velocity_local = np.array(action[6:9], dtype=np.float64)

        n = np.linalg.norm(paddle_normal_local)
        paddle_normal_local = (paddle_normal_local / n if n > 1e-6
                               else np.array([0., 1., 0.1]))

        # 2. 局部 → 世界坐标
        hit_point = self._local_to_world(agent, hit_point_local, is_vec=False)
        swing_velocity = self._local_to_world(agent, swing_velocity_local, is_vec=True)
        self._current_swing_hit_world = hit_point

        # 3. 找预测轨迹上离 hit_point 最近的时刻
        contact_step = self._find_contact_step(hit_point,
                                               max_dist=self.CONTACT_MAX_DIST)
        d_min = self._last_contact_dist
        self._last_swing_far = d_min is not None and d_min > self.CONTACT_MAX_DIST
        if contact_step is None:
            # 超容差(或轨迹为空)。取消挥拍只在 FAR_ABORTS_SWING 时发生:
            # 容差是"拍子会不会碰到球"的代理, 而真实判据是挥拍期的拍-球碰撞
            # 检测。代理比物理更悲观 —— 0.12m 偏移配上 15cm 拍面本有相当概率
            # 擦到, 却在这里被无条件改判成"没挥"; 且容差内再准无收益、容差外
            # 恒定判负, 回报在阈值上是阶跃, 策略拿不到精度梯度。V5 因此改为
            # 照常挥向策略要求的点, 用最近点索引排时序, 偏多少就差多少。
            if self.FAR_ABORTS_SWING or self._last_contact_idx is None:
                if self.verbose and self.predicted_trajectory:
                    traj = np.array(self.predicted_trajectory)
                    d = np.linalg.norm(traj - hit_point, axis=1)
                    i = int(np.argmin(d))
                    print(f"    [fail] far_from_traj d={d[i]:.3f} "
                          f"want={np.round(hit_point, 3)} "
                          f"near={np.round(traj[i], 3)} "
                          f"traj_y=[{traj[:, 1].min():.2f},{traj[:, 1].max():.2f}] "
                          f"traj_z=[{traj[:, 2].min():.2f},{traj[:, 2].max():.2f}]")
                return ('fault', "missed_far_from_traj", hit_point_local,
                        swing_velocity_local)
            contact_step = self._last_contact_idx

        half_swing_steps = int(round((self.SWING_DURATION / 2) / self.SIM_TIME_STEP))
        approach_steps = contact_step - half_swing_steps
        min_approach_steps = int(round(self.APPROACH_MIN_TIME / self.SIM_TIME_STEP))
        if approach_steps < min_approach_steps:
            return ('fault', "missed_insufficient_time", hit_point_local,
                    swing_velocity_local)

        # 4. 计算三个关键位姿(世界系)
        HALF = self.SWING_DURATION / 2
        pre_hit_pos = hit_point - swing_velocity * HALF
        post_hit_pos = hit_point + swing_velocity * HALF

        # 5. IK 求解([PATCH 5] 镜像等价的姿态构造)
        controller = self._get_controller(agent)
        try:
            target_orn = self._make_target_orientation(
                agent, controller, paddle_normal_local)
            q_pre = controller.solve_ik(pre_hit_pos, target_orn)
            q_hit = controller.solve_ik(hit_point, target_orn)
            q_post = controller.solve_ik(post_hit_pos, target_orn)
        except Exception as e:
            return ('fault', f"ik_error:{e}", hit_point_local, swing_velocity_local)

        # 6. 执行三阶段挥拍
        current_q, _ = controller.get_joint_states()
        q_current = list(current_q[:8])

        if self.verbose:
            dq = np.max(np.abs(np.array(q_current) - np.array(self.READY_POSE[:8])))
            print(f"    [diag] agent={agent} rally={getattr(self, 'rally_count', 0)} "
                  f"起手残差={dq:.3f}rad approach={approach_steps}步")

        SETTLE_RATIO = 0.20
        settle_steps = max(20, int(approach_steps * SETTLE_RATIO))
        ramp_steps = max(1, approach_steps - settle_steps)

        self._hit_happened = False
        self._ball_vel_after_hit = None

        # Phase 1: approach(ramp + settle)—— 闲置臂持续回位
        self._execute_joint_interp(controller, q_current, q_pre, ramp_steps,
                                   watch_collision=False, active_agent=agent)
        self._execute_joint_interp(controller, q_pre, q_pre, settle_steps,
                                   watch_collision=False, active_agent=agent)
        # Phase 2: swing (pre_hit → hit)
        self._execute_joint_interp(controller, q_pre, q_hit, half_swing_steps,
                                   watch_collision=True, active_agent=agent)
        # Phase 3: follow-through (hit → post)
        self._execute_joint_interp(controller, q_hit, q_post, half_swing_steps,
                                   watch_collision=True, active_agent=agent)

        self._last_swing_hit = bool(self._hit_happened)
        return ('swung', hit_point_local, swing_velocity_local)

    def _adjudicate_hit(self, agent):
        """击球后裁决, 返回 (outcome, landing_pos)。"""
        raise NotImplementedError

    def _finalize_step(self, outcome, hit_point_local, swing_velocity_local,
                       landing_pos):
        raise NotImplementedError

    # ==================================================================
    # 内部工具方法
    # ==================================================================
    def _find_contact_step(self, hit_point, max_dist=None):
        """返回预测轨迹上最接近 hit_point 的点的索引(=步数)。

        无论是否超容差, 最近距离都 stash 到 `_last_contact_dist`、其索引 stash 到
        `_last_contact_idx`, 供子类记录"上一拍偏了多少"的残差通道(V5 观测用)与
        `FAR_ABORTS_SWING=False` 时排挥拍时序; 轨迹为空时两者都置 None。

        返回值仍按容差门控(超容差返 None), 由 `_swing_once` 决定这个 None 是
        "取消挥拍"还是"仅作诊断、改用最近点索引照常挥"。
        """
        if max_dist is None:
            max_dist = self.CONTACT_MAX_DIST
        self._last_contact_idx = None
        if not self.predicted_trajectory:
            self._last_contact_dist = None
            return None
        traj = np.array(self.predicted_trajectory)
        dists = np.linalg.norm(traj - hit_point, axis=1)
        idx = int(np.argmin(dists))
        self._last_contact_dist = float(dists[idx])
        self._last_contact_idx = idx
        if dists[idx] > max_dist:
            return None
        return idx

    # === [PATCH 3] 碰撞归属判断 ===
    def _is_active_paddle_hit(self, event, agent):
        """判断 collision event 是否为『指定 agent 的球拍』击中球。"""
        if not event or event.get('collided_with') != 'robot':
            return False
        lname = event.get('link_name', '') or ''
        if 'rubber_link' not in lname:
            return False

        bid = event.get('body_id', None)
        if bid is not None:                      # 首选: 严格判断
            return bid == self._get_robot_id(agent)

        pos = event.get('position', None)        # 回退: 几何判断
        if pos is None:
            return True
        return pos[1] * self._own_side_sign(agent) > 0

    def _execute_joint_interp(self, controller, q_start, q_end, num_steps,
                              watch_collision=False, active_agent=None):
        q_start = np.array(q_start)
        q_end = np.array(q_end)
        idle_agent = self._other(active_agent) if active_agent else None
        num_steps = max(1, int(num_steps))

        for i in range(num_steps):
            progress = (i + 1) / num_steps
            target_q = q_start + (q_end - q_start) * progress
            controller.set_joint_positions(target_q.tolist())

            # [PATCH 2] 闲置臂持续保持/回到 READY_POSE
            if idle_agent is not None:
                self._hold_ready(idle_agent)

            self._sim_step()

            # 不管 watch_collision, 都监视球的异常碰撞
            if self.verbose and self.ball_id is not None:
                try:
                    pos, vel, _ = self._get_ball_state()
                    contacts = p.getContactPoints(
                        bodyA=self.ball_id, physicsClientId=self.physics_client_id)
                    for c in contacts:
                        other_body = c[2]
                        other_link = c[4]
                        if other_body == self._get_robot_id(
                                self._other(active_agent) if active_agent else 'A'):
                            print(f"    [!!!] approach 阶段球撞到闲置臂 "
                                  f"body={other_body} link={other_link} "
                                  f"ball_pos={np.round(pos, 2)}")
                except p.error:
                    pass
            if watch_collision and not self._hit_happened:
                event = self._poll_collision_event()
                if self._is_active_paddle_hit(event, active_agent):
                    self._hit_happened = True
                    _, vel, _ = self._get_ball_state()
                    self._ball_vel_after_hit = (
                        vel.astype(np.float32) if vel is not None
                        else np.zeros(3, dtype=np.float32))
                    self._on_paddle_contact(active_agent)

    def _on_paddle_contact(self, agent):
        """拍触球钩子(v3/v4 空实现; V5 在此做违例检查与残差记录)。"""

    def _poll_collision_event(self):
        """挥拍期碰撞事件来源钩子。默认直读碰撞记录器, v3/v4 行为不变。

        碰撞记录器基于状态转变投递事件: 接触起始帧只投递给第一个调用者。
        V5 的物理裁判每个物理步先于挥拍路径检视事件, 若由裁判直接消费,
        拍触球事件会丢失; V5 覆写本钩子, 裁判把拍触球事件暂存后在此返还。
        """
        return self.server.check_and_record_collision(
            self.ball_id, self.scene_object_map)

    def _classify_flight_event(self, event, own):
        """把飞行中的碰撞事件翻译成 outcome; 无关事件返回 None。"""
        if not event:
            return None
        lname = event.get('link_name', '') or ''
        if 'net_link' in lname:
            return ("hit_but_net", None)
        if event.get('collided_with') == 'table':
            lp = np.array(event['position'], dtype=np.float32)
            if lp[1] * own > 0:
                return ("hit_but_land_self", lp)
            return ("hit_and_land_opponent", lp)   # 已过网并落台
        if event.get('collided_with') == 'ground':
            return ("hit_but_out", np.array(event['position'], dtype=np.float32))
        return None   # 撞到机械臂等: 忽略, 球继续飞

    # ==================================================================
    # Observation
    # ==================================================================
    def _generate_observation(self, agent, warmup_steps=None):
        # 让球飞一小段时间, 累积速度信息; 期间手臂保持 ready
        if warmup_steps is None:
            warmup_steps = self.INITIAL_OBS_STEPS
        for _ in range(warmup_steps):
            self._hold_ready_all()
            self._sim_step()

        pos, vel, ang_vel = self._get_ball_state()
        if pos is None:
            self.predicted_trajectory = []
            # 基类口径的 10D 零向量: 子类(V5)会在此基础上拼接自己的块, 若按
            # self.observation_space.shape 返回子类全宽, 上层 concat 会维度翻倍。
            return np.zeros(HittingEnvBase.OBS_LOW.shape, dtype=np.float32)

        # 预测轨迹(世界坐标)
        self.predicted_trajectory, analysis = \
            self.trajectory_calculator.calculate_trajectory_with_analysis_rk4(
                start_pos=pos.tolist(), initial_vel=vel.tolist(),
                initial_ang_vel=ang_vel.tolist(),
                table_z=self.TABLE_HEIGHT, dt=self.SIM_TIME_STEP
            )

        landing = analysis.get('first_landing_point') or [0, 0, 0]

        # === obs[4:7] 过网速度: 先扫预测轨迹, 扫不到就用实测值兜底 ===
        vel_at_net = None
        if self.predicted_trajectory:
            for i in range(len(self.predicted_trajectory) - 1):
                p1 = self.predicted_trajectory[i]
                p2 = self.predicted_trajectory[i + 1]
                if (p1[1] > 0) != (p2[1] > 0):
                    vel_at_net = (np.array(p2) - np.array(p1)) / self.SIM_TIME_STEP
                    break
        if vel_at_net is None:
            # [PATCH 6] 球已越过网面 → 用仿真中实测的穿越速度
            vel_at_net = (self._net_cross_vel if self._net_cross_vel is not None
                          else np.array(vel, dtype=np.float32))

        # 世界 → 局部
        landing_local = self._world_to_local(agent, landing, is_vec=False)
        vel_at_net_local = self._world_to_local(agent, vel_at_net, is_vec=True)

        # 目标点: 局部视角下 y>0 为对手方向
        if self._fixed_target_2d is not None:
            target_local = np.concatenate(
                [self._fixed_target_2d, np.array([self.TABLE_HEIGHT])]).astype(
                    np.float32)
            self.return_target_2d = self._fixed_target_2d.copy()
        elif self.RANDOMIZE_TARGET:
            tx = float(self.np_random.uniform(*self.TARGET_X_RANGE))
            ty = float(self.np_random.uniform(*self.TARGET_Y_RANGE))
            target_local = np.array([tx, ty, self.TABLE_HEIGHT], dtype=np.float32)
            self.return_target_2d = target_local[:2].copy()
        else:
            target_local = np.array([self.return_target_2d[0],
                                     self.return_target_2d[1],
                                     self.TABLE_HEIGHT], dtype=np.float32)

        obs_7d = np.array([
            landing_local[0], landing_local[1],
            analysis.get('max_height', 0), analysis.get('flight_time', 0),
            vel_at_net_local[0], vel_at_net_local[1], vel_at_net_local[2]
        ], dtype=np.float32)

        obs = np.concatenate([obs_7d, target_local]).astype(np.float32)

        if self.verbose:
            oob = np.where((obs < HittingEnvBase.OBS_LOW - 1e-4) |
                           (obs > HittingEnvBase.OBS_HIGH + 1e-4))[0]
            tag = f" [OOB dims={oob.tolist()}]" if len(oob) else ""
            print(f"    [obs ] agent={agent} rally={getattr(self, 'rally_count', 0)} "
                  f"landing={np.round(obs[0:2], 3)} t={obs[3]:.3f} "
                  f"v_net={np.round(obs[4:7], 2)}{tag}")

        if self.CLIP_OBS:
            return np.clip(obs, HittingEnvBase.OBS_LOW, HittingEnvBase.OBS_HIGH)
        return obs

    def _build_spaces(self):
        """9D 动作空间 + 10D 观测空间(单一常量源 OBS_LOW/HIGH)。"""
        hit_pos_low = np.array([-1.0, -1.8, 0.85], dtype=np.float32)
        hit_pos_high = np.array([1.0, -0.5, 1.50], dtype=np.float32)
        normal_low = np.array([-1.0, 0.1, 0.0], dtype=np.float32)
        normal_high = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        swing_low = np.array([-3.0, 1.0, -1.0], dtype=np.float32)
        swing_high = np.array([3.0, 6.0, 3.0], dtype=np.float32)
        self.action_space = spaces.Box(
            low=np.concatenate([hit_pos_low, normal_low, swing_low]),
            high=np.concatenate([hit_pos_high, normal_high, swing_high]),
            shape=(9,), dtype=np.float32
        )
        self._hit_box_low = hit_pos_low.astype(np.float64)
        self._hit_box_high = hit_pos_high.astype(np.float64)
        # 显式引用基类的 10D 常量: 派生环境的 OBS_LOW/HIGH 可扩展(如 V5 的 54D)
        self.observation_space = spaces.Box(
            low=HittingEnvBase.OBS_LOW, high=HittingEnvBase.OBS_HIGH,
            shape=(10,), dtype=np.float32
        )
        self._obs_low = HittingEnvBase.OBS_LOW
        self._obs_high = HittingEnvBase.OBS_HIGH

    def close(self):
        p.disconnect(self.physics_client_id)