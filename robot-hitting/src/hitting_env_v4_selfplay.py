# src/hitting_env_v4_selfplay.py
"""
Stage 4A: 双机械臂自对弈环境（最大化回合数）

设计要点：
1. 两个机械臂镜像布置（Y=-2.5 和 Y=+2.5）
2. 单智能体视角：SB3 看到的是"当前该击球的 agent"
3. 坐标镜像：Agent B 的 obs/action 都在其局部坐标系（通过 180° 旋转后视角与 A 一致）
4. 每个 step = 一次挥拍尝试；一个 episode = 一整轮对打（直到失误）

=== v4.2 修复清单 ===
[PATCH 1] 交接时机：球脱拍后立即交接（而非落台后 / 而非等球飞到网前）。
    理由：Stage 3 的 obs 是在"球位于对方半台、离网约 1.2m"时生成的
    （SERVING_AREA y∈[1.0,1.3]，obs 只推进 8 步）。而击球点 y∈[-1.8,-0.5]
    正是离网 0.5~1.8m，所以脱拍瞬间就是最接近 Stage 3 的分布，
    同时给接球方最多的反应时间。
    落台后交接会让 vel_at_net 恒为 0、landing 变成第二次弹跳（越界）。

[PATCH 2] 手臂回位：挥拍后 & 闲置期间持续用 POSITION_CONTROL 驱动回 READY_POSE。
    实测从 1.2 rad 残差回位仅需 0.142s，远小于一次交换的时间。

[PATCH 3] 碰撞归属：用 body_id 严格区分是哪个机械臂击球
    （原实现算了 active_rid 却没使用）。

[PATCH 4] 奖励配比：削弱 proximity shaping、加深 miss 惩罚、强化 rally bonus；
    修正 MAX_RALLY_STEPS 应为 truncated 而非 terminated。

[PATCH 5] 镜像姿态修复（关键）：先用"局部法向"算姿态，再整体旋到世界系。
    原实现直接把镜像后的世界法向喂给 _calculate_orientation_from_normal，
    而该函数绕法向的 roll 依赖固定世界参考轴，导致 B 落到完全不同的 IK 分支
    （实测 max|qA-qB| = 2.83 rad）。A 的路径保持恒等，Stage 3 行为不变。

[PATCH 6] 过网速度兜底：仿真过程中记录真实的 y=0 穿越速度，
    当预测轨迹已不含穿越点时用它填充 obs[4:7]，杜绝 vel_at_net 全零。

[PATCH 7] 网高自动测量：从 net_link 的 AABB 读取真实网顶高度
    （scene_setup 里 z_net=0.83625 与规则值 0.76+0.1525 不一致，不再硬编码）。
"""
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pybullet as p
import pybullet_data
import time

from src.scene_setup import TableLoader, PingPongServer, RobotLoader, RandomBallLauncher
from src.trajectory_calculator import TrajectoryCalculator
from src.robot_controller import RobotController


def mirror_pos(pos):
    """世界坐标 → 镜像坐标（绕 Z 轴 180° 旋转）。用于 Agent B。"""
    return np.array([-pos[0], -pos[1], pos[2]], dtype=np.float32)


def mirror_vec(vec):
    """向量镜像（速度、法向量等）。绕 Z 轴 180°：(x,y,z) → (-x,-y,z)。"""
    return np.array([-vec[0], -vec[1], vec[2]], dtype=np.float32)


class HittingEnvV4SelfPlay(gym.Env):
    """
    双机械臂对打环境。

    Agent A（robot_a）在 Y=-2.5，打向 Y>0 半台。
    Agent B（robot_b）在 Y=+2.5，打向 Y<0 半台。

    观察/动作空间与 V3 完全一致（9D action, 10D obs）。
    对 Agent B，内部自动做坐标镜像，保证策略网络看到的永远是"自己在南侧"的视角。
    """
    metadata = {'render_modes': ['human'], 'render_fps': 240}

    # === 时序参数（沿用 V3）===
    SWING_DURATION = 0.14
    APPROACH_MIN_TIME = 0.20
    SIM_TIME_STEP = 1.0 / 240.0
    INITIAL_OBS_STEPS = 8
    POST_HIT_MAX_STEPS = 360
    POST_EPISODE_DWELL_STEPS = 60
    MISS_DWELL_STEPS = 60

    # === [PATCH 1] 脱拍等待 ===
    # 挥拍结束后，等球彻底离开球拍再做预测/交接。
    SEPARATION_MIN_STEPS = 3      # 至少空转这么多步
    SEPARATION_MAX_STEPS = 8     # 最多等 0.1s

    # === [PATCH 4] 对打奖励（Stage 4A: 鼓励长回合）===
    R_SUCCESSFUL_HIT = 7.0        # 每次成功过网
    R_RALLY_BONUS_SCALE = 4.0      # 回合数线性 bonus（0.5 → 1.0）
    R_LANDING_ON_OPPONENT = 14.0    # 球落在对手半台（合法回球）
    R_RALLY_BONUS_CAP = 20.0  # 新增：防止 rally 变长后 Q 失控
    R_MISS = -18.0                  # 自己失误（-1.0 → -2.0）
    R_HIT_BUT_FAIL = -7.0          # 打到了但下网/出台/落自己半台
    R_PROXIMITY_SCALE = 10.0        # shaping 权重（5.0 → 1.5）
    R_PROXIMITY_DECAY = 12.0       # 衰减更陡（8.0 → 15.0）
    R_LANDING_PRECISION_DECAY = 5.0
    R_LANDING_PRECISION_SCALE = 16.0

    # === 球台几何 ===
    TABLE_HEIGHT = 0.76
    TABLE_HALF_WIDTH = 0.7625      # 1.525 / 2
    TABLE_HALF_LENGTH = 1.37       # 2.74 / 2
    NET_HEIGHT_FALLBACK = 0.1525   # 测不到 net_link 时的兜底值

    # === [PATCH 5] 绕 Z 轴 180° 的四元数（PyBullet xyzw 序）===
    Q_Z180 = (0.0, 0.0, 1.0, 0.0)

    # === [PATCH 2] 准备姿态（保持全零：与 Stage 3 起手分布一致）===
    READY_POSE = [0.0] * 8

    MAX_RALLY_STEPS = 20  # 一个 episode 最多 20 次挥拍（防止无限对打）
    # === Stage 4B: 每拍随机目标(对齐 Stage 3)===
    TARGET_X_RANGE = (-0.40, 0.40)
    TARGET_Y_RANGE = ( 0.55, 1.25)   # 下界 0.55 而非 0.30,见下方说明
    RANDOMIZE_TARGET = True

    def __init__(self, render_mode=None, verbose=False):
        super().__init__()
        self.render_mode = render_mode
        self.verbose = verbose
        self.physics_client_id = p.connect(p.GUI if render_mode == 'human' else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())

        # === 场景模块 ===
        self.table_loader = TableLoader(self.physics_client_id,
                                        urdf_path="urdf/table/pingpong_table5.urdf")
        self.server = PingPongServer(self.physics_client_id)
        self.robot_loader_a = RobotLoader(self.physics_client_id)
        self.robot_loader_b = RobotLoader(self.physics_client_id)
        self.trajectory_calculator = TrajectoryCalculator()
        self.launcher = RandomBallLauncher(self.server)

        # === 动作空间（与 V3 一致，9D，"局部"视角）===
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

        # === 观察空间（10D，与 V3 一致）===
        self._obs_low = np.array([-0.8, -1.4, 0.7, 0, -10, -15, -10, -0.7, 0.5, 0.7],
                                 dtype=np.float32)
        self._obs_high = np.array([0.8, 0.0, 2.1, 2, 10, -0.1, 10, 0.7, 1.3, 0.8],
                                  dtype=np.float32)
        self.observation_space = spaces.Box(
            low=self._obs_low, high=self._obs_high, shape=(10,), dtype=np.float32
        )

        # === 场景一次性设置 ===
        p.setGravity(0, 0, -9.8, physicsClientId=self.physics_client_id)
        p.setTimeStep(self.SIM_TIME_STEP, physicsClientId=self.physics_client_id)
        p.setPhysicsEngineParameter(numSolverIterations=50,
                                    physicsClientId=self.physics_client_id)
        p.loadURDF("plane.urdf", physicsClientId=self.physics_client_id)

        self.table_id = self.table_loader.load()

        # === 加载两个机械臂（镜像）===
        # Agent A: 南侧 (Y=-2.5), 朝向 +Y
        self.robot_a_id, _, _ = self.robot_loader_a.load_robot(
            position=[0, -2.5, 0], rotation=[0, 0, 0]
        )
        # Agent B: 北侧 (Y=+2.5), 朝向 -Y（绕 Z 轴转 180°）
        self.robot_b_id, _, _ = self.robot_loader_b.load_robot(
            position=[0, 2.5, 0], rotation=[0, 0, np.pi]
        )

        self.controller_a = RobotController(
            self.robot_a_id, self.physics_client_id, sim_time_step=self.SIM_TIME_STEP
        )
        self.controller_b = RobotController(
            self.robot_b_id, self.physics_client_id, sim_time_step=self.SIM_TIME_STEP
        )

        self.scene_object_map = {
            self.table_id: 'table',
            self.robot_a_id: 'robot',
            self.robot_b_id: 'robot',
            0: 'ground',
        }
        self.server.setup_ball_shapes()

        # === [PATCH 7] 自动测量网顶高度 ===
        self.net_top_z = self._measure_net_top_z()

        # === 回合状态 ===
        self.ball_id = None
        self.predicted_trajectory = None
        self.current_agent = 'A'   # 'A' 或 'B'
        self.rally_count = 0       # 已完成的成功击球次数
        self.step_count = 0        # 已执行的 step 数
        self._hit_happened = False
        self._ball_vel_after_hit = None
        # [PATCH 6] 实测过网速度（兜底 obs[4:7]）
        self._net_cross_vel = None
        self._net_cross_z = None
        # 每次 step 内的目标区域（供 obs 用）
        self.current_target_2d = np.array([0.0, 1.0], dtype=np.float32)
        # 交接时预算的轨迹（诊断用）
        self._handover_analysis = None

    # ==================================================================
    # [PATCH 7] 网高测量
    # ==================================================================
    def _measure_net_top_z(self):
        """从 net_link 的 AABB 读取真实网顶高度。"""
        try:
            n = p.getNumJoints(self.table_id, physicsClientId=self.physics_client_id)
            for i in range(n):
                info = p.getJointInfo(self.table_id, i,
                                      physicsClientId=self.physics_client_id)
                if info[12].decode('utf-8') == 'net_link':
                    aabb = p.getAABB(self.table_id, i,
                                     physicsClientId=self.physics_client_id)
                    z = float(aabb[1][2])
                    if self.verbose:
                        print(f"[env] 实测网顶高度 net_top_z = {z:.4f} "
                              f"(台面上方 {z - self.TABLE_HEIGHT:.4f} m)")
                    return z
        except Exception as e:
            print(f"[env] 网高测量失败({e})，使用兜底值")
        return self.TABLE_HEIGHT + self.NET_HEIGHT_FALLBACK

    # ==================================================================
    # 坐标变换：world <-> agent-local
    # ==================================================================
    def _world_to_local(self, agent, pos_or_vec, is_vec=False):
        """世界坐标转 agent 局部坐标。A 是恒等变换，B 是镜像。"""
        if agent == 'A':
            return np.array(pos_or_vec, dtype=np.float32)
        return mirror_vec(pos_or_vec) if is_vec else mirror_pos(pos_or_vec)

    def _local_to_world(self, agent, pos_or_vec, is_vec=False):
        """agent 局部坐标转世界坐标（镜像是自逆的）。"""
        return self._world_to_local(agent, pos_or_vec, is_vec)

    def _get_controller(self, agent):
        return self.controller_a if agent == 'A' else self.controller_b

    def _get_robot_id(self, agent):
        return self.robot_a_id if agent == 'A' else self.robot_b_id

    def _other(self, agent):
        """返回对手 agent 标识。"""
        return 'B' if agent == 'A' else 'A'

    def _own_side_sign(self, agent):
        """agent 自己半台的 y 符号。A 在 y<0，B 在 y>0。"""
        return -1 if agent == 'A' else +1

    # ==================================================================
    # [PATCH 5] 镜像等价的姿态构造
    # ==================================================================
    def _make_target_orientation(self, agent, controller, paddle_normal_local):
        """
        用【局部】法向算拍面姿态，再整体旋到世界系。

        为什么不能直接喂镜像后的世界法向：
        _calculate_orientation_from_normal 只约束法向，绕法向的 roll 由某个
        固定世界参考轴决定。镜像后的法向会得到一个"不镜像"的 roll，
        使 B 落到完全不同的 IK 分支（实测 max|qA-qB| = 2.83 rad）。

        本实现保证 q_B_world = Q_Z180 ⊗ q_A_world 严格成立；
        且 agent == 'A' 时为恒等，Stage 3 行为完全不变。
        """
        orn_local = controller._calculate_orientation_from_normal(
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
        """把指定 agent 的手臂驱动回准备姿态（每个 sim step 调用一次）。"""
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
    # [PATCH 6] 带过网速度记录的单步仿真
    # ==================================================================
    def _sim_step(self):
        """
        单步仿真 + 空气动力学 + 记录球穿越 y=0 时的真实速度。

        记录的值用于兜底 obs[4:7]：当交接时球已越过网面，
        接球方的预测轨迹不再包含 y=0 穿越点，此时用实测值填充。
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
            time.sleep(self.SIM_TIME_STEP)

    def _get_ball_state(self):
        """返回 (pos, vel, ang_vel)，球已消失则返回 (None, None, None)。"""
        try:
            pos, _ = p.getBasePositionAndOrientation(
                self.ball_id, self.physics_client_id)
            vel, ang = p.getBaseVelocity(self.ball_id, self.physics_client_id)
            return np.array(pos), np.array(vel), np.array(ang)
        except (p.error, TypeError):
            return None, None, None

    # ==================================================================
    # Gym API
    # ==================================================================
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # 清球
        if self.ball_id is not None:
            self.server.remove_ball(self.ball_id)
            self.ball_id = None

        # 复位两个机械臂到 READY_POSE
        for ctrl, rid in [(self.controller_a, self.robot_a_id),
                          (self.controller_b, self.robot_b_id)]:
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

        # 回合状态复位
        self.current_agent = 'A'
        self.rally_count = 0
        self.step_count = 0
        self._hit_happened = False
        self._ball_vel_after_hit = None
        self._net_cross_vel = None
        self._net_cross_z = None
        self._handover_analysis = None
        self.predicted_trajectory = None

        # 发球给 Agent A（球飞向 Y<0）
        self.ball_id = self.launcher.launch_ball()

        # 生成 A 视角的 observation
        obs = self._generate_observation('A')
        info = {'agent': 'A', 'rally': 0}
        return obs, info

    def step(self, action):
        """
        执行当前 agent 的一次挥拍。
        动作 action 是当前 agent 局部坐标系下的 9D 向量。
        """
        self.step_count += 1
        agent = self.current_agent

        # 1. 动作解包（局部坐标）+ 裁剪到合法盒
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

        # 3. 找预测轨迹上离 hit_point 最近的时刻
        contact_step = self._find_contact_step(hit_point, max_dist=0.12)
        if contact_step is None:
            if self.verbose and self.predicted_trajectory:
                traj = np.array(self.predicted_trajectory)
                d = np.linalg.norm(traj - hit_point, axis=1)
                i = int(np.argmin(d))
                print(f"    [fail] far_from_traj d={d[i]:.3f} "
                      f"want={np.round(hit_point, 3)} "
                      f"near={np.round(traj[i], 3)} "
                      f"traj_y=[{traj[:, 1].min():.2f},{traj[:, 1].max():.2f}] "
                      f"traj_z=[{traj[:, 2].min():.2f},{traj[:, 2].max():.2f}]")
            return self._finalize_step("missed_far_from_traj", hit_point_local,
                                       swing_velocity_local, None)

        half_swing_steps = int(round((self.SWING_DURATION / 2) / self.SIM_TIME_STEP))
        approach_steps = contact_step - half_swing_steps
        min_approach_steps = int(round(self.APPROACH_MIN_TIME / self.SIM_TIME_STEP))
        if approach_steps < min_approach_steps:
            return self._finalize_step("missed_insufficient_time", hit_point_local,
                                       swing_velocity_local, None)

        # 4. 计算三个关键位姿（世界系）
        HALF = self.SWING_DURATION / 2
        pre_hit_pos = hit_point - swing_velocity * HALF
        post_hit_pos = hit_point + swing_velocity * HALF

        # 5. IK 求解（[PATCH 5] 镜像等价的姿态构造）
        controller = self._get_controller(agent)
        try:
            target_orn = self._make_target_orientation(
                agent, controller, paddle_normal_local)
            q_pre = self._ik_solve(controller, pre_hit_pos, target_orn)
            q_hit = self._ik_solve(controller, hit_point, target_orn)
            q_post = self._ik_solve(controller, post_hit_pos, target_orn)
        except Exception as e:
            return self._finalize_step(f"ik_error:{e}", hit_point_local,
                                       swing_velocity_local, None)

        # 6. 执行三阶段挥拍
        current_q, _ = controller.get_joint_states()
        q_current = list(current_q[:8])

        if self.verbose:
            dq = np.max(np.abs(np.array(q_current) - np.array(self.READY_POSE[:8])))
            print(f"    [diag] agent={agent} rally={self.rally_count} "
                  f"起手残差={dq:.3f}rad approach={approach_steps}步")

        SETTLE_RATIO = 0.20
        settle_steps = max(20, int(approach_steps * SETTLE_RATIO))
        ramp_steps = max(1, approach_steps - settle_steps)

        self._hit_happened = False
        self._ball_vel_after_hit = None

        # Phase 1: approach（ramp + settle）—— 全部传 active_agent，闲置臂持续回位
        self._execute_joint_interp(controller, q_current, q_pre, ramp_steps,
                                   watch_collision=False, active_agent=agent)
        self._execute_joint_interp(controller, q_pre, q_pre, settle_steps,
                                   watch_collision=False, active_agent=agent)
        # Phase 2: swing (pre_hit → hit)
        self._execute_joint_interp(controller, q_pre, q_hit, half_swing_steps,
                                   watch_collision=True, active_agent=agent)
        # Phase 3: follow-through
        self._execute_joint_interp(controller, q_hit, q_post, half_swing_steps,
                                   watch_collision=True, active_agent=agent)

        # 7. 观察击球结果
        outcome, landing_pos = self._observe_post_hit(agent)

        return self._finalize_step(outcome, hit_point_local, swing_velocity_local,
                                   landing_pos)

    # ==================================================================
    # 内部工具方法
    # ==================================================================
    def _find_contact_step(self, hit_point, max_dist=0.20):
        if not self.predicted_trajectory:
            return None
        traj = np.array(self.predicted_trajectory)
        dists = np.linalg.norm(traj - hit_point, axis=1)
        idx = int(np.argmin(dists))
        if dists[idx] > max_dist:
            return None
        return idx

    def _ik_solve(self, controller, position, orientation):
        joint_poses = p.calculateInverseKinematics(
            bodyUniqueId=controller.robot_id,
            endEffectorLinkIndex=controller.red_rubber_link_index,
            targetPosition=list(position),
            targetOrientation=list(orientation),
            lowerLimits=controller.ll, upperLimits=controller.ul,
            jointRanges=controller.jr, restPoses=controller.rp,
            maxNumIterations=100,
            physicsClientId=self.physics_client_id
        )
        return list(joint_poses[:8])

    # === [PATCH 3] 碰撞归属判断 ===
    def _is_active_paddle_hit(self, event, agent):
        """判断 collision event 是否为『指定 agent 的球拍』击中球。"""
        if not event or event.get('collided_with') != 'robot':
            return False
        lname = event.get('link_name', '') or ''
        if 'rubber_link' not in lname:
            return False

        bid = event.get('body_id', None)
        if bid is not None:                      # 首选：严格判断
            return bid == self._get_robot_id(agent)

        pos = event.get('position', None)        # 回退：几何判断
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

            # 【新增】不管 watch_collision，都监视球的异常碰撞
            if self.verbose and self.ball_id is not None:
                pos, vel, _ = self._get_ball_state()
                if pos is not None:
                    try:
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
                event = self.server.check_and_record_collision(
                    self.ball_id, self.scene_object_map)
                if self._is_active_paddle_hit(event, active_agent):
                    self._hit_happened = True
                    _, vel, _ = self._get_ball_state()
                    self._ball_vel_after_hit = (
                        vel.astype(np.float32) if vel is not None
                        else np.zeros(3, dtype=np.float32))

    # ==================================================================
    # [PATCH 1] 击球后裁决：脱拍即交接
    # ==================================================================
    def _classify_flight_event(self, event, own):
        """把飞行中的碰撞事件翻译成 outcome；无关事件返回 None。"""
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
        return None   # 撞到机械臂等：忽略，球继续飞

    def _observe_post_hit(self, agent):
        """
        击球后裁决。

        流程：
          A) 空转若干步让球彻底脱离球拍（同时两臂开始回位）；
          B) 用 RK4 从当前状态预测：是否过网、首次落点是否在对手界内；
          C) 立即把控制权交给对手。

        为什么在这里就交接（而不是等球飞到网前或落台）：
          - Stage 3 的 obs 是在"球位于对方半台、离网约 1.2m"时生成的；
            而击球点 y∈[-1.8,-0.5] 正是离网 0.5~1.8m，脱拍瞬间分布最吻合。
          - 交接越早，接球方的 approach 时间越充裕。
          - 落台后交接会让预测轨迹不再穿过 y=0（vel_at_net 归零）
            且 first_landing_point 变成第二次弹跳（常在台外）。
        """
        own = self._own_side_sign(agent)
        opp = -own

        # [PATCH 6] 本次交换的过网速度重新开始记录
        self._net_cross_vel = None
        self._net_cross_z = None
        self._handover_analysis = None

        if not self._hit_happened:
            for _ in range(self.MISS_DWELL_STEPS):
                self._hold_ready_all()
                self._sim_step()
            return "missed", None

        # ---------- Phase A: 等球脱拍 ----------
        for i in range(self.SEPARATION_MAX_STEPS):
            self._hold_ready_all()
            self._sim_step()

            ball_pos, _, _ = self._get_ball_state()
            if ball_pos is None:
                return "hit_but_out", None

            res = self._classify_flight_event(
                self.server.check_and_record_collision(
                    self.ball_id, self.scene_object_map), own)
            if res is not None:
                return res

            if ball_pos[2] < -0.1:
                return "hit_but_out", None

            if i + 1 >= self.SEPARATION_MIN_STEPS:
                try:
                    contacts = p.getContactPoints(
                        bodyA=self.ball_id, physicsClientId=self.physics_client_id)
                except p.error:
                    return "hit_but_out", None
                if len(contacts) == 0:
                    break

        # ---------- Phase B: 预测裁决 ----------
        ball_pos, vel, ang = self._get_ball_state()
        if ball_pos is None:
            return "hit_but_out", None

        traj, ana = self.trajectory_calculator \
            .calculate_trajectory_with_analysis_rk4(
                start_pos=ball_pos.tolist(),
                initial_vel=vel.tolist(),
                initial_ang_vel=ang.tolist(),
                table_z=self.TABLE_HEIGHT, dt=self.SIM_TIME_STEP)

        if not traj:
            return "hit_but_out", None

        # B1. 过网判定
        already_crossed = (ball_pos[1] * opp > 0.0)
        if already_crossed:
            # 期间没有 net_link 事件（否则 Phase A 已返回），说明确实飞过去了
            net_ok = True
        else:
            net_ok = False
            for q1, q2 in zip(traj[:-1], traj[1:]):
                if (q1[1] > 0.0) != (q2[1] > 0.0):
                    net_ok = (max(q1[2], q2[2]) >= self.net_top_z)
                    break
            if not net_ok:
                return "hit_but_net", None

        # B2. 首次落点界内判定
        lp = ana.get('first_landing_point')
        if lp is None:
            return "hit_but_no_land", None
        lp = np.array(lp, dtype=np.float32)

        if lp[1] * own > 0.0:
            return "hit_but_land_self", lp
        in_bounds = (abs(lp[0]) <= self.TABLE_HALF_WIDTH and
                     0.0 < lp[1] * opp <= self.TABLE_HALF_LENGTH)
        if not in_bounds:
            return "hit_but_out", lp
        if self.verbose:
            print(f"    [hand] {agent}->{self._other(agent)} "
                  f"ball_y={ball_pos[1]:+.3f} |v|={np.linalg.norm(vel):.2f} "
                  f"v={np.round(vel, 2)} land={np.round(lp, 3)}")

        self._handover_analysis = ana
        return "hit_and_land_opponent", lp

    # ==================================================================
    # Observation
    # ==================================================================
    def _generate_observation(self, agent, warmup_steps=None):
        # 让球飞一小段时间，累积速度信息；期间两臂保持 ready
        if warmup_steps is None:
            warmup_steps = self.INITIAL_OBS_STEPS
        for _ in range(warmup_steps):
            self._hold_ready_all()
            self._sim_step()

        pos, vel, ang_vel = self._get_ball_state()
        if pos is None:
            self.predicted_trajectory = []
            return np.zeros(self.observation_space.shape, dtype=np.float32)

        # 预测轨迹（世界坐标）
        self.predicted_trajectory, analysis = \
            self.trajectory_calculator.calculate_trajectory_with_analysis_rk4(
                start_pos=pos.tolist(), initial_vel=vel.tolist(),
                initial_ang_vel=ang_vel.tolist(),
                table_z=self.TABLE_HEIGHT, dt=self.SIM_TIME_STEP
            )

        landing = analysis.get('first_landing_point') or [0, 0, 0]

        # === obs[4:7] 过网速度：先扫预测轨迹，扫不到就用实测值兜底 ===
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

        # 目标点:局部视角下 y>0 为对手方向
        # 目标点:局部视角下 y>0 为对手方向
        if self.RANDOMIZE_TARGET:
            tx = float(self.np_random.uniform(*self.TARGET_X_RANGE))
            ty = float(self.np_random.uniform(*self.TARGET_Y_RANGE))
        else:
            tx, ty = 0.0, 1.0
        target_local = np.array([tx, ty, self.TABLE_HEIGHT], dtype=np.float32)
        self.current_target_2d = target_local[:2].copy()

        obs_7d = np.array([
            landing_local[0], landing_local[1],
            analysis.get('max_height', 0), analysis.get('flight_time', 0),
            vel_at_net_local[0], vel_at_net_local[1], vel_at_net_local[2]
        ], dtype=np.float32)

        obs = np.concatenate([obs_7d, target_local]).astype(np.float32)

        if self.verbose:
            oob = np.where((obs < self._obs_low - 1e-4) |
                           (obs > self._obs_high + 1e-4))[0]
            tag = f" [OOB dims={oob.tolist()}]" if len(oob) else ""
            print(f"    [obs ] agent={agent} rally={self.rally_count} "
                  f"landing={np.round(obs[0:2], 3)} t={obs[3]:.3f} "
                  f"v_net={np.round(obs[4:7], 2)}{tag}")

        return np.clip(obs, self._obs_low, self._obs_high)

    # ==================================================================
    # 奖励与终止
    # ==================================================================
    def _finalize_step(self, outcome, hit_point_local, swing_velocity_local,
                       landing_pos):
        reward, info = self._calculate_reward(outcome, hit_point_local,
                                              swing_velocity_local, landing_pos)
        info['agent'] = self.current_agent
        info['rally'] = self.rally_count
        info['outcome'] = outcome
        info['target_2d'] = np.asarray(self.current_target_2d,
                                       dtype=np.float32).tolist()
        if outcome == "hit_and_land_opponent" and landing_pos is not None:
            lp_l = self._world_to_local(self.current_agent, landing_pos)
            info['land_xy'] = [float(lp_l[0]), float(lp_l[1])]

        if landing_pos is not None:
            info['landing_pos'] = np.asarray(landing_pos, dtype=np.float32).tolist()

        success = (outcome == "hit_and_land_opponent")

        # [PATCH 4] 区分 terminated / truncated
        terminated = not success
        truncated = success and (self.step_count >= self.MAX_RALLY_STEPS)

        if success:
            # 即使 truncated 也生成真实 next_obs，便于 SB3 正确 bootstrap
            self.rally_count += 1
            self.current_agent = self._other(self.current_agent)
            next_obs = self._generate_observation(self.current_agent,warmup_steps=0)
        else:
            dwell = self.POST_EPISODE_DWELL_STEPS if self.render_mode == 'human' else 0
            for _ in range(dwell):
                self._hold_ready_all()
                self._sim_step()
            next_obs = np.zeros(self.observation_space.shape, dtype=np.float32)

        info['rally_length'] = self.rally_count
        if self.verbose:
            print(f"    [rslt] {outcome:26s} r={reward:+.3f} "
                  f"term={terminated} trunc={truncated} rally={self.rally_count}")
        return next_obs, reward, terminated, truncated, info

    def _calculate_reward(self, outcome, hit_point_local, swing_velocity_local,
                          landing_pos):
        info = {'outcome': outcome}
        reward = 0.0

        if outcome == "hit_and_land_opponent":
            reward += self.R_SUCCESSFUL_HIT + self.R_LANDING_ON_OPPONENT
            reward += min(self.R_RALLY_BONUS_CAP,
                          self.R_RALLY_BONUS_SCALE * (self.rally_count + 1))
            if landing_pos is not None:
                lp_local = self._world_to_local(self.current_agent, landing_pos)
                dist = float(np.linalg.norm(lp_local[:2] - self.current_target_2d))
                reward += self.R_LANDING_PRECISION_SCALE * np.exp(
                    -self.R_LANDING_PRECISION_DECAY * dist)
                info['landing_dist_to_target'] = dist


        elif outcome in ("hit_but_land_self", "hit_but_net", "hit_but_out"):
            reward += self.R_HIT_BUT_FAIL
        elif outcome == "hit_but_no_land":
            reward += self.R_HIT_BUT_FAIL
        else:  # missed / missed_far_from_traj / missed_insufficient_time / ik_error
            reward += self.R_MISS

        # [PATCH 4] Proximity shaping（弱化版）
        # [PATCH 4+] Proximity shaping：只在【没碰到球】时给
        if (not outcome.startswith("hit")) and self.predicted_trajectory:
            hit_point_world = self._local_to_world(
                self.current_agent, hit_point_local, is_vec=False)
            d = self.trajectory_calculator.calculate_distance_to_trajectory(
                point=hit_point_world, trajectory=self.predicted_trajectory
            )
            proximity = self.R_PROXIMITY_SCALE * np.exp(-self.R_PROXIMITY_DECAY * d)
            reward += proximity
            info['proximity_reward'] = float(proximity)
            info['distance_to_path'] = float(d)

        info['total_reward'] = float(reward)
        return float(reward), info


    # ==================================================================
    # 调试工具
    # ==================================================================
    def check_mirror_symmetry(self, hit_point_local=(0.1, -1.2, 1.0),
                              normal_local=(0.05, 0.9, 0.3)):
        """
        给 A 和 B 喂『镜像等价』的同一个局部动作，对比世界姿态与 IK 解。
        通过标准：
          1) q_B_world ≈ Q_Z180 ⊗ q_A_world  （姿态镜像等价）
          2) max|qA - qB| < 0.05 rad          （关节构型一致）
        """
        out = {}
        for agent in ('A', 'B'):
            ctrl = self._get_controller(agent)
            hp = self._local_to_world(agent, np.array(hit_point_local), is_vec=False)
            nl = np.array(normal_local, dtype=np.float64)
            nl = nl / np.linalg.norm(nl)
            orn = self._make_target_orientation(agent, ctrl, nl)
            q = self._ik_solve(ctrl, hp, orn)
            out[agent] = {'hit': np.round(hp, 3),
                          'orn': np.round(np.array(orn), 4),
                          'q': np.round(np.array(q), 3)}

        _, expected_b = p.multiplyTransforms(
            [0, 0, 0], list(self.Q_Z180),
            [0, 0, 0], [float(v) for v in out['A']['orn']])
        expected_b = np.array(expected_b)

        print("=== Mirror symmetry check ===")
        for a in ('A', 'B'):
            print(f"  {a}: hit={out[a]['hit']}  orn={out[a]['orn']}")
            print(f"      q = {out[a]['q']}")
        print(f"  期望 q_B_world (= Q_Z180 ⊗ q_A) = {np.round(expected_b, 4)}")
        d_orn = min(np.linalg.norm(np.array(out['B']['orn']) - expected_b),
                    np.linalg.norm(np.array(out['B']['orn']) + expected_b))
        dq = np.abs(np.array(out['A']['q']) - np.array(out['B']['q']))
        print(f"  姿态误差 |Δorn| = {d_orn:.5f}   （应 < 1e-5）")
        print(f"  |qA - qB| = {np.round(dq, 4)}   max = {dq.max():.5f}  "
              f"（应 < 0.05）")
        print("  → " + ("PASS ✓" if (d_orn < 1e-4 and dq.max() < 0.05)
                        else "FAIL ✗"))
        return out

    def close(self):
        p.disconnect(self.physics_client_id)
