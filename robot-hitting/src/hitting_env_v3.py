# src/hitting_env_v3.py
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pybullet as p
import pybullet_data
import time

from src.scene_setup import TableLoader, PingPongServer, RobotLoader, RandomBallLauncher
from src.trajectory_calculator import TrajectoryCalculator
from src.robot_controller import RobotController


class HittingEnvV3(gym.Env):
    """
    真正挥拍击球环境 (Option B).

    动作空间 (9D):
        [0:3] hit_point       期望击球点位置 (x,y,z)
        [3:6] paddle_normal   拍面法向量 (nx,ny,nz), 自动归一化
        [6:9] swing_velocity  挥拍中心线速度 (vx,vy,vz), m/s

    执行流程:
        A. 找到球到达 hit_point 附近的时间 t_contact
        B. 计算 pre_hit_pos = hit_point - v_swing * HALF
           计算 post_hit_pos = hit_point + v_swing * HALF
        C. Phase 1: 当前位姿 → pre_hit_pos (approach)
        D. Phase 2: pre_hit_pos → hit_point (加速击球)
        E. Phase 3: hit_point → post_hit_pos (跟随)
        F. Phase 4: 观察球飞行结果，判定 outcome
    """
    metadata = {'render_modes': ['human'], 'render_fps': 240}

    # 挥拍时间参数
    SWING_DURATION = 0.14              # 挥拍全程 (pre_hit → post_hit)
    APPROACH_MIN_TIME = 0.20           # 接近阶段最短时间，太短则判 miss
    SIM_TIME_STEP = 1.0 / 240.0
    INITIAL_OBS_STEPS = 8
    POST_HIT_MAX_STEPS = 360           # 击球后最多观察 1.5s
    POST_EPISODE_DWELL_STEPS = 200  # GUI 模式下 episode 结束后再空转多少步 (~1.25s @ 240Hz)

    # 奖励系数
    R_HIT_AND_LAND_OPPONENT = 50.0
    R_LANDING_PRECISION_SCALE = 30.0
    R_LANDING_PRECISION_DECAY = 3.0
    R_HIT_BUT_LAND_SELF = -5.0
    R_HIT_BUT_NET = -3.0
    R_HIT_BUT_OUT = -3.0
    R_MISSED = -50.0
    R_PROXIMITY_SCALE = 10.0
    R_PROXIMITY_DECAY = 8.0
    R_SPEED_BONUS_SCALE = 0.5
    R_SPEED_BONUS_CAP = 5.0


    TABLE_HEIGHT = 0.76

    def __init__(self, render_mode=None, verbose=False):
        super().__init__()
        self.current_target_2d = np.array([0.0, 1.0], dtype=np.float32)
        self.render_mode = render_mode
        self.physics_client_id = p.connect(p.GUI if render_mode == 'human' else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        self.verbose = verbose  # ← 新增
        # 模块加载
        self.table_loader = TableLoader(self.physics_client_id)
        self.server = PingPongServer(self.physics_client_id)
        self.robot_loader = RobotLoader(self.physics_client_id)
        self.trajectory_calculator = TrajectoryCalculator()
        self.intelligent_launcher = RandomBallLauncher(self.server)

        # ===== 动作空间 (9D) =====
        hit_pos_low  = np.array([-1.0, -1.8, 0.85], dtype=np.float32)
        hit_pos_high = np.array([ 1.0, -0.5, 1.50], dtype=np.float32)
        normal_low   = np.array([-1.0, 0.1, 0.0], dtype=np.float32)
        normal_high  = np.array([ 1.0, 1.0, 1.0], dtype=np.float32)
        swing_low    = np.array([-3.0, 1.0, -1.0], dtype=np.float32)
        swing_high   = np.array([ 3.0, 6.0, 3.0], dtype=np.float32)
        self.action_space = spaces.Box(
            low=np.concatenate([hit_pos_low, normal_low, swing_low]),
            high=np.concatenate([hit_pos_high, normal_high, swing_high]),
            shape=(9,), dtype=np.float32
        )

        # ===== 观察空间 (10D, 与 V2 保持兼容) =====
        obs_low = np.array([-0.8, -1.4, 0.7, 0, -10, -15, -10, -0.7, 0.5, 0.7], dtype=np.float32)
        obs_high = np.array([0.8, 0.0, 1.5, 2, 10, -0.1, 10, 0.7, 1.3, 0.8], dtype=np.float32)
        self.observation_space = spaces.Box(low=obs_low, high=obs_high, shape=(10,), dtype=np.float32)

        # 场景一次性设置
        p.setGravity(0, 0, -9.8, physicsClientId=self.physics_client_id)
        p.setTimeStep(self.SIM_TIME_STEP, physicsClientId=self.physics_client_id)
        p.setPhysicsEngineParameter(numSolverIterations=50, physicsClientId=self.physics_client_id)
        p.loadURDF("plane.urdf", physicsClientId=self.physics_client_id)

        self.table_id = self.table_loader.load()
        self.robot_id, _, _ = self.robot_loader.load_robot(position=[0, -2.5, 0])
        self.robot_controller = RobotController(self.robot_id, self.physics_client_id,
                                                sim_time_step=self.SIM_TIME_STEP)
        self.scene_object_map = {self.table_id: 'table', self.robot_id: 'robot', 0: 'ground'}
        self.server.setup_ball_shapes()

        self.ball_id = None
        self.predicted_trajectory = None
        self._hit_happened = False
        self._ball_vel_after_hit = None


    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if self.ball_id is not None:
            self.server.remove_ball(self.ball_id)
            self.ball_id = None
        # 复位机器人
        joint_indices = self.robot_controller.controllable_joint_indices  # ← 加这一行

        for idx in self.robot_controller.controllable_joint_indices:
            p.resetJointState(self.robot_id, idx, 0.0, 0.0, physicsClientId=self.physics_client_id)

            # [新增] 同步电机目标到 0，避免残留的挥拍目标把关节猛拉回去
        num_joints = len(joint_indices)
        p.setJointMotorControlArray(
                bodyUniqueId=self.robot_id,
                jointIndices=joint_indices,
                controlMode=p.POSITION_CONTROL,
                targetPositions=[0.0] * num_joints,
                targetVelocities=[0.0] * num_joints,
                forces=[5000] * num_joints,
                physicsClientId=self.physics_client_id
            )
        # ★ 关键顺序修正：先设定本 episode 的目标，再生成 observation
        if options is not None and 'target' in options:
            t = options['target']
            self.current_target_2d = np.array([t[0], t[1]], dtype=np.float32)
        else:
            self.current_target_2d = np.array([0.0, 1.0], dtype=np.float32)  # 默认

        # 发球
        launch_target = None
        if options is not None and 'launch_target' in options:
            launch_target = np.asarray(options['launch_target'], dtype=np.float32)
        self.ball_id = self.intelligent_launcher.launch_ball(target_point_2d=launch_target)

        self._hit_happened = False
        self._ball_vel_after_hit = None
        observation = self._generate_observation()
        info = {'predicted_trajectory_len': len(self.predicted_trajectory) if self.predicted_trajectory else 0}


        return observation, info


    def _generate_observation(self):
        for _ in range(self.INITIAL_OBS_STEPS):
            p.stepSimulation(physicsClientId=self.physics_client_id)
            self.server.update_aerodynamics()
            if self.render_mode == 'human':
                time.sleep(self.SIM_TIME_STEP)

        try:
            pos, _ = p.getBasePositionAndOrientation(self.ball_id, self.physics_client_id)
            vel, ang_vel = p.getBaseVelocity(self.ball_id, self.physics_client_id)  # 改：也取角速度
        except p.error:
            self.predicted_trajectory = []
            return np.zeros(self.observation_space.shape, dtype=np.float32)

        self.predicted_trajectory, analysis = self.trajectory_calculator.calculate_trajectory_with_analysis_rk4(
            start_pos=pos, initial_vel=vel, initial_ang_vel=ang_vel,
            table_z=self.TABLE_HEIGHT, dt=self.SIM_TIME_STEP
        )

        landing = analysis.get('first_landing_point') or [0, 0, 0]
        vel_at_net = np.zeros(3, dtype=np.float32)
        if self.predicted_trajectory:
            for i in range(len(self.predicted_trajectory) - 1):
                p1, p2 = self.predicted_trajectory[i], self.predicted_trajectory[i + 1]
                if p1[1] > 0 and p2[1] <= 0:
                    vel_at_net = (np.array(p2) - np.array(p1)) / self.SIM_TIME_STEP
                    break

        obs_7d = np.array([
            landing[0], landing[1],
            analysis.get('max_height', 0), analysis.get('flight_time', 0),
            vel_at_net[0], vel_at_net[1], vel_at_net[2]
        ], dtype=np.float32)
        target_3d = np.array([self.current_target_2d[0], self.current_target_2d[1],
                              self.TABLE_HEIGHT], dtype=np.float32)
        return np.concatenate([obs_7d, target_3d])

    def _find_contact_step(self, hit_point, max_dist=0.20):
        """返回预测轨迹上最接近 hit_point 的点的索引（=步数）。"""
        if not self.predicted_trajectory:
            return None
        traj = np.array(self.predicted_trajectory)
        dists = np.linalg.norm(traj - hit_point, axis=1)
        idx = int(np.argmin(dists))
        if dists[idx] > max_dist:
            return None
        return idx

    def _ik_solve(self, position, orientation):
        rc = self.robot_controller
        joint_poses = p.calculateInverseKinematics(
            bodyUniqueId=rc.robot_id,
            endEffectorLinkIndex=rc.red_rubber_link_index,
            targetPosition=list(position),
            targetOrientation=list(orientation),
            lowerLimits=rc.ll, upperLimits=rc.ul, jointRanges=rc.jr, restPoses=rc.rp,
            maxNumIterations=100,
            physicsClientId=self.physics_client_id
        )
        return list(joint_poses[:8])

    def _execute_joint_interp(self, q_start, q_end, num_steps, watch_collision=False):
        """在 num_steps 步内线性插值执行关节轨迹。"""
        q_start = np.array(q_start)
        q_end = np.array(q_end)
        for i in range(num_steps):
            progress = (i + 1) / num_steps
            target_q = q_start + (q_end - q_start) * progress
            self.robot_controller.set_joint_positions(target_q.tolist())
            p.stepSimulation(physicsClientId=self.physics_client_id)
            self.server.update_aerodynamics()

            # ← 只加这一段
            if getattr(self, '_on_step_cb', None) is not None:
                self._on_step_cb(self)


            if watch_collision and not self._hit_happened:
                event = self.server.check_and_record_collision(self.ball_id, self.scene_object_map)
                if event and event['collided_with'] == 'robot' and 'rubber_link' in event['link_name']:
                    self._hit_happened = True
                    try:
                        vel, _ = p.getBaseVelocity(self.ball_id, self.physics_client_id)
                        self._ball_vel_after_hit = np.array(vel, dtype=np.float32)
                    except p.error:
                        self._ball_vel_after_hit = np.zeros(3, dtype=np.float32)

            if self.render_mode == 'human':
                time.sleep(self.SIM_TIME_STEP)

    def step(self, action):
        hit_point = np.array(action[0:3], dtype=np.float64)
        paddle_normal = np.array(action[3:6], dtype=np.float64)
        swing_velocity = np.array(action[6:9], dtype=np.float64)

        n = np.linalg.norm(paddle_normal)
        paddle_normal = paddle_normal / n if n > 1e-6 else np.array([0., 1., 0.1])

        # 1. 找碰撞时间
        contact_step = self._find_contact_step(hit_point, max_dist=0.20)
        if contact_step is None:
            return self._finalize("missed_far_from_traj", hit_point, swing_velocity, None)

        half_swing_steps = int(round((self.SWING_DURATION / 2) / self.SIM_TIME_STEP))
        approach_steps = contact_step - half_swing_steps
        min_approach_steps = int(round(self.APPROACH_MIN_TIME / self.SIM_TIME_STEP))
        if approach_steps < min_approach_steps:
            return self._finalize("missed_insufficient_time", hit_point, swing_velocity, None)

        # 2. 计算三个关键位姿
        HALF = self.SWING_DURATION / 2
        pre_hit_pos = hit_point - swing_velocity * HALF
        post_hit_pos = hit_point + swing_velocity * HALF

        # 3. IK 解算
        try:
            target_orn = self.robot_controller._calculate_orientation_from_normal(paddle_normal.tolist())
            q_pre = self._ik_solve(pre_hit_pos, target_orn)
            q_hit = self._ik_solve(hit_point, target_orn)
            q_post = self._ik_solve(post_hit_pos, target_orn)
        except Exception as e:
            return self._finalize(f"ik_error:{e}", hit_point, swing_velocity, None)

        # 4. 执行三阶段
        current_q, _ = self.robot_controller.get_joint_states()
        q_current = list(current_q[:8])

        # Phase 1: approach —— 前 80% 时间线性插值，后 20% 保持在 q_pre 让 PD 稳定
        SETTLE_RATIO = 0.20
        settle_steps = max(20, int(approach_steps * SETTLE_RATIO))  # 至少 20 步 (~83ms)
        ramp_steps = approach_steps - settle_steps

        if self.verbose:

            print(f"[DIAG-fix1] approach_steps={approach_steps} ramp_steps={ramp_steps} settle_steps={settle_steps}")

        self._execute_joint_interp(q_current, q_pre, ramp_steps, watch_collision=False)
        self._execute_joint_interp(q_pre, q_pre, settle_steps, watch_collision=False)  # 保持

        # ================= 诊断日志 =================
        # 检查 phase1 结束时：拍子实际位置 vs 目标位置；球实际位置 vs 预测位置

        # ================= 诊断日志（仅 verbose 模式）=================
        if self.verbose:
            paddle_state = p.getLinkState(
                self.robot_id,
                self.robot_controller.red_rubber_link_index,
                physicsClientId=self.physics_client_id
            )
            paddle_pos_actual = np.array(paddle_state[0])

            try:
                ball_pos_actual, _ = p.getBasePositionAndOrientation(self.ball_id, self.physics_client_id)
                ball_pos_actual = np.array(ball_pos_actual)
            except p.error:
                ball_pos_actual = np.array([np.nan, np.nan, np.nan])

            pred_idx = min(approach_steps, len(self.predicted_trajectory) - 1)
            ball_pos_predicted = np.array(self.predicted_trajectory[pred_idx])

            paddle_err = float(np.linalg.norm(paddle_pos_actual - pre_hit_pos))

            actual_q_full, actual_qdot_full = self.robot_controller.get_joint_states()
            q_actual = np.array(actual_q_full[:8])
            q_target = np.array(q_pre[:8])
            qdot_actual = np.array(actual_qdot_full[:8])
            ll = np.array(self.robot_controller.ll[:8])
            ul = np.array(self.robot_controller.ul[:8])
            joint_err = q_actual - q_target

            print("[DIAG] === after settle ({}steps) ===".format(settle_steps))
            for i in range(8):
                at_lim = ""
                if abs(q_actual[i] - ll[i]) < 0.02:
                    at_lim = "  *AT_LOWER_LIM*"
                elif abs(q_actual[i] - ul[i]) < 0.02:
                    at_lim = "  *AT_UPPER_LIM*"
                over_lim = ""
                if q_target[i] < ll[i] - 1e-3 or q_target[i] > ul[i] + 1e-3:
                    over_lim = "  *TARGET_OUT_OF_RANGE*"
                print(f"   J{i}: tgt={q_target[i]:+.3f}  act={q_actual[i]:+.3f}  "
                      f"err={joint_err[i]:+.3f}  qdot={qdot_actual[i]:+7.2f}  "
                      f"lim=[{ll[i]:+.3f},{ul[i]:+.3f}]{at_lim}{over_lim}")
            print(f"[DIAG]   max|err|={np.max(np.abs(joint_err)):.4f} rad  "
                  f"max|qdot|={np.max(np.abs(qdot_actual)):.2f} rad/s")

            ball_err = float(np.linalg.norm(ball_pos_actual - ball_pos_predicted))
            print(f"[DIAG] phase1 done | contact_step={contact_step} approach_steps={approach_steps}")
            print(f"[DIAG]   paddle: target(pre_hit)={pre_hit_pos.round(3)}  "
                  f"actual={paddle_pos_actual.round(3)}  err={paddle_err:.3f}m")
            print(f"[DIAG]   ball:   predicted={ball_pos_predicted.round(3)}  "
                  f"actual={ball_pos_actual.round(3)}  err={ball_err:.3f}m")
        # ================= 诊断结束 =================

        # Phase 2: swing (approach → hit)
        self._execute_joint_interp(q_pre, q_hit, half_swing_steps, watch_collision=True)

    # Phase 3: follow-through (hit → post)
        self._execute_joint_interp(q_hit, q_post, half_swing_steps, watch_collision=True)

    # 5. 观察后续飞行
        outcome, landing_pos = self._observe_post_hit()

        return self._finalize(outcome, hit_point, swing_velocity, landing_pos)

    def _observe_post_hit(self):
        if not self._hit_happened:
            return "missed", None

        outcome = "hit_but_no_land"
        landing_pos = None
        for _ in range(self.POST_HIT_MAX_STEPS):
            p.stepSimulation(physicsClientId=self.physics_client_id)
            self.server.update_aerodynamics()
            # ← 只加这一段
            if getattr(self, '_on_step_cb', None) is not None:
                self._on_step_cb(self)
            try:
                ball_pos, _ = p.getBasePositionAndOrientation(self.ball_id, self.physics_client_id)
            except p.error:
                break

            event = self.server.check_and_record_collision(self.ball_id, self.scene_object_map)
            if event:
                if event['collided_with'] == 'table':
                    lp = np.array(event['position'])
                    outcome = "hit_and_land_opponent" if lp[1] > 0 else "hit_but_land_self"
                    landing_pos = lp
                    break
                elif 'net_link' in event['link_name']:
                    outcome = "hit_but_net"
                    break
                elif event['collided_with'] == 'ground':
                    outcome = "hit_but_out"
                    landing_pos = np.array(event['position'])
                    break

            if ball_pos[2] < -0.1:
                outcome = "hit_but_out"
                break

            if self.render_mode == 'human':
                time.sleep(self.SIM_TIME_STEP)

        return outcome, landing_pos

    def _finalize(self, outcome, hit_point, swing_velocity, landing_pos):
        # 仅 GUI 模式：episode 结束前再空转一段时间，让球飞/滚一会儿，便于观察
        # 训练时 render_mode != 'human'，不会触发，不影响训练速度
        if self.render_mode == 'human':
            for _ in range(self.POST_EPISODE_DWELL_STEPS):
                p.stepSimulation(physicsClientId=self.physics_client_id)
                self.server.update_aerodynamics()
                time.sleep(self.SIM_TIME_STEP)

        reward, info = self._calculate_reward(outcome, hit_point, swing_velocity, landing_pos)
        next_obs = np.zeros(self.observation_space.shape, dtype=np.float32)
        return next_obs, reward, True, False, info

    def _calculate_reward(self, outcome, hit_point, swing_velocity, landing_pos):
        info = {'outcome': outcome}
        reward = 0.0

        # 1. Terminal
        if outcome == "hit_and_land_opponent" and landing_pos is not None:
            dist = float(np.linalg.norm(landing_pos[:2] - self.current_target_2d))
            precision = self.R_LANDING_PRECISION_SCALE * np.exp(-self.R_LANDING_PRECISION_DECAY * dist)
            reward += self.R_HIT_AND_LAND_OPPONENT + precision
            info['landing_pos'] = landing_pos.tolist()
            info['landing_dist_to_target'] = dist
        elif outcome == "hit_but_land_self":
            reward += self.R_HIT_BUT_LAND_SELF
        elif outcome == "hit_but_net":
            reward += self.R_HIT_BUT_NET
        elif outcome == "hit_but_out":
            reward += self.R_HIT_BUT_OUT
        elif outcome == "hit_but_no_land":
            reward += 0.0
        else:  # missed / missed_far_from_traj / missed_insufficient_time / ik_error
            reward += self.R_MISSED

        # 2. Proximity 塑形
        if self.predicted_trajectory:
            d = self.trajectory_calculator.calculate_distance_to_trajectory(
                point=hit_point, trajectory=self.predicted_trajectory
            )
            proximity = self.R_PROXIMITY_SCALE * np.exp(-self.R_PROXIMITY_DECAY * d)
            reward += proximity
            info['proximity_reward'] = float(proximity)
            info['distance_to_path'] = float(d)

        # 3. Speed bonus (仅当击中)
        if outcome.startswith("hit_") and self._ball_vel_after_hit is not None:
            speed = float(np.linalg.norm(self._ball_vel_after_hit))
            speed_bonus = min(self.R_SPEED_BONUS_CAP, self.R_SPEED_BONUS_SCALE * speed)
            reward += speed_bonus
            info['ball_speed_after_hit'] = speed
            info['speed_bonus'] = float(speed_bonus)

        info['total_reward'] = float(reward)
        return float(reward), info

    def close(self):
        p.disconnect(self.physics_client_id)
