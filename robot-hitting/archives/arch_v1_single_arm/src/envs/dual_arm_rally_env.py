# src/envs/dual_arm_rally_env.py
"""双臂自对弈环境(原 HittingEnvV4SelfPlay, Stage 4A/4B)。

单智能体视角的协作保球回合: 每次 step 是"当前该击球方"的一次挥拍;
脱拍后预测裁决(Phase A 分离等待 + Phase B RK4 预测), 立即交接。
只覆写 HittingEnvBase 差异钩子; 挥拍/观测/镜像等共享实现继承基类。
"""
import numpy as np
import pybullet as p

from src.config import TABLE_GEOMETRY
from src.scene_setup import TableLoader, PingPongServer, RobotLoader
from src.robot_controller import RobotController
from src.envs.hitting_env_base import HittingEnvBase


class DualArmRallyEnv(HittingEnvBase):
    """
    双机械臂对打环境。

    Agent A(robot_a)在 Y=-2.5, 打向 Y>0 半台; Agent B(robot_b)在 Y=+2.5。
    对 Agent B 内部自动做坐标镜像, 策略看到的永远是"自己在南侧"的视角。
    """
    CONTACT_MAX_DIST = 0.12
    CLIP_OBS = True
    RANDOMIZE_TARGET = True

    # === [PATCH 1] 脱拍等待 ===
    SEPARATION_MIN_STEPS = 3      # 至少空转这么多步
    SEPARATION_MAX_STEPS = 8      # 最多等 0.1s
    MISS_DWELL_STEPS = 60

    # === [PATCH 4] 对打奖励 ===
    R_SUCCESSFUL_HIT = 7.0
    R_RALLY_BONUS_SCALE = 4.0
    R_LANDING_ON_OPPONENT = 14.0
    R_RALLY_BONUS_CAP = 20.0
    R_MISS = -18.0
    R_HIT_BUT_FAIL = -7.0
    R_PROXIMITY_SCALE = 10.0
    R_PROXIMITY_DECAY = 12.0
    R_LANDING_PRECISION_DECAY = 5.0
    R_LANDING_PRECISION_SCALE = 16.0

    MAX_RALLY_STEPS = 20  # 一个 episode 最多 20 次挥拍(防止无限对打)

    def __init__(self, render_mode=None, verbose=False, launch_config=None):
        super().__init__(render_mode=render_mode, verbose=verbose,
                         launch_config=launch_config)

    def _create_servers(self):
        self.table_loader = TableLoader(self.physics_client_id,
                                        urdf_path="urdf/table/pingpong_table5.urdf")
        self.server = PingPongServer(self.physics_client_id)
        self.robot_loader_a = RobotLoader(self.physics_client_id)
        self.robot_loader_b = RobotLoader(self.physics_client_id)

    def _apply_launch_config(self, cfg):
        if cfg.return_target_x_range is not None:
            self.TARGET_X_RANGE = cfg.return_target_x_range
        if cfg.return_target_y_range is not None:
            self.TARGET_Y_RANGE = cfg.return_target_y_range
        if cfg.r_landing_precision_decay is not None:
            self.R_LANDING_PRECISION_DECAY = cfg.r_landing_precision_decay
        if cfg.r_landing_precision_scale is not None:
            self.R_LANDING_PRECISION_SCALE = cfg.r_landing_precision_scale

    def _build_scene(self):
        self.table_id = self.table_loader.load()
        # Agent A: 南侧 (Y=-2.5), 朝向 +Y; Agent B: 北侧, 绕 Z 轴转 180°
        self.robot_a_id, _, _ = self.robot_loader_a.load_robot(
            position=[0, -2.5, 0], rotation=[0, 0, 0]
        )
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
        # [PATCH 7] 自动测量网顶高度
        self.net_top_z = self._measure_net_top_z()

    # === [PATCH 7] 网高测量 ===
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
            print(f"[env] 网高测量失败({e}), 使用兜底值")
        return self.TABLE_HEIGHT + self.NET_HEIGHT_FALLBACK

    def _active_agent(self):
        return self.current_agent

    def _get_controller(self, agent):
        return self.controller_a if agent == 'A' else self.controller_b

    def _get_robot_id(self, agent):
        return self.robot_a_id if agent == 'A' else self.robot_b_id

    # ==================================================================
    # reset 钩子
    # ==================================================================
    def _reset_rally_robots(self):
        self._reset_robot_pose(self.controller_a, self.robot_a_id)
        self._reset_robot_pose(self.controller_b, self.robot_b_id)

    def _reset_rally_state(self):
        super()._reset_rally_state()
        self.current_agent = 'A'
        self.rally_count = 0
        self.step_count = 0
        self._net_cross_vel = None
        self._net_cross_z = None
        self._handover_analysis = None
        self.predicted_trajectory = None

    def _apply_reset_options(self, options):
        # [P1.2] 补读 options['return_target_2d']: 提供时本回合目标固定
        super()._apply_reset_options(options)
        if options is not None and 'return_target_2d' in options:
            self._fixed_target_2d = np.array(
                [options['return_target_2d'][0], options['return_target_2d'][1]],
                dtype=np.float32)

    def _reset_info(self):
        return {'agent': 'A', 'rally': 0}

    # ==================================================================
    # [PATCH 1] 击球后裁决: 脱拍即交接
    # ==================================================================
    def _adjudicate_hit(self, agent):
        """
        流程: A) 空转让球脱离球拍(两臂回位); B) RK4 预测: 过网/首落点界内。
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
            net_ok = True   # 期间没有 net_link 事件则说明确实飞过去了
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
    # 收尾与奖励
    # ==================================================================
    def _finalize_step(self, outcome, hit_point_local, swing_velocity_local,
                       landing_pos):
        reward, info = self._calculate_reward(outcome, hit_point_local,
                                              swing_velocity_local, landing_pos)
        info['agent'] = self.current_agent
        info['rally'] = self.rally_count
        info['outcome'] = outcome
        info['return_target_2d'] = np.asarray(self.return_target_2d,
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
            # 即使 truncated 也生成真实 next_obs, 便于 SB3 正确 bootstrap
            self.rally_count += 1
            self.current_agent = self._other(self.current_agent)
            next_obs = self._generate_observation(self.current_agent,
                                                  warmup_steps=0)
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
                dist = float(np.linalg.norm(lp_local[:2] - self.return_target_2d))
                reward += self.R_LANDING_PRECISION_SCALE * np.exp(
                    -self.R_LANDING_PRECISION_DECAY * dist)
                info['landing_dist_to_target'] = dist

        elif outcome in ("hit_but_land_self", "hit_but_net", "hit_but_out"):
            reward += self.R_HIT_BUT_FAIL
        elif outcome == "hit_but_no_land":
            reward += self.R_HIT_BUT_FAIL
        else:  # missed / missed_far_from_traj / missed_insufficient_time / ik_error
            reward += self.R_MISS

        # [PATCH 4+] Proximity shaping: 只在【没碰到球】时给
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