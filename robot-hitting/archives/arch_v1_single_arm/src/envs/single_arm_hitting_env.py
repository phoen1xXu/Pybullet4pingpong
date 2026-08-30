# src/envs/single_arm_hitting_env.py
"""单臂单拍击球环境(原 HittingEnvV3)。

只覆写 HittingEnvBase 的差异钩子: 单机器人场景、物理空转裁决、单拍奖励、
固定回球目标; 其余(挥拍执行/观测/镜像/碰撞)全部继承基类。
"""
import numpy as np
import pybullet as p

from src.scene_setup import TableLoader, PingPongServer, RobotLoader
from src.robot_controller import RobotController
from src.envs.hitting_env_base import HittingEnvBase


class SingleArmHittingEnv(HittingEnvBase):
    """
    单臂(南侧, Y=-2.5)单拍环境: 一来球一动作即 done。

    动作/观测空间与 v4 一致(9D action, 10D obs)。
    """
    POST_EPISODE_DWELL_STEPS = 200     # GUI 模式结束空转 ~0.83s @240Hz
    POST_HIT_MAX_STEPS = 360           # 击球后最多观察 1.5s
    CONTACT_MAX_DIST = 0.20            # 计划接触点离预测轨迹容差(v4 为 0.12)

    # 奖励系数(单拍)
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

    def __init__(self, render_mode=None, verbose=False, launch_config=None):
        self.return_target_2d = np.array([0.0, 1.0], dtype=np.float32)
        super().__init__(render_mode=render_mode, verbose=verbose,
                         launch_config=launch_config)

    def _create_servers(self):
        self.table_loader = TableLoader(self.physics_client_id)
        self.server = PingPongServer(self.physics_client_id)
        self.robot_loader = RobotLoader(self.physics_client_id)

    def _apply_launch_config(self, cfg):
        if cfg.r_landing_precision_decay is not None:
            self.R_LANDING_PRECISION_DECAY = cfg.r_landing_precision_decay
        if cfg.r_landing_precision_scale is not None:
            self.R_LANDING_PRECISION_SCALE = cfg.r_landing_precision_scale

    def _build_scene(self):
        self.table_id = self.table_loader.load()
        self.robot_id, _, _ = self.robot_loader.load_robot(position=[0, -2.5, 0])
        self.robot_controller = RobotController(self.robot_id, self.physics_client_id,
                                                sim_time_step=self.SIM_TIME_STEP)
        self.scene_object_map = {self.table_id: 'table', self.robot_id: 'robot',
                                 0: 'ground'}
        self.server.setup_ball_shapes()

    def _get_controller(self, agent):
        return self.robot_controller

    def _hold_ready(self, agent):
        """单臂无第二台机器人: 基类回位逻辑(PATCH 2, 双臂专用)跳过。

        基类 _execute_joint_interp 每步以 idle='B' 调 _hold_ready, 而单臂的
        _get_controller('B') 返回同一台本体 → 挥拍目标每步被 READY_POSE 覆盖,
        挥拍期间手臂完全不动(env 基类抽取 commit 2330522 引入, 见
        docs/abb_controller_fidelity.md 附录A)。回位由 reset(_reset_robot_pose)负责。
        """

    def _get_robot_id(self, agent):
        return self.robot_id

    def _reset_rally_robots(self):
        self._reset_robot_pose(self.robot_controller, self.robot_id)

    def _apply_reset_options(self, options):
        super()._apply_reset_options(options)
        if options is not None and 'return_target_2d' in options:
            self.return_target_2d = np.array([options['return_target_2d'][0],
                                              options['return_target_2d'][1]],
                                             dtype=np.float32)
        else:
            self.return_target_2d = np.array([0.0, 1.0], dtype=np.float32)

    def _launch_serve(self, options):
        serve_landing_point = None
        if options is not None and 'serve_landing_point_2d' in options:
            serve_landing_point = np.asarray(options['serve_landing_point_2d'],
                                             dtype=np.float32)
        return self.launcher.launch_ball(
            serve_landing_point_2d=serve_landing_point)

    # ==================================================================
    # 裁决: 物理空转观察(等真实碰撞事件/落低判定)
    # ==================================================================
    def _adjudicate_hit(self, agent):
        own = self._own_side_sign(agent)
        if not self._hit_happened:
            return "missed", None

        outcome = "hit_but_no_land"
        landing_pos = None
        for _ in range(self.POST_HIT_MAX_STEPS):
            self._sim_step()
            try:
                ball_pos, _ = p.getBasePositionAndOrientation(
                    self.ball_id, self.physics_client_id)
            except p.error:
                break

            res = self._classify_flight_event(
                self.server.check_and_record_collision(
                    self.ball_id, self.scene_object_map), own)
            if res is not None:
                outcome, landing_pos = res
                break

            if ball_pos[2] < -0.1:
                outcome = "hit_but_out"
                break
        return outcome, landing_pos

    # ==================================================================
    # 收尾与奖励
    # ==================================================================
    def _finalize_step(self, outcome, hit_point, swing_velocity, landing_pos):
        # 仅 GUI 模式: episode 结束前再空转一段时间, 让球飞/滚一会儿
        if self.render_mode == 'human':
            for _ in range(self.POST_EPISODE_DWELL_STEPS):
                self._sim_step()

        reward, info = self._calculate_reward(outcome, hit_point, swing_velocity,
                                              landing_pos)
        next_obs = np.zeros(self.observation_space.shape, dtype=np.float32)
        return next_obs, reward, True, False, info

    def _calculate_reward(self, outcome, hit_point, swing_velocity, landing_pos):
        info = {'outcome': outcome}
        reward = 0.0

        # 1. Terminal
        if outcome == "hit_and_land_opponent" and landing_pos is not None:
            dist = float(np.linalg.norm(landing_pos[:2] - self.return_target_2d))
            precision = self.R_LANDING_PRECISION_SCALE * np.exp(
                -self.R_LANDING_PRECISION_DECAY * dist)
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
            speed_bonus = min(self.R_SPEED_BONUS_CAP,
                              self.R_SPEED_BONUS_SCALE * speed)
            reward += speed_bonus
            info['ball_speed_after_hit'] = speed
            info['speed_bonus'] = float(speed_bonus)

        info['total_reward'] = float(reward)
        return float(reward), info