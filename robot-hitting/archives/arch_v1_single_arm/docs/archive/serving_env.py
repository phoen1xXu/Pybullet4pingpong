# serving_env.py 【已归档 / ARCHIVED】
# =====================================================================
# 废弃原因: ServingEnv 全仓库零引用,是早期"独立发球"环境的残留。
# 替代者:   击球/对打训练统一使用 src/hitting_env_v3.py / src/hitting_env_v4_selfplay.py,
#           发球逻辑由 src.scene_setup.RandomBallLauncher 承担。
# 保留原因: 其中的桌台/发球常量曾在历史 run 中使用,留档备查。
# =====================================================================
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pybullet as p
import time
import pybullet_data
import os

# 导入我们自己的模块
from src.scene_setup import TableLoader, PingPongServer
from src.config import PhysicsConstants


class ServingEnv(gym.Env):
    metadata = {'render_modes': ['human'], 'render_fps': 120}

    def __init__(self, render_mode=None):
        super().__init__()

        # 1. 初始化PyBullet物理引擎
        self.render_mode = render_mode
        self.physics_client_id = p.connect(p.GUI if self.render_mode == 'human' else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())

        # 2. 创建可复用的加载器和服务器实例
        self.table_loader = TableLoader(self.physics_client_id)
        self.server = PingPongServer(self.physics_client_id)

        # 3. 定义环境常量 (逻辑不变)
        TABLE_WIDTH = 1.525
        TABLE_LENGTH = 2.74
        TABLE_HEIGHT = 0.76
        NET_HEIGHT = 0.1525
        self.NET_TOP_Z = TABLE_HEIGHT + NET_HEIGHT
        self.SERVING_AREA = {
            'x': [-1.0, 1.0],
            'y': [1.0, 1.5],
            'z': [0.8, 1.2]
        }
        self.MAX_SIMULATION_STEPS = 240

        self.POSSIBLE_TARGETS = [
            #np.array([6 / 12 * TABLE_WIDTH, -4 / 12 * TABLE_LENGTH], dtype=np.float32),
            np.array([5 / 12 * TABLE_WIDTH, -4 / 12 * TABLE_LENGTH], dtype=np.float32),
            #np.array([4 / 12 * TABLE_WIDTH, -4 / 12 * TABLE_LENGTH], dtype=np.float32),
            #np.array([3 / 12 * TABLE_WIDTH, -4 / 12 * TABLE_LENGTH], dtype=np.float32),
            #np.array([2 / 12 * TABLE_WIDTH, -4 / 12 * TABLE_LENGTH], dtype=np.float32),
            #np.array([1 / 12 * TABLE_WIDTH, -4 / 12 * TABLE_LENGTH], dtype=np.float32),
            #np.array([0 / 12 * TABLE_WIDTH, -4 / 12 * TABLE_LENGTH], dtype=np.float32),
            #np.array([-1 / 12 * TABLE_WIDTH, -4 / 12 * TABLE_LENGTH], dtype=np.float32),
            #np.array([-2 / 12 * TABLE_WIDTH, -4 / 12 * TABLE_LENGTH], dtype=np.float32),
            #np.array([-3 / 12 * TABLE_WIDTH, -4 / 12 * TABLE_LENGTH], dtype=np.float32),
            #np.array([-4 / 12 * TABLE_WIDTH, -4 / 12 * TABLE_LENGTH], dtype=np.float32),
            #np.array([-5 / 12 * TABLE_WIDTH, -4 / 12 * TABLE_LENGTH], dtype=np.float32),
            #np.array([-6 / 12 * TABLE_WIDTH, -4 / 12 * TABLE_LENGTH], dtype=np.float32)
        ]
        print(f"ServingEnv initialized with {len(self.POSSIBLE_TARGETS)} possible targets.")

        # 4. 定义动作空间和观察空间 (逻辑不变)
        action_low = np.array([-3.0, -8.0, 0.5], dtype=np.float32)
        action_high = np.array([3.0, -1.0, 5.5], dtype=np.float32)
        self.action_space = spaces.Box(low=action_low, high=action_high, dtype=np.float32)

        obs_low = np.array([
            self.SERVING_AREA['x'][0], self.SERVING_AREA['y'][0], self.SERVING_AREA['z'][0],
            -TABLE_WIDTH / 2.0, -TABLE_LENGTH / 2.0
        ], dtype=np.float32)
        obs_high = np.array([
            self.SERVING_AREA['x'][1], self.SERVING_AREA['y'][1], self.SERVING_AREA['z'][1],
            TABLE_WIDTH / 2.0, 0
        ], dtype=np.float32)
        self.observation_space = spaces.Box(low=obs_low, high=obs_high, dtype=np.float32)

        # ==================================================================
        # 【优化】将一次性设置和加载操作从 reset() 移动到 __init__()
        # ==================================================================
        print("Performing one-time scene setup...")
        # a. 设置物理参数
        p.setGravity(0, 0, -9.8, physicsClientId=self.physics_client_id)
        p.setTimeStep(1. / 120., physicsClientId=self.physics_client_id)

        # b. 加载静态模型 (地面和桌子)
        p.loadURDF("plane.urdf", physicsClientId=self.physics_client_id)
        self.table_id = self.table_loader.load()

        # c. 准备球的形状 (必须在 resetSimulation 后，所以移到这里是安全的)
        self.server.setup_ball_shapes()

        # d. 初始化静态的场景对象映射
        self.scene_object_map = {self.table_id: 'table', 0: 'ground'}
        print("One-time setup complete.")
        # ==================================================================

        # 6. 初始化将在 reset() 中被赋值的变量
        self.ball_id = None
        self.start_pos = None
        self.target_point = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # ==================================================================
        # 【优化】不再硬重置仿真，而是只清理动态物体（乒乓球）
        # ==================================================================
        # 1. 如果上一轮的球还存在，则将其从仿真和跟踪中移除
        if self.ball_id is not None:
            self.server.remove_ball(self.ball_id)
            self.ball_id = None
        # ==================================================================

        # 2. 设置本次episode的目标点 (逻辑不变)
        if options and 'target_point' in options:
            self.target_point = np.array(options['target_point'], dtype=np.float32)
        else:
            selected_index = self.np_random.integers(0, len(self.POSSIBLE_TARGETS))
            self.target_point = self.POSSIBLE_TARGETS[selected_index]

        # 3. 随机化发球点 (逻辑不变)
        self.start_pos = [self.np_random.uniform(*self.SERVING_AREA[k]) for k in 'xyz']

        # 4. 返回初始观察和信息 (逻辑不变)
        observation = np.concatenate([self.start_pos, self.target_point]).astype(np.float32)
        info = {
            'start_pos': self.start_pos,
            'target_point': self.target_point.tolist()
        }
        return observation, info

    # step 和 _calculate_reward_and_done 方法保持完全不变
    def step(self, action):
        # 发球
        self.ball_id = self.server.serve(self.start_pos, linear_velocity=action.tolist())

        landing_info = None
        net_cleared = False
        prev_y = self.start_pos[1]

        for i in range(self.MAX_SIMULATION_STEPS):
            p.stepSimulation(physicsClientId=self.physics_client_id)

            # [修改] 保持空气动力学开启，物理一致性 > FPS
            self.server.update_aerodynamics()

            try:
                pos, _ = p.getBasePositionAndOrientation(self.ball_id, physicsClientId=self.physics_client_id)
            except p.error:
                break

            if not net_cleared and prev_y > 0 and pos[1] <= 0:
                if pos[2] > self.NET_TOP_Z:
                    net_cleared = True
            prev_y = pos[1]

            collision_event = self.server.check_and_record_collision(self.ball_id, self.scene_object_map)
            if collision_event:
                landing_info = collision_event
                break

            if pos[2] < -0.1:
                break

            if self.render_mode == 'human':
                time.sleep(1. / self.metadata['render_fps'])

        reward, terminated, info = self._calculate_reward_and_done(landing_info, net_cleared)
        truncated = False
        observation = np.zeros(self.observation_space.shape, dtype=np.float32)

        return observation, reward, terminated, truncated, info

    def _calculate_reward_and_done(self, landing_info, net_cleared):
        REWARD_SUCCESS_BASE = 25.0
        REWARD_NET_CLEAR = 2.0
        PRECISION_REWARD_SCALE = 15  # 原5-15
        PRECISION_DECAY_RATE = 5  # 原2-5
        PENALTY_HIT_NET = -0.3
        PENALTY_WORST = -0.5
        REWARD_REACH_OPPONENT_SIDE = 5.0
        PENALTY_OUT_OF_BOUNDS_MILD = -0.1

        shaping_reward = 0.0
        terminal_reward = 0.0
        info = {'reason': '未知', 'landing_pos': None, 'collided_link': None, 'net_cleared': net_cleared}

        if net_cleared:
            shaping_reward += REWARD_NET_CLEAR

        if landing_info is None:
            info['reason'] = '超时或未击中任何物体'
            terminal_reward = PENALTY_OUT_OF_BOUNDS_MILD if net_cleared else PENALTY_WORST
            total_reward = terminal_reward + shaping_reward
            return total_reward, True, info

        landing_pos = np.array([float(p) for p in landing_info['position']])
        link_name = landing_info['link_name']
        info.update({'landing_pos': landing_pos.tolist(), 'collided_link': link_name})

        if "table_link" in link_name:
            if landing_pos[1] > 0:
                info['reason'] = '落在己方半台'
                terminal_reward = PENALTY_WORST
            else:
                info['reason'] = '成功发球'
                terminal_reward = REWARD_SUCCESS_BASE
                landing_pos_2d = landing_pos[:2]
                distance_to_target = np.linalg.norm(landing_pos_2d - self.target_point)
                precision_reward = PRECISION_REWARD_SCALE * np.exp(-PRECISION_DECAY_RATE * distance_to_target)
                shaping_reward += precision_reward
        elif link_name == 'net_link':
            info['reason'] = '撞网'
            terminal_reward = PENALTY_HIT_NET
        elif link_name == 'ground':
            info['reason'] = '出界落地'
            if landing_pos[1] < 0:
                TABLE_HALF_WIDTH = 1.525 / 2.0
                TABLE_HALF_LENGTH = 2.74 / 2.0
                x_out_dist = max(0, abs(landing_pos[0]) - TABLE_HALF_WIDTH)
                y_out_dist = max(0, abs(landing_pos[1]) - TABLE_HALF_LENGTH)
                total_out_distance = x_out_dist + y_out_dist
                OUT_OF_BOUNDS_PENALTY_SCALE = 2.5
                distance_penalty = -OUT_OF_BOUNDS_PENALTY_SCALE * total_out_distance
                distance_penalty = max(distance_penalty, -5.0)
                terminal_reward = REWARD_REACH_OPPONENT_SIDE + distance_penalty
            else:
                terminal_reward = PENALTY_OUT_OF_BOUNDS_MILD
        else:
            info['reason'] = f'与{link_name}发生无效碰撞'
            terminal_reward = PENALTY_WORST

        total_reward = terminal_reward + shaping_reward
        return total_reward, True, info

    def close(self):
        p.disconnect(self.physics_client_id)
