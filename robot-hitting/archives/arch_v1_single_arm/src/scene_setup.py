# src/scene_setup.py
import pybullet as p
import numpy as np
import time
import pybullet_data
import math
import os
from src.config import PhysicsConstants, TABLE_GEOMETRY
from collections import deque

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class PingPongServer:
    def __init__(self, physics_client_id, max_history_length=10):
        self.physics_client_id = physics_client_id
        self.max_history_length = max_history_length  # 存储上限
        self.active_balls = []
        # 【新增】用于存储每个球的碰撞历史和当前接触状态
        # 键是 ball_id，值是对应的 deque 或布尔值
        self.collision_histories = {}
        self.ball_contact_state = {}
        self.constants = PhysicsConstants()
        self.BALL_COLOR = [1.0, 0.55, 0.0, 1.0]
        self.collision_shape_id = -1
        self.visual_shape_id = -1

    def setup_ball_shapes(self):
        """
        创建并注册球的碰撞和视觉形状。
        此方法必须在每次 p.resetSimulation() 之后调用。
        """
        self.collision_shape_id = p.createCollisionShape(
            shapeType=p.GEOM_SPHERE,
            radius=self.constants.BALL_RADIUS,
            physicsClientId=self.physics_client_id
        )
        self.visual_shape_id = p.createVisualShape(
            shapeType=p.GEOM_SPHERE,
            radius=self.constants.BALL_RADIUS,
            rgbaColor=self.BALL_COLOR,
            physicsClientId=self.physics_client_id
        )

    def serve(self, start_position, linear_velocity, angular_velocity=None):
        if angular_velocity is None:
            angular_velocity = [0, 0, 0]
        ball_id = p.createMultiBody(
            baseMass=self.constants.BALL_MASS,
            baseCollisionShapeIndex=self.collision_shape_id,
            baseVisualShapeIndex=self.visual_shape_id,
            basePosition=start_position,
            physicsClientId=self.physics_client_id
        )
        p.changeDynamics(
            bodyUniqueId=ball_id,
            linkIndex=-1,
            restitution=self.constants.BALL_RESTITUTION,
            lateralFriction=self.constants.BALL_LATERAL_FRICTION,
            spinningFriction=self.constants.BALL_SPINNING_FRICTION,
            physicsClientId=self.physics_client_id,
            linearDamping = 0.0,
            angularDamping = 0.0

        )
        # [改] 直接设置速度，不需要先 step
        p.resetBaseVelocity(
            objectUniqueId=ball_id,
            linearVelocity=linear_velocity,
            angularVelocity=angular_velocity,
            physicsClientId=self.physics_client_id
        )
        self.active_balls.append(ball_id)
        self.collision_histories[ball_id] = deque(maxlen=self.max_history_length)
        self.ball_contact_state[ball_id] = False
        return ball_id

    def update_aerodynamics(self):
        balls_to_remove = []
        for ball_id in self.active_balls:
            try:
                pos, _ = p.getBasePositionAndOrientation(ball_id, physicsClientId=self.physics_client_id)

                if pos[2] < -1:
                    balls_to_remove.append(ball_id)
                    continue

                contact_points = p.getContactPoints(bodyA=ball_id, physicsClientId=self.physics_client_id)
                if len(contact_points) == 0:
                    linear_vel, angular_vel = p.getBaseVelocity(ball_id, physicsClientId=self.physics_client_id)
                    linear_vel = np.array(linear_vel)
                    angular_vel = np.array(angular_vel)

                    speed = np.linalg.norm(linear_vel)

                    if speed > 0.1:
                        cross_section_area = np.pi * self.constants.BALL_RADIUS ** 2
                        drag_magnitude = (0.5 * self.constants.AIR_DENSITY *
                                          cross_section_area *
                                          self.constants.DRAG_COEFFICIENT *
                                          speed ** 2)
                        drag_force = -drag_magnitude * (linear_vel / speed)

                        # 计算马格努斯力
                        magnus_force = self.constants.MAGNUS_COEFFICIENT * np.cross(angular_vel, linear_vel)

                        # 合并两种力
                        total_aero_force = drag_force + magnus_force

                        # 将合并后的总力施加到球上
                        p.applyExternalForce(
                            objectUniqueId=ball_id,
                            linkIndex=-1,
                            forceObj=total_aero_force.tolist(),
                            posObj=pos,
                            flags=p.WORLD_FRAME,
                            physicsClientId=self.physics_client_id
                        )

            except p.error:
                balls_to_remove.append(ball_id)

        # 清理失效的球
        for ball_id in balls_to_remove:
            if ball_id in self.active_balls:
                self.active_balls.remove(ball_id)
                # 【新增】清理该球相关的历史和状态数据
                if ball_id in self.collision_histories:
                    del self.collision_histories[ball_id]
                if ball_id in self.ball_contact_state:
                    del self.ball_contact_state[ball_id]
                try:
                    p.removeBody(ball_id, physicsClientId=self.physics_client_id)
                except p.error:
                    pass

    def check_and_record_collision(self, ball_id, scene_object_map):
        """
        检测球的碰撞，仅在碰撞发生的第一帧记录事件，并存储历史。

        Args:
            ball_id (int): 要检测的乒乓球的ID。
            scene_object_map (dict): 一个从 body ID 到其顶层名称的映射。
                                     例如: {0: 'ground', 1: 'robot', 2: 'table'}
        Returns:
            dict: 如果检测到一个【新】的碰撞事件，则返回该事件的详细信息。
            None: 如果没有发生新的碰撞。
        """
        contact_points = p.getContactPoints(bodyA=ball_id, physicsClientId=self.physics_client_id)

        is_currently_in_contact = len(contact_points) > 0
        was_previously_in_contact = self.ball_contact_state.get(ball_id, False)

        # --- 核心逻辑：仅当状态从未接触 -> 接触时，才记录事件 ---
        if is_currently_in_contact and not was_previously_in_contact:
            self.ball_contact_state[ball_id] = True

            first_contact = contact_points[0]
            collided_body_id = first_contact[2]
            collided_link_index = first_contact[4]

            ball_pos, _ = p.getBasePositionAndOrientation(ball_id, physicsClientId=self.physics_client_id)
            ball_vel, _ = p.getBaseVelocity(ball_id, physicsClientId=self.physics_client_id)

            # --- 全新的、通用的名称解析逻辑 ---
            body_name = scene_object_map.get(collided_body_id, 'unknown_body')
            link_name = 'N/A'  # 默认值

            # 如果碰撞对象是已知的复合体（机器人或桌子）
            if body_name in ['robot', 'table']:
                if collided_link_index == -1:
                    # -1 表示撞到了物体的基座
                    link_name = f"{body_name}_base_link"
                else:
                    # 实时查询被撞连杆的真实名称
                    joint_info = p.getJointInfo(collided_body_id, collided_link_index,
                                                physicsClientId=self.physics_client_id)
                    link_name = joint_info[12].decode('utf-8')
            else:
                # 对于地面等简单物体，其本身就是连杆名
                link_name = body_name

            collision_event = {
                'position': tuple(ball_pos),  # <--- 修正：存储原始浮点数元组
                'velocity': tuple(ball_vel),  # <--- 修正：存储原始浮点数元组
                'collided_with': body_name,  # 顶层名称: 'robot', 'table', 'ground'
                'link_name': link_name, # 具体连杆: 'arm_link_1', 'net_link', 'ground'
                'body_id': collided_body_id,
                'link_index': collided_link_index,
            }

            self.collision_histories[ball_id].append(collision_event)
            return collision_event

        # 如果不再接触，则重置状态标志，为下一次碰撞做准备
        elif not is_currently_in_contact and was_previously_in_contact:
            self.ball_contact_state[ball_id] = False

        return None

    def remove_ball(self, ball_id):
        """
        从仿真和内部跟踪中彻底移除一个乒乓球。

        Args:
            ball_id (int): 要移除的球的 bodyUniqueId。
        """
        if ball_id in self.active_balls:
            self.active_balls.remove(ball_id)

        if ball_id in self.collision_histories:
            del self.collision_histories[ball_id]

        if ball_id in self.ball_contact_state:
            del self.ball_contact_state[ball_id]

        try:
            # 从PyBullet世界中移除物体
            p.removeBody(ball_id, physicsClientId=self.physics_client_id)
        except p.error:
            # 如果球已经被移除或ID无效，静默处理
            pass


class TableLoader:
    def __init__(self, physics_client_id, urdf_path="urdf/table/pingpong_table5.urdf"):
        self.client_id = physics_client_id
        self.urdf_path = os.path.join(PROJECT_ROOT, urdf_path)
        self.table_id = None
        self.constants = PhysicsConstants()

    def load(self, position=[0, 0, 0], rotation_deg=[0, 0, 0]):
        """
        加载桌子模型并返回其唯一的 Body ID。

        Returns:
            int: 桌子物体的 bodyUniqueId，如果加载失败则返回 None。
        """
        try:
            rotation_rad = [np.radians(angle) for angle in rotation_deg]
            orientation = p.getQuaternionFromEuler(rotation_rad)

            self.table_id = p.loadURDF(
                fileName=self.urdf_path,
                basePosition=position,
                baseOrientation=orientation,
                useFixedBase=True,
                physicsClientId=self.client_id
            )
            self._setup_physics()
            return self.table_id
        except p.error as e:
            print(f"加载桌子失败: {e}")
            return None

    def _setup_physics(self):
        if self.table_id is None: return

        num_joints = p.getNumJoints(self.table_id, physicsClientId=self.client_id)

        # 遍历桌子的所有部分（-1代表基座base, 0及以上代表其他连杆）
        for i in range(-1, num_joints):
            link_name = ""
            if i == -1:
                # 对于基座，我们没有直接的名称，但可以假定它不是球网
                pass
            else:
                # 获取连杆的名称
                joint_info = p.getJointInfo(self.table_id, i, physicsClientId=self.client_id)
                link_name = joint_info[12].decode('utf-8')

            # 根据连杆名称选择不同的物理系数
            if link_name == 'net_link':
                # 如果是球网，应用球网的系数
                restitution = self.constants.NET_RESTITUTION
                lateral_friction = self.constants.NET_LATERAL_FRICTION
                spinning_friction = self.constants.NET_SPINNING_FRICTION
            else:
                # 否则，应用默认的桌面系数
                restitution = self.constants.TABLE_RESTITUTION
                lateral_friction = self.constants.TABLE_LATERAL_FRICTION
                spinning_friction = self.constants.TABLE_SPINNING_FRICTION

            # 应用选定的物理系数
            p.changeDynamics(
                bodyUniqueId=self.table_id,
                linkIndex=i,
                restitution=restitution,
                lateralFriction=lateral_friction,
                spinningFriction=spinning_friction,
                physicsClientId=self.client_id,
                linearDamping = 0.0,  # ← 新增：关掉默认线性阻尼
                angularDamping = 0.0,  # ← 新增：关掉默认角阻尼
            )


class RobotLoader:
    def __init__(self, physics_client_id, urdf_path="urdf/combined_robot_paddle/urdf/combined_robot_paddle.urdf"):
        self.client_id = physics_client_id
        self.urdf_path = os.path.join(PROJECT_ROOT, urdf_path)
        self.robot_id = None
        self.joint_indices = {}
        self.joint_names = []
        self.link_name_to_index = {}  # 新增: 用于存储 link 名字到索引的映射
        self.constants = PhysicsConstants()

    def load_robot_degrees(self, position=[0, -2.5, 0], rotation_deg=[0, 0, 0]):
        rotation_rad = [np.radians(angle) for angle in rotation_deg]
        return self.load_robot(position, rotation_rad)

    def load_robot(self, position=[0, 0, 0], rotation=[0, 0, 0]):
        try:
            orientation = p.getQuaternionFromEuler(rotation)
            self.robot_id = p.loadURDF(
                fileName=self.urdf_path,
                basePosition=position,
                baseOrientation=orientation,
                useFixedBase=True,
                physicsClientId=self.client_id
            )
            self._initialize_joint_info()
            self._setup_physics()
            # --- [FIX] 核心修正：返回ID、位置和姿态(四元数) ---
            return self.robot_id, position, orientation
        except p.error:
            # --- [FIX] 修正：在失败时返回一致的类型 ---
            return None, None, None

    def _initialize_joint_info(self):
        """
        初始化关节信息，将joint name和link name都映射到索引。
        这是一个重要的改进，因为我们要按名字查找link。
        """
        if self.robot_id is None:
            return

        # 清空旧数据以支持重新加载
        self.joint_indices.clear()
        self.joint_names.clear()
        self.link_name_to_index.clear()

        num_joints = p.getNumJoints(self.robot_id, physicsClientId=self.client_id)

        # 遍历所有关节，获取link信息
        for i in range(num_joints):
            joint_info = p.getJointInfo(self.robot_id, i, physicsClientId=self.client_id)
            joint_name = joint_info[1].decode('utf-8')
            link_name = joint_info[12].decode('utf-8')  # jointInfo[12] 是 link 的名字
            self.joint_names.append(joint_name)
            self.joint_indices[joint_name] = i
            self.link_name_to_index[link_name] = i  # 将link名字映射到它的索引

    def _setup_physics(self):
        """
        为机器人设置物理属性。
        这个版本会专门为乒乓球拍的胶皮link设置特殊的物理参数。
        """
        if self.robot_id is None:
            return

        # =======================================================
        # 1. 定义胶皮的特殊高性能物理参数
        # =======================================================
        PADDLE_RESTITUTION = 0.95
        PADDLE_LATERAL_FRICTION = 1.8  # 这是制造强烈旋转的关键
        PADDLE_SPINNING_FRICTION = 0.05
        PADDLE_ROLLING_FRICTION = 0.01

        # =======================================================
        # 2. 遍历所有link，并根据名字应用不同的物理参数
        # =======================================================
        print("Setting up physics for robot links...")
        for link_name, link_index in self.link_name_to_index.items():

            # --- 3a. 判断是否为胶皮link ---
            if "rubber_link" in link_name:
                print(f"  -> Applying HIGH-PERFORMANCE physics to '{link_name}' (Index: {link_index})")
                p.changeDynamics(
                    bodyUniqueId=self.robot_id,
                    linkIndex=link_index,
                    restitution=PADDLE_RESTITUTION,
                    lateralFriction=PADDLE_LATERAL_FRICTION,
                    spinningFriction=PADDLE_SPINNING_FRICTION,
                    rollingFriction=PADDLE_ROLLING_FRICTION,
                    physicsClientId=self.client_id
                )
            # --- 3b. 其他所有普通link ---
            else:
                # print(f"  -> Applying STANDARD physics to '{link_name}' (Index: {link_index})")
                p.changeDynamics(
                    bodyUniqueId=self.robot_id,
                    linkIndex=link_index,
                    # 对其他部分使用通用的、较低的摩擦系数
                    lateralFriction=self.constants.ROBOT_LATERAL_FRICTION,
                    physicsClientId=self.client_id
                )

        # 别忘了给base_link也设置一下（它没有关节，索引是-1）
        p.changeDynamics(
            bodyUniqueId=self.robot_id,
            linkIndex=-1,  # -1 代表 base_link
            lateralFriction=self.constants.ROBOT_LATERAL_FRICTION,
            physicsClientId=self.client_id
        )
        print("Physics setup complete.")
class BallisticBallLauncher:
    """
    弹道解算发球器：给定起点和 2D 落点，反推初速度(不使用 RL 模型)。

    名称体现真实对立(learned vs ballistic),区别于历史版本中
    从未接入的 IntelligentBallLauncher。适用于 smoke test 与常规训练/评估。
    """
    SERVING_AREA = {
        'x': [-0.4, 0.4],
        'y': [1.0, 1.3],
        'z': [0.9, 1.1]
    }

    # 保留：4 个离散训练点（评估 / 回归测试用）
    TARGET_POINTS_2D = [
        np.array([ 5/12 * TABLE_GEOMETRY.width, -1/3 * TABLE_GEOMETRY.length], dtype=np.float32),
        np.array([ 2/12 * TABLE_GEOMETRY.width, -1/3 * TABLE_GEOMETRY.length], dtype=np.float32),
        np.array([-2/12 * TABLE_GEOMETRY.width, -1/3 * TABLE_GEOMETRY.length], dtype=np.float32),
        np.array([-5/12 * TABLE_GEOMETRY.width, -1/3 * TABLE_GEOMETRY.length], dtype=np.float32),
    ]

    # 【新增】连续采样区间（类属性，训练脚本可以直接改）
    TARGET_X_RANGE = (-5/12 * TABLE_GEOMETRY.width,  5/12 * TABLE_GEOMETRY.width)
    TARGET_Y_RANGE = (-1/3  * TABLE_GEOMETRY.length, -1/3 * TABLE_GEOMETRY.length)  # 默认锁死在训练值

    # 【新增】采样模式：'continuous' 用区间, 'discrete' 用 TARGET_POINTS_2D
    SAMPLING_MODE = 'continuous'

    TARGET_Z = 0.90
    TIME_OF_FLIGHT = 0.55
    GRAVITY = 9.81

    def __init__(self, ping_pong_server, serve_x_range=None, serve_y_range=None,
                 sampling_mode=None):
        self.server = ping_pong_server
        self.serving_area = self.SERVING_AREA
        self.possible_targets = self.TARGET_POINTS_2D
        # 实例级覆盖(默认为类属性);动态改区间用实例赋值,不做类属性 patch
        self.serve_x_range = serve_x_range if serve_x_range is not None else self.TARGET_X_RANGE
        self.serve_y_range = serve_y_range if serve_y_range is not None else self.TARGET_Y_RANGE
        self.sampling_mode = sampling_mode if sampling_mode is not None else self.SAMPLING_MODE
        print(f"[BallisticBallLauncher] Initialized (mode={self.sampling_mode}).")
        if self.sampling_mode == 'continuous':
            print(f"  serve_x_range = {self.serve_x_range}")
            print(f"  serve_y_range = {self.serve_y_range}")

    def launch_ball(self, serve_landing_point_2d: np.ndarray = None,
                    mirror_y: bool = False, rng=None) -> int:
        """弹道解算发球。mirror_y=True 时整体镜像(y 分量取反), 用于从另一侧发球。

        rng: 采样用随机源; None = 全局 np.random(v3/v4 默认行为不变)。
        V5 环境传 env.np_random, 使发球分布受 reset(seed) 控制、可复现。
        """
        rng = rng if rng is not None else np.random
        # 1. 随机化发球起点
        start_pos = np.array([
            rng.uniform(*self.serving_area['x']),
            rng.uniform(*self.serving_area['y']),
            rng.uniform(*self.serving_area['z']),
        ], dtype=np.float32)

        # 2. 目标点
        if serve_landing_point_2d is None:
            if self.sampling_mode == 'continuous':
                serve_landing_point = np.array([
                    rng.uniform(*self.serve_x_range),
                    rng.uniform(*self.serve_y_range),
                ], dtype=np.float32)
            else:  # 'discrete'
                idx = rng.randint(0, len(self.possible_targets))
                serve_landing_point = self.possible_targets[idx]
        else:
            serve_landing_point = np.asarray(serve_landing_point_2d, dtype=np.float32)

        if mirror_y:
            start_pos[1] = -start_pos[1]
            serve_landing_point[1] = -serve_landing_point[1]

        # 3. 弹道解算：给定 T，求初速度
        T = self.TIME_OF_FLIGHT
        vx = (float(serve_landing_point[0]) - start_pos[0]) / T
        vy = (float(serve_landing_point[1]) - start_pos[1]) / T
        vz = (self.TARGET_Z - start_pos[2]) / T + 0.5 * self.GRAVITY * T
        linear_velocity = [float(vx), float(vy), float(vz)]

        ball_id = self.server.serve(
            start_position=start_pos.tolist(),
            linear_velocity=linear_velocity,
        )
        return ball_id
