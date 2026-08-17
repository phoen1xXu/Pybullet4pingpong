# src/scene_setup.py
import pybullet as p
import numpy as np
import time
import pybullet_data
import math
import os
from src.config import PhysicsConstants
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
        self.table_bounds = {
            'x_min': -1.525 / 2, 'x_max': 1.525 / 2,  # 桌面宽度的一半
            'y_min': -2.74 / 2, 'y_max': 2.74 / 2,  # 桌面长度的一半
            'z_table': 0.76,  # 桌面高度
            'z_net': 0.83625  # 球网高度
        }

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


class PingPongServer_urdf:
    """
    一个与PingPongServer功能类似的乒乓球服务类，
    但它是通过加载URDF文件来创建球体，而不是程序化生成。
    """

    def __init__(self, urdf_path, physics_client_id, max_history_length=10):
        """
        初始化URDF乒乓球服务。

        Args:
            urdf_path (str): 要加载的乒乓球URDF文件的路径。
            physics_client_id (int): PyBullet物理客户端的ID。
            max_history_length (int): 每个球的碰撞历史记录上限。
        """
        self.urdf_path = urdf_path
        self.physics_client_id = physics_client_id
        self.max_history_length = max_history_length

        # 这些跟踪逻辑与原版完全相同
        self.active_balls = []
        self.collision_histories = {}
        self.ball_contact_state = {}

        # 物理常量仍然需要，用于设置动力学和空气动力学
        self.constants = PhysicsConstants()

        # 检查URDF文件是否存在，以防出错
        if not os.path.exists(self.urdf_path):
            raise FileNotFoundError(f"URDF文件未找到，请检查路径: {self.urdf_path}")

    def serve(self, start_position, linear_velocity, angular_velocity=None):
        """
        通过加载URDF文件来发球。

        Returns:
            int: 新创建的球体的bodyUniqueId。
        """
        if angular_velocity is None:
            angular_velocity = [0, 0, 0]

        # --- 核心区别：使用 p.loadURDF 代替 p.createMultiBody ---
        ball_id = p.loadURDF(
            fileName=self.urdf_path,
            basePosition=start_position,
            baseOrientation=p.getQuaternionFromEuler([0, 0, 0]),  # 使用默认姿态
            physicsClientId=self.physics_client_id
        )

        # --- 后续逻辑与原版完全相同 ---
        # 设置物理属性（弹性、摩擦力等）
        p.changeDynamics(
            bodyUniqueId=ball_id,
            linkIndex=-1,  # -1 表示基座
            restitution=self.constants.BALL_RESTITUTION,
            lateralFriction=self.constants.BALL_LATERAL_FRICTION,
            spinningFriction=self.constants.BALL_SPINNING_FRICTION,
            physicsClientId=self.physics_client_id
        )

        # [改] 直接设置速度，不需要先 step
        p.resetBaseVelocity(
            objectUniqueId=ball_id,
            linearVelocity=linear_velocity,
            angularVelocity=angular_velocity,
            physicsClientId=self.physics_client_id)
        # [删除] 之前的两次 p.stepSimulation

        self.active_balls.append(ball_id)
        self.collision_histories[ball_id] = deque(maxlen=self.max_history_length)
        self.ball_contact_state[ball_id] = False



        return ball_id

    # ===================================================================
    # 以下方法与 PingPongServer 完全相同，可以直接复用。
    # 它们只关心 ball_id，不关心球是如何被创建的。
    # ===================================================================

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
                        magnus_force = self.constants.MAGNUS_COEFFICIENT * np.cross(angular_vel, linear_vel)
                        total_aero_force = drag_force + magnus_force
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
        for ball_id in balls_to_remove:
            self.remove_ball(ball_id)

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
                'position': tuple(f'{x:.4f}' for x in ball_pos),
                'velocity': tuple(f'{v:.4f}' for v in ball_vel),
                'collided_with': body_name,  # 顶层名称: 'robot', 'table', 'ground'
                'link_name': link_name  # 具体连杆: 'arm_link_1', 'net_link', 'ground'
            }

            self.collision_histories[ball_id].append(collision_event)
            return collision_event

        # 如果不再接触，则重置状态标志，为下一次碰撞做准备
        elif not is_currently_in_contact and was_previously_in_contact:
            self.ball_contact_state[ball_id] = False

        return None

    def remove_ball(self, ball_id):
        if ball_id in self.active_balls:
            self.active_balls.remove(ball_id)
        if ball_id in self.collision_histories:
            del self.collision_histories[ball_id]
        if ball_id in self.ball_contact_state:
            del self.ball_contact_state[ball_id]
        try:
            p.removeBody(ball_id, physicsClientId=self.physics_client_id)
        except p.error:
            pass


class IntelligentBallLauncher:
    """
    一个智能发球器，使用【硬编码】的预训练模型和参数来决定发球速度。
    它封装了加载模型、选择目标、构建观察和执行发球的完整流程。
    使用时，只需提供一个 PingPongServer 实例即可。
    """
    ### [MODIFIED] ###
    # 1. 将所有配置参数硬编码为类属性
    MODEL_PATH = os.path.join(PROJECT_ROOT, "trained_model", "far_left_right_mid_2.zip")

    SERVING_AREA = {
        'x': [-1.0, 1.0],
        'y': [1.0, 1.5],
        'z': [0.8, 1.2]
    }

    # 为了计算目标点，我们在这里也定义桌面尺寸
    _TABLE_WIDTH = 1.525
    _TABLE_LENGTH = 2.74

    TARGET_POINTS_2D = [
        np.array([5 / 12 * _TABLE_WIDTH, -1 / 3 * _TABLE_LENGTH], dtype=np.float32),
        np.array([2 / 12 * _TABLE_WIDTH, -1 / 3 * _TABLE_LENGTH], dtype=np.float32),
        # np.array([0 / 12 * _TABLE_WIDTH, -1 / 3 * _TABLE_LENGTH], dtype=np.float32),
        # np.array([-2 / 12 * _TABLE_WIDTH, -1 / 3 * _TABLE_LENGTH], dtype=np.float32),
        # np.array([-5 / 12 * _TABLE_WIDTH, -1 / 3 * _TABLE_LENGTH], dtype=np.float32)
    ]

    def __init__(self, ping_pong_server: PingPongServer):
        """
        初始化智能发球器。

        ### [MODIFIED] ###
        构造函数现在变得非常简单，只需传入一个 server 对象。

        Args:
            ping_pong_server (PingPongServer): 一个已经实例化的 PingPongServer 对象，用于执行发球。
        """
        if not os.path.exists(self.MODEL_PATH):
            raise FileNotFoundError(f"硬编码的模型文件未找到: {self.MODEL_PATH}")

        print(f"正在加载智能发球模型: {self.MODEL_PATH}")
        self.model = SAC.load(self.MODEL_PATH)
        print("模型加载成功。")

        # 将类属性赋值给实例属性
        self.server = ping_pong_server
        self.serving_area = self.SERVING_AREA
        self.possible_targets = self.TARGET_POINTS_2D

    def launch_ball(self, target_point_2d: np.ndarray = None) -> int:
        """
        执行一次智能发球。

        该方法会随机选择一个发球点和目标点（如果未指定），
        然后使用AI模型预测最佳发球速度，并发出乒乓球。

        Args:
            target_point_2d (np.ndarray, optional):
                一个指定的2D目标点。如果为 None，将从硬编码的列表中随机选择一个。
                这对于课程学习或特定场景测试非常有用。

        Returns:
            int: 发出的乒乓球的 bodyUniqueId。
        """
        # 1. 随机化发球点
        start_pos = np.array([
            np.random.uniform(*self.serving_area[k]) for k in 'xyz'
        ], dtype=np.float32)

        # 2. 确定目标点
        if target_point_2d is None:
            # 如果未指定目标，从列表中随机选择一个
            selected_index = np.random.randint(0, len(self.possible_targets))
            current_target = self.possible_targets[selected_index]
        else:
            # 使用用户指定的目标
            current_target = target_point_2d

        # 3. 构建模型所需的观察值
        observation = np.concatenate([start_pos, current_target]).astype(np.float32)

        # 4. 使用模型预测动作 (发球速度)
        action_velocity, _ = self.model.predict(observation, deterministic=True)

        # 5. 调用底层的 PingPongServer 来执行发球
        ball_id = self.server.serve(
            start_position=start_pos.tolist(),
            linear_velocity=action_velocity.tolist()
        )

        print(f"智能发球器已发球。目标: {current_target}, 起始位置: {np.round(start_pos, 2)}")
        return ball_id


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
class RandomBallLauncher:
    """
    随机发球器（signature 兼容 IntelligentBallLauncher）。

    不使用 RL 模型，用弹道解算：给定起点和 2D 落点，反推初速度。
    适用于 smoke test 和不需要智能发球策略的场景。
    """
    SERVING_AREA = {
        'x': [-0.4, 0.4],
        'y': [1.0, 1.3],
        'z': [0.9, 1.1]
    }

    _TABLE_WIDTH = 1.525
    _TABLE_LENGTH = 2.74

    # 保留：4 个离散训练点（评估 / 回归测试用）
    TARGET_POINTS_2D = [
        np.array([ 5/12 * _TABLE_WIDTH, -1/3 * _TABLE_LENGTH], dtype=np.float32),
        np.array([ 2/12 * _TABLE_WIDTH, -1/3 * _TABLE_LENGTH], dtype=np.float32),
        np.array([-2/12 * _TABLE_WIDTH, -1/3 * _TABLE_LENGTH], dtype=np.float32),
        np.array([-5/12 * _TABLE_WIDTH, -1/3 * _TABLE_LENGTH], dtype=np.float32),
    ]

    # 【新增】连续采样区间（类属性，训练脚本可以直接改）
    TARGET_X_RANGE = (-5/12 * _TABLE_WIDTH,  5/12 * _TABLE_WIDTH)
    TARGET_Y_RANGE = (-1/3  * _TABLE_LENGTH, -1/3 * _TABLE_LENGTH)  # 默认锁死在训练值

    # 【新增】采样模式：'continuous' 用区间, 'discrete' 用 TARGET_POINTS_2D
    SAMPLING_MODE = 'continuous'

    TARGET_Z = 0.90
    TIME_OF_FLIGHT = 0.55
    GRAVITY = 9.81

    def __init__(self, ping_pong_server):
        self.server = ping_pong_server
        self.serving_area = self.SERVING_AREA
        self.possible_targets = self.TARGET_POINTS_2D
        print(f"[RandomBallLauncher] Initialized (mode={self.SAMPLING_MODE}).")
        if self.SAMPLING_MODE == 'continuous':
            print(f"  TARGET_X_RANGE = {self.TARGET_X_RANGE}")
            print(f"  TARGET_Y_RANGE = {self.TARGET_Y_RANGE}")

    def launch_ball(self, target_point_2d: np.ndarray = None) -> int:
        # 1. 随机化发球起点
        start_pos = np.array([
            np.random.uniform(*self.serving_area['x']),
            np.random.uniform(*self.serving_area['y']),
            np.random.uniform(*self.serving_area['z']),
        ], dtype=np.float32)

        # 2. 目标点
        if target_point_2d is None:
            if self.SAMPLING_MODE == 'continuous':
                target_2d = np.array([
                    np.random.uniform(*self.TARGET_X_RANGE),
                    np.random.uniform(*self.TARGET_Y_RANGE),
                ], dtype=np.float32)
            else:  # 'discrete'
                idx = np.random.randint(0, len(self.possible_targets))
                target_2d = self.possible_targets[idx]
        else:
            target_2d = np.asarray(target_point_2d, dtype=np.float32)

        # 3. 弹道解算：给定 T，求初速度
        T = self.TIME_OF_FLIGHT
        vx = (float(target_2d[0]) - start_pos[0]) / T
        vy = (float(target_2d[1]) - start_pos[1]) / T
        vz = (self.TARGET_Z - start_pos[2]) / T + 0.5 * self.GRAVITY * T
        linear_velocity = [float(vx), float(vy), float(vz)]

        ball_id = self.server.serve(
            start_position=start_pos.tolist(),
            linear_velocity=linear_velocity,
        )
        return ball_id
