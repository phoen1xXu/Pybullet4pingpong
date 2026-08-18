#src/robot_controller.py
import pybullet as p
import numpy as np
import time
import pybullet_data
import math
import os

class RobotController:
    def __init__(self, robot_id, physics_client_id, sim_time_step=1./240.):
        print(f"Initializing Robot class for robot_id: {robot_id}...")
        self.client_id = physics_client_id
        self.robot_id = robot_id
        self.slider_joint_indices = []
        self.arm_joint_indices = []
        self.controllable_joint_indices = []
        self.paddle_link_index = -1  # 默认为-1，表示未找到
        self.red_rubber_link_index = -1
        self.black_rubber_link_index = -1
        self.paddle_offset_in_link_frame = [0, 0, 0.170]  # 定义球拍中心在手腕link坐标系下的偏移量
        self.lower_limits, self.upper_limits, self.joint_ranges, self.rest_poses = [], [], [], []
        self.REFERENCE_ORIENTATION_EULER = [-math.pi / 2, 0, 0]
        self.REFERENCE_NORMAL_VECTOR = np.array([0.0, 1.0, 0.0])
        num_joints = p.getNumJoints(self.robot_id, self.client_id)
        for i in range(num_joints):
            joint_info = p.getJointInfo(self.robot_id, i, self.client_id)
            # 只关心可动的平移和旋转关节
            if joint_info[2] == p.JOINT_PRISMATIC or joint_info[2] == p.JOINT_REVOLUTE:
                self.lower_limits.append(joint_info[8])  # 关节活动范围下限
                self.upper_limits.append(joint_info[9])  # 关节活动范围上限
                self.joint_ranges.append(joint_info[9] - joint_info[8])  # 关节活动总范围
                self.rest_poses.append(0)  # 设定一个静止姿态，0 是一个不错的选择

        # --- 新增一个属性来存储末端执行器的索引 ---
        self.end_effector_link_index = -1

        self._identify_parts()
        # =====================================================================================
        # [新增] V1.0 动态挥拍控制器所需的状态变量
        # =====================================================================================
        self.sim_time_step = sim_time_step  # 存储仿真步长，用于时间计算

        # 1. 状态机，用于管理挥拍过程
        self.swing_state = "IDLE"  # 可能的状态: "IDLE", "SWINGING"

        # 2. 轨迹数据
        self.trajectory_waypoints = []  # 存储生成的轨迹路径点 [(pos, orn), ...]

        # 3. 挥拍过程的计时与进度
        self.swing_duration_steps = 0  # 挥拍总时长 (以仿真步数为单位)
        self.swing_current_step = 0  # 当前挥拍已执行的步数
        # =====================================================================================

        print("Robot class initialized successfully.")
        print(f"  - Found {len(self.controllable_joint_indices)} controllable joints.")
        print(f"  - Red rubber link index: {self.red_rubber_link_index}")
        print(f"  - Black rubber link index: {self.black_rubber_link_index}")
        if self.paddle_link_index != -1:
            print(f"  - Paddle link index: {self.paddle_link_index}")
        else:
            print("  - Paddle link not found in URDF, will use rubber link for orientation.")
        if self.end_effector_link_index != -1:
            print(f"  - 成功找到末端执行器Link ('ee_link')，索引为: {self.end_effector_link_index}")
        else:
            print("  - 警告：未找到末端执行器Link ('ee_link')！")

    def _identify_parts(self):
        """
        [FIXED & REFINED]
        识别机器人的关键部件，如滑轨、臂部关节和末端执行器连杆。
        确保所有pybullet调用都显式传递了正确的physicsClientId。
        """
        print("  Identifying robot parts...")
        num_joints = p.getNumJoints(self.robot_id, physicsClientId=self.client_id)

        # 1. 创建从 link 名称到 joint 索引的映射
        # 这是导致错误的核心部分，现在已修正
        try:
            link_name_to_index = {
                p.getJointInfo(self.robot_id, i, physicsClientId=self.client_id)[12].decode('utf-8'): i
                for i in range(num_joints)
            }
        except p.error as e:
            print(f"严重错误: 在为 robot_id={self.robot_id} on client_id={self.client_id} 获取关节信息时失败。")
            raise e

        # 2. 识别滑轨和臂部关节
        all_controllable_joints = []
        for i in range(num_joints):
            joint_info = p.getJointInfo(self.robot_id, i, physicsClientId=self.client_id)
            joint_type = joint_info[2]
            if joint_type == p.JOINT_PRISMATIC or joint_type == p.JOINT_REVOLUTE:
                all_controllable_joints.append(i)

        self.slider_joint_indices = all_controllable_joints[0:2]
        self.arm_joint_indices = all_controllable_joints[2:8]
        self.controllable_joint_indices = self.slider_joint_indices + self.arm_joint_indices

        # 3. 使用映射来安全地查找关键 link 的索引
        if "red_rubber_link" not in link_name_to_index or "black_rubber_link" not in link_name_to_index:
            raise Exception("URDF file is missing 'red_rubber_link' or 'black_rubber_link'!")

        self.red_rubber_link_index = link_name_to_index["red_rubber_link"]
        self.black_rubber_link_index = link_name_to_index["black_rubber_link"]

        if "paddle_link" in link_name_to_index:
            self.paddle_link_index = link_name_to_index["paddle_link"]

        if "ee_link" in link_name_to_index:
            self.end_effector_link_index = link_name_to_index["ee_link"]
        else:
            # 备用方案：如果URDF中没有明确的'ee_link'，则使用最后一个关节的link
            self.end_effector_link_index = num_joints - 1

    def get_joint_states(self):
        """获取关节状态 (代码不变)"""
        joint_states = p.getJointStates(self.robot_id, self.controllable_joint_indices, physicsClientId=self.client_id)
        positions = [state[0] for state in joint_states]
        velocities = [state[1] for state in joint_states]
        return positions, velocities

    def get_end_effector_pose(self):
        """
        通过计算红黑胶皮的中点，获取末端执行器的精确位姿。
        """
        # 1. 获取红、黑胶皮的状态
        state_red = p.getLinkState(self.robot_id, self.red_rubber_link_index, physicsClientId=self.client_id)
        state_black = p.getLinkState(self.robot_id, self.black_rubber_link_index, physicsClientId=self.client_id)

        # 2. 计算中点位置
        pos_red = np.array(state_red[0])
        pos_black = np.array(state_black[0])
        center_pos = (pos_red + pos_black) / 2.0

        # 3. 决定使用哪个link的姿态
        if self.paddle_link_index != -1:
            # 如果找到了paddle_link，优先使用它的姿态
            state_paddle = p.getLinkState(self.robot_id, self.paddle_link_index, physicsClientId=self.client_id)
            orn = state_paddle[1]
        else:
            # 否则，使用红色胶皮的姿态作为备选
            orn = state_red[1]

        return tuple(center_pos), orn

    def set_joints_by_meters_and_degrees(self, targets_meters_and_deg):
        """
        高层控制器：接收一个混合单位的数组来设置所有关节。
        前两个关节（滑轨）使用米，后六个关节（机械臂）使用度。

        Args:
            targets_meters_and_deg (list of 8 floats):
                一个8元素的列表，格式为 [滑轨Y(m), 滑轨X(m), 臂1(°), 臂2(°), 臂3(°), 臂4(°), 臂5(°), 臂6(°)]
        """
        if len(targets_meters_and_deg) != 8:
            print(f"错误: 期望输入8个目标值，但收到了 {len(targets_meters_and_deg)} 个。")
            return

        # 1. 拆分输入数组
        linear_targets = targets_meters_and_deg[0:2]  # 前两个是米，无需转换
        angular_targets_deg = targets_meters_and_deg[2:8] # 后六个是度

        # 2. 只对角度部分进行单位转换
        angular_targets_rad = [np.radians(deg) for deg in angular_targets_deg]

        # 3. 重新组合成物理引擎所需的格式 (米 + 弧度)
        final_target_positions = linear_targets + angular_targets_rad

        # 4. 调用底层的、使用原始单位的控制器
        self.set_joint_positions(final_target_positions)

    def set_joint_positions(self, target_positions):
        """
        终极精细化控制：为滑轨和机械臂提供各自独立的、可调的PID参数以消除振荡和抖动。
        """
        # 由于需要为所有关节提供PID，我们不再需要分离索引
        # 您可以把__init__和_identify_parts改回之前的版本，使用单一的self.controllable_joint_indices
        # 如果不改，这里的代码也能兼容
        all_joint_indices = self.slider_joint_indices + self.arm_joint_indices
        if len(target_positions) != len(all_joint_indices):
            print("错误: 目标位置数量与可控关节数量不匹配。")
            return

        kp_y, kd_y, force_y = 0.05, 1.2, 5000
        kp_x, kd_x, force_x = 0.06, 1.15, 5000
        kp_arm = 0.15
        kd_arm = 1.0
        force_arm = 5000

        position_gains_kp = [kp_y, kp_x] + [kp_arm] * 6
        velocity_gains_kd = [kd_y, kd_x] + [kd_arm] * 6
        max_forces = [force_y, force_x] + [force_arm] * 6

        p.setJointMotorControlArray(
            bodyUniqueId=self.robot_id,
            jointIndices=all_joint_indices,
            controlMode=p.POSITION_CONTROL,
            targetPositions=target_positions,
            forces=max_forces,
            positionGains=position_gains_kp,
            velocityGains=velocity_gains_kd,
            physicsClientId=self.client_id
        )

    def calculate_orientation_from_normal(self, target_normal):
        """
        根据目标法向量，计算出无歧义的目标姿态四元数。
        """
        ref_normal = self.REFERENCE_NORMAL_VECTOR
        target_normal = np.array(target_normal)
        target_normal = target_normal / np.linalg.norm(target_normal)  # 标准化

        # 计算参考法向量和目标法向量之间的点积，检查是否平行
        dot_product = float(np.clip(np.dot(ref_normal, target_normal), -1.0, 1.0))


        # 如果向量几乎平行，无需旋转
        if np.isclose(dot_product, 1.0):
            return p.getQuaternionFromEuler(self.REFERENCE_ORIENTATION_EULER)

        # 如果向量几乎反向平行
        if np.isclose(dot_product, -1.0):
            # 绕任意垂直轴旋转180度，这里我们选择X轴
            rot_axis = [1, 0, 0]
            rot_angle = math.pi
        else:
            # 常规情况：计算旋转轴和角度
            rot_axis = np.cross(ref_normal, target_normal)
            rot_angle = math.acos(dot_product)

        # 从轴-角创建一个"增量"旋转
        delta_quaternion = p.getQuaternionFromAxisAngle(rot_axis, rot_angle)

        # 获取基准姿态的四元数
        reference_quaternion = p.getQuaternionFromEuler(self.REFERENCE_ORIENTATION_EULER)

        # 将增量旋转应用到基准姿态上，得到最终姿态
        # p.multiplyTransforms 返回 (pos, orn)，我们只需要姿态 orn
        _, final_orientation = p.multiplyTransforms(
            [0, 0, 0], delta_quaternion,
            [0, 0, 0], reference_quaternion
        )

        return final_orientation

    def solve_ik(self, target_position, target_orientation):
        """对红胶皮末端解 IK(限制在关节活动范围内),返回 8 关节目标位姿列表。

        供 v3/v4 环境统一调用,避免每份环境维护自己的 _ik_solve 副本。
        """
        joint_poses = p.calculateInverseKinematics(
            bodyUniqueId=self.robot_id,
            endEffectorLinkIndex=self.red_rubber_link_index,
            targetPosition=list(target_position),
            targetOrientation=list(target_orientation),
            lowerLimits=self.lower_limits, upperLimits=self.upper_limits,
            jointRanges=self.joint_ranges, restPoses=self.rest_poses,
            maxNumIterations=100,
            physicsClientId=self.client_id
        )
        return list(joint_poses[:8])

    def close(self):
        """
        关闭控制器。主仿真环境的断开由环境/调用方负责。
        """
        print(f"RobotController for robot_id {self.robot_id} is being closed.")