#src/robot_controller.py
import pybullet as p
import numpy as np
import time
import pybullet_data
import math
import os
from scipy.interpolate import splprep, splev
from src.kinematics_manager import KinematicsManager

class JointTrajectoryExecutor:
    """
    一个用于执行关节空间线性插值轨迹的辅助类。

    这个类的实例代表一个“一次性”的运动任务。它被创建后，
    可以在每个仿真步骤中调用其 step() 方法，以获取当前时刻
    机械臂应该达到的关节角度。
    """

    def __init__(self,start_pose_m_and_rad, end_pose_m_and_rad, duration,sim_time_step=1./240.):
        """
        初始化一个轨迹执行任务。

        Args:
            start_angles_rad (np.ndarray): 6个关节的起始角度 (弧度)。
            end_angles_rad (np.ndarray): 6个关节的目标角度 (弧度)。
            duration (float): 完成整个轨迹所需的总时间 (秒)。
        """
        if duration <= 0:
            raise ValueError("Duration must be positive.")

        # 这里使用修正后的参数名
        self.start_pose = np.array(start_pose_m_and_rad)
        self.end_pose = np.array(end_pose_m_and_rad)
        self.duration = duration
        self.sim_time_step = sim_time_step
        # [改] 用仿真步数代替挂钟时间
        self.elapsed_steps = 0
        self.total_steps = max(1, int(round(duration / sim_time_step)))
        self.is_done = False
    def step(self):
        """
        计算并返回当前仿真步骤的目标关节角度。

        在每个仿真循环中调用此方法。

        Returns:
            tuple: (is_done, current_target_angles_rad)
                - is_done (bool): 如果轨迹已完成，则为 True。
                - current_target_angles_rad (list): 当前时刻6个臂部关节的目标角度 (弧度)。
        """
        if self.is_done:
            return True, self.end_pose.tolist()

            self.elapsed_steps += 1
            progress = min(self.elapsed_steps / self.total_steps, 1.0)

            # S 曲线平滑
            s = progress * progress * progress * (progress * (progress * 6.0 - 15.0) + 10.0)
            current_angles = self.start_pose + (self.end_pose - self.start_pose) * s

            if progress >= 1.0:
                self.is_done = True

        return self.is_done, current_angles.tolist()

class MotionSequencePlayer:
    """
    一个高级运动序列播放器。

    它可以管理一个由多个连续的、基于时间的运动阶段组成的完整动作序列。
    每个阶段由一个 ScheduledTrajectoryExecutor 实例表示。
    """
    def __init__(self):
        self.sequence = []  # 存储 (executor, start_time, end_time) 的元组
        self.is_empty = True

    def add_motion_phase(self, executor: 'ScheduledTrajectoryExecutor'):
        """
        向序列中添加一个新的运动阶段。

        Args:
            executor (ScheduledTrajectoryExecutor): 已配置好的调度式轨迹执行器。
        """
        if not self.sequence or executor.start_time >= self.sequence[-1][2]:
            self.sequence.append((executor, executor.start_time, executor.end_time))
            self.is_empty = False
        else:
            raise ValueError("New motion phase must start after the previous one ends.")

    def step(self, current_sim_time_s):
        """
        根据当前仿真时间，计算并返回当前的目标关节姿态。

        它会自动在序列中查找当前活动的运动阶段。

        Args:
            current_sim_time_s (float): 当前的仿真总时间 (秒)。

        Returns:
            tuple: (phase_index, status, current_target_pose)
                - phase_index (int): 当前阶段的索引 (-1表示等待, 0, 1, ...)。
                - status (str): 当前阶段的状态 ("WAITING", "MOVING", "DONE")。
                - current_target_pose (list): 当前时刻8个关节的目标姿态。
        """
        if self.is_empty:
            return -1, "EMPTY", []

        # 情况1: 仿真时间在第一个动作开始之前
        first_executor, first_start_time, _ = self.sequence[0]
        if current_sim_time_s < first_start_time:
            # 保持在第一个动作的起始姿态
            return -1, "WAITING_SEQUENCE", first_executor.start_pose.tolist()

        # 遍历序列，寻找当前时间所在的阶段
        for i, (executor, start_time, end_time) in enumerate(self.sequence):
            if start_time <= current_sim_time_s < end_time:
                status, pose = executor.step(current_sim_time_s)
                return i, status, pose

        # 情况2: 仿真时间在最后一个动作结束之后
        last_executor, _, _ = self.sequence[-1]
        # 保持在最后一个动作的结束姿态
        return len(self.sequence) - 1, "SEQUENCE_DONE", last_executor.end_pose.tolist()

class ScheduledTrajectoryExecutor:
    """
    一个用于执行【调度式】关节空间轨迹的辅助类。

    与 JointTrajectoryExecutor 不同，此类允许指定一个明确的开始和结束时间。
    它会根据当前的仿真时间，自动管理“等待-执行-完成”的整个生命周期。
    """

    def __init__(self, start_pose_m_and_rad, end_pose_m_and_rad, start_time_s, end_time_s):
        """
        初始化一个调度式轨迹任务。

        Args:
            start_pose_m_and_rad (np.ndarray): 8个关节的起始姿态 (米和弧度)。
            end_pose_m_and_rad (np.ndarray): 8个关节的目标姿态 (米和弧度)。
            start_time_s (float): 任务开始的仿真时间 (秒)。
            end_time_s (float): 任务结束的仿真时间 (秒)。
        """
        if start_time_s >= end_time_s:
            raise ValueError("End time must be greater than start time.")

        self.start_pose = np.array(start_pose_m_and_rad)
        self.end_pose = np.array(end_pose_m_and_rad)
        self.start_time = start_time_s
        self.end_time = end_time_s
        self.duration = end_time_s - start_time_s

        self.status = "WAITING"

    def step(self, current_sim_time_s):
        """
        根据当前仿真时间，计算并返回当前的目标关节姿态。

        在每个仿真循环中调用此方法。

        Args:
            current_sim_time_s (float): 当前的仿真总时间 (秒)。

        Returns:
            tuple: (status, current_target_pose_m_and_rad)
                - status (str): 当前任务状态 ("WAITING", "MOVING", "DONE")。
                - current_target_pose_m_and_rad (list): 当前时刻8个关节的目标姿态。
        """
        # 状态1: 尚未到达开始时间，保持在起始姿态
        if current_sim_time_s < self.start_time:
            self.status = "WAITING"
            return self.status, self.start_pose.tolist()

        # 状态2: 已经超过结束时间，锁定在终点姿态
        if current_sim_time_s >= self.end_time:
            self.status = "DONE"
            return self.status, self.end_pose.tolist()

        # 状态3: 处于运动区间，使用五次多项式做 S 曲线插值
        self.status = "MOVING"
        t = (current_sim_time_s - self.start_time) / self.duration
        t = max(0.0, min(1.0, t))
        # quintic smoothstep: s(0)=0, s(1)=1, s'(0)=s'(1)=0, s''(0)=s''(1)=0
        s = t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
        current_pose = self.start_pose + (self.end_pose - self.start_pose) * s
        return self.status, current_pose.tolist()


class RobotController:
    def __init__(self, robot_id, physics_client_id, sim_time_step=1./240.):
        print(f"Initializing Robot class for robot_id: {robot_id}...")
        self.client_id = physics_client_id
        self.robot_id = robot_id
        # --- [REFACTORED] 核心修改：从单例管理器获取运动学资源 ---
        print("  - Requesting kinematics resources from KinematicsManager...")
        self.kin_manager = KinematicsManager.get_instance()
        self.kinematics_client_id = self.kin_manager.client_id
        self.kinematics_robot_id = self.kin_manager.robot_id
        print(f"  - Resources received: Client ID {self.kinematics_client_id}, Robot ID {self.kinematics_robot_id}")
        # ----------------------------------------------------------------
        self.slider_joint_indices = []
        self.arm_joint_indices = []
        self.controllable_joint_indices = []
        self.paddle_link_index = -1  # 默认为-1，表示未找到
        self.red_rubber_link_index = -1
        self.black_rubber_link_index = -1
        self.paddle_offset_in_link_frame = [0, 0, 0.170]  # 定义球拍中心在手腕link坐标系下的偏移量
        self.ll, self.ul, self.jr, self.rp = [], [], [], []
        self.REFERENCE_ORIENTATION_EULER = [-math.pi / 2, 0, 0]
        self.REFERENCE_NORMAL_VECTOR = np.array([0.0, 1.0, 0.0])
        num_joints = p.getNumJoints(self.robot_id, self.client_id)
        for i in range(num_joints):
            joint_info = p.getJointInfo(self.robot_id, i, self.client_id)
            # 只关心可动的平移和旋转关节
            if joint_info[2] == p.JOINT_PRISMATIC or joint_info[2] == p.JOINT_REVOLUTE:
                self.ll.append(joint_info[8])  # 关节活动范围下限
                self.ul.append(joint_info[9])  # 关节活动范围上限
                self.jr.append(joint_info[9] - joint_info[8])  # 关节活动总范围
                self.rp.append(0)  # 设定一个静止姿态，0 是一个不错的选择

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

    def move_to_pose_ik(self, target_position, target_orientation=None):
        """
        使用逆运动学计算关节角度，并移动机器人末端(红胶皮中心)到目标位姿。

        Args:
            target_position (list or tuple): 目标位置 [x, y, z]。
            target_orientation (list or tuple, optional): 目标姿态(四元数) [x, y, z, w]。
                                                          如果为 None，则不约束姿态。
        """
        # 确保 red_rubber_link_index 已被正确识别
        if self.red_rubber_link_index == -1:
            print("错误: red_rubber_link 未找到，无法执行IK。")
            return

        # 调用 PyBullet 的 IK 求解器
        # 注意：endEffectorLinkIndex 设置为红胶皮的索引
        joint_poses = p.calculateInverseKinematics(
            bodyUniqueId=self.robot_id,
            endEffectorLinkIndex=self.red_rubber_link_index,
            targetPosition=target_position,
            targetOrientation=target_orientation,
            lowerLimits=self.ll,
            upperLimits=self.ul,
            jointRanges=self.jr,
            restPoses=self.rp,
            maxNumIterations=100,  # 设置一个合理的迭代次数
            physicsClientId=self.client_id
        )

        # 复用现有的、经过PID调优的关节控制器来执行移动
        # 这可以确保运动的平滑和稳定
        self.set_joint_positions(target_positions=list(joint_poses))

    def _calculate_orientation_from_normal(self, target_normal):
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

    def move_with_normal_vector(self, target_position, target_normal):
        """
        高层控制器：移动机器人末端到指定位置，并使其拍面法向量对准目标向量。

        Args:
            target_position (list or tuple): 目标位置 [x, y, z]。
            target_normal (list or tuple): 目标拍面法向量 [x, y, z]。
        """
        # 1. 计算目标姿态
        target_orientation = self._calculate_orientation_from_normal(target_normal)

        # 2. 复用现有的IK控制器执行移动
        self.move_to_pose_ik(target_position, target_orientation)

    def start_joint_trajectory(self, end_angles_deg, duration):
        """
        创建一个关节空间轨迹任务，并返回其执行器。

        此方法会获取机器人手臂当前的关节角度作为起点，然后创建一个
        JointTrajectoryExecutor 实例来处理从当前姿态到目标姿态的平滑过渡。

        Args:
            end_angles_deg (list of 6 floats): 机械臂6个关节的目标角度 (单位: 度)。
            duration (float): 完成运动所需的总时间 (秒)。

        Returns:
            JointTrajectoryExecutor: 一个可以控制该轨迹任务的执行器实例。
        """
        if len(end_angles_deg) != 6:
            raise ValueError("end_angles_deg must be a list of 6 angles.")

        # 1. 获取当前的臂部关节角度 (已经是弧度)
        current_joint_positions, _ = self.get_joint_states()
        start_angles_rad = current_joint_positions[2:8]  # 只取臂部的6个关节

        # 2. 将目标角度从度转换为弧度
        end_angles_rad = [np.radians(deg) for deg in end_angles_deg]

        # 3. 创建并返回执行器实例
        print(f"启动新轨迹: 持续时间 {duration}s")
        executor = JointTrajectoryExecutor(
            start_angles_rad=start_angles_rad,
            end_angles_rad=end_angles_rad,
            duration=duration,
            sim_time_step = self.sim_time_step  # [新增这一行]
        )
        return executor

    def calculate_fk_trajectory(self, start_angles_m_and_rad, end_angles_m_and_rad, num_points=50):
        """
        纯数学解算：根据起始和终点关节角度，计算出球拍中心(红胶皮)的笛卡尔空间运动轨迹。

        此方法使用一个独立的、不可见的PyBullet客户端进行高速计算，
        不会影响主仿真环境。

        Args:
            start_angles_m_and_rad (list of 8 floats):
                8个关节的起始角度/位置 [滑轨Y(m), 滑轨X(m), 臂1-6(rad)]。
            end_angles_m_and_rad (list of 8 floats):
                8个关节的终点角度/位置 [滑轨Y(m), 滑轨X(m), 臂1-6(rad)]。
            num_points (int): 轨迹线上要采样的点数。

        Returns:
            list of tuples: 包含num_points个三维坐标点的轨迹线，例如 [(x1,y1,z1), (x2,y2,z2), ...]。
        """
        # --- [CRITICAL FIX] ---
        # 在方法开始时，就从管理器中获取所有需要的【影子机器人】的索引

        # ----------------------
        if self.red_rubber_link_index == -1:
            print("错误: red_rubber_link 未找到，无法计算正向运动学轨迹。")
            return []

        if len(start_angles_m_and_rad) != 8 or len(end_angles_m_and_rad) != 8:
            raise ValueError("起始和终点角度列表必须包含8个元素。")

        trajectory_points = []
        start_q = np.array(start_angles_m_and_rad)
        end_q = np.array(end_angles_m_and_rad)

        # [FIX] 从管理器获取影子机器人的可控关节索引

        # 在关节空间进行线性插值
        for i in range(num_points):
            progress = i / (num_points - 1)
            current_q = start_q + (end_q - start_q) * progress

            # --- 在“影子”环境中进行计算 ---
            # 1. 强制设置“影子”机器人的关节状态。这是一个非常快速的操作。
            # 注意：p.resetJointState 需要 jointIndex 和 targetValue
            for j_idx, j_val in zip(self.controllable_joint_indices, current_q):
                p.resetJointState(
                    bodyUniqueId=self.kinematics_robot_id,
                    jointIndex=j_idx,
                    targetValue=j_val,
                    physicsClientId=self.kinematics_client_id
                )

            # 2. 获取目标连杆（红胶皮）在世界坐标系中的状态
            link_state = p.getLinkState(
                bodyUniqueId=self.kinematics_robot_id,
                linkIndex=self.red_rubber_link_index,
                computeForwardKinematics=True,  # 确保FK已更新
                physicsClientId=self.kinematics_client_id
            )

            # 3. 提取并存储世界坐标
            world_position = link_state[0]
            trajectory_points.append(world_position)

        return trajectory_points

    def create_full_body_trajectory_executor(self, start_pose_m_and_deg, end_pose_m_and_deg, duration):
        """
        [V2.0 NEW] 创建一个完整的8自由度(滑轨+机械臂)轨迹任务，并返回其执行器。

        此方法接收起始和目标姿态(混合单位)，将其转换为物理引擎所需的
        单位(米和弧度)，然后创建一个 JointTrajectoryExecutor 实例来处理平滑过渡。

        Args:
            start_pose_m_and_deg (list of 8 floats):
                8个关节的起始姿态 [滑轨Y(m), 滑轨X(m), 臂1(°)...臂6(°)]。
            end_pose_m_and_deg (list of 8 floats):
                8个关节的目标姿态 [滑轨Y(m), 滑轨X(m), 臂1(°)...臂6(°)]。
            duration (float): 完成运动所需的总时间 (秒)。

        Returns:
            JointTrajectoryExecutor: 一个可以控制该8自由度轨迹任务的执行器实例。
        """
        if len(start_pose_m_and_deg) != 8 or len(end_pose_m_and_deg) != 8:
            raise ValueError("起始和目标姿态列表必须包含8个元素。")

        # 1. 分离并转换起始姿态的单位
        start_slider_m = start_pose_m_and_deg[:2]
        start_arm_deg = start_pose_m_and_deg[2:]
        start_arm_rad = [np.radians(deg) for deg in start_arm_deg]
        start_pose_m_and_rad = start_slider_m + start_arm_rad

        # 2. 分离并转换目标姿态的单位
        end_slider_m = end_pose_m_and_deg[:2]
        end_arm_deg = end_pose_m_and_deg[2:]
        end_arm_rad = [np.radians(deg) for deg in end_arm_deg]
        end_pose_m_and_rad = end_slider_m + end_arm_rad

        # 3. 使用处理好的、单位统一的姿态数据创建执行器
        print(f"启动新的8自由度轨迹: 持续时间 {duration}s")
        executor = JointTrajectoryExecutor(
            start_pose_m_and_rad=start_pose_m_and_rad,
            end_pose_m_and_rad=end_pose_m_and_rad,
            duration=duration
        )
        return executor

    def create_scheduled_trajectory_executor(self, start_pose_m_and_deg, end_pose_m_and_deg, start_time_s, end_time_s):
        """
        [V3.0 NEW] 创建一个完整的、基于调度时间的8自由度轨迹任务执行器。

        此方法接收起始和目标姿态(混合单位)，以及绝对的开始和结束仿真时间，
        然后创建一个 ScheduledTrajectoryExecutor 实例来处理整个运动生命周期。

        Args:
            start_pose_m_and_deg (list of 8 floats):
                8个关节的起始姿态 [滑轨Y(m), 滑轨X(m), 臂1(°)...臂6(°)]。
            end_pose_m_and_deg (list of 8 floats):
                8个关节的目标姿态 [滑轨Y(m), 滑轨X(m), 臂1(°)...臂6(°)]。
            start_time_s (float): 运动开始的仿真时间 (秒)。
            end_time_s (float): 运动结束的仿真时间 (秒)。

        Returns:
            ScheduledTrajectoryExecutor: 一个可以控制该调度式轨迹任务的执行器实例。
        """
        if len(start_pose_m_and_deg) != 8 or len(end_pose_m_and_deg) != 8:
            raise ValueError("起始和目标姿态列表必须包含8个元素。")

        # --- 逻辑复用：单位转换 ---
        # 1. 转换起始姿态
        start_slider_m = start_pose_m_and_deg[:2]
        start_arm_deg = start_pose_m_and_deg[2:]
        start_arm_rad = [np.radians(deg) for deg in start_arm_deg]
        start_pose_m_and_rad = start_slider_m + start_arm_rad

        # 2. 转换目标姿态
        end_slider_m = end_pose_m_and_deg[:2]
        end_arm_deg = end_pose_m_and_deg[2:]
        end_arm_rad = [np.radians(deg) for deg in end_arm_deg]
        end_pose_m_and_rad = end_slider_m + end_arm_rad

        # 3. 使用处理好的、单位统一的数据创建并返回执行器
        print(f"调度新轨迹: 开始于 {start_time_s:.2f}s, 结束于 {end_time_s:.2f}s")
        executor = ScheduledTrajectoryExecutor(
            start_pose_m_and_rad=start_pose_m_and_rad,
            end_pose_m_and_rad=end_pose_m_and_rad,
            start_time_s=start_time_s,
            end_time_s=end_time_s
        )
        return executor

    def create_swing_motion_player(self, slider_approach_pos, slider_hit_pos,
                                   arm_rest_pose_deg, arm_swing_pose_deg,
                                   timing, start_time_s=0.0,
                                   current_slider_pos=[0.0, 0.0]):
        """
        [V4.0 NEW] 创建一个完整的、两阶段的“接近-挥拍”运动序列播放器。

        此方法封装了构建一个复杂动作序列的所有细节：
        1. 阶段一 (Approach): 滑轨从当前位置移动到接近位置，手臂保持静止。
        2. 阶段二 (Swing): 手臂执行挥拍动作，同时滑轨进行微调。

        Args:
            slider_approach_pos (list): [y, x] 滑轨的接近位置 (米)。
            slider_hit_pos (list): [y, x] 滑轨在击球瞬间的最终位置 (米)。
            arm_rest_pose_deg (list): 6个手臂关节的准备姿态 (度)。
            arm_swing_pose_deg (list): 6个手臂关节的挥拍目标姿态 (度)。
            timing (dict): 一个包含时序信息的字典，例如:
                           {'approach_duration': 1.0, 'swing_duration': 0.5}
            start_time_s (float): 整个动作序列开始的绝对仿真时间。
            current_slider_pos (list): [y, x] 滑轨的当前起始位置 (米)。

        Returns:
            MotionSequencePlayer: 一个配置好的、可直接使用的运动序列播放器。
        """
        player = MotionSequencePlayer()

        # --- 1. 计算各阶段的绝对起止时间 ---
        approach_start_time = start_time_s
        approach_end_time = approach_start_time + timing['approach_duration']
        swing_start_time = approach_end_time
        swing_end_time = swing_start_time + timing['swing_duration']

        # --- 2. 定义阶段一 (Approach) 的起止姿态 ---
        phase1_start_pose = current_slider_pos + arm_rest_pose_deg
        phase1_end_pose = slider_approach_pos + arm_rest_pose_deg

        # --- 3. 定义阶段二 (Swing) 的起止姿态 ---
        phase2_start_pose = slider_approach_pos + arm_rest_pose_deg
        phase2_end_pose = slider_hit_pos + arm_swing_pose_deg

        # --- 4. 创建并添加阶段一的执行器 ---
        executor1 = self.create_scheduled_trajectory_executor(
            start_pose_m_and_deg=phase1_start_pose,
            end_pose_m_and_deg=phase1_end_pose,
            start_time_s=approach_start_time,
            end_time_s=approach_end_time
        )
        player.add_motion_phase(executor1)

        # --- 5. 创建并添加阶段二的执行器 ---
        executor2 = self.create_scheduled_trajectory_executor(
            start_pose_m_and_deg=phase2_start_pose,
            end_pose_m_and_deg=phase2_end_pose,
            start_time_s=swing_start_time,
            end_time_s=swing_end_time
        )
        player.add_motion_phase(executor2)

        print(f"Created a 2-phase motion sequence:")
        print(f"  - Phase 0 (Approach): {approach_start_time:.2f}s -> {approach_end_time:.2f}s")
        print(f"  - Phase 1 (Swing):    {swing_start_time:.2f}s -> {swing_end_time:.2f}s")

        return player

    def create_swing_motion_player_v2(self,
                                      slider_approach_pos,
                                      slider_hit_pos,
                                      arm_rest_pose_deg,
                                      arm_swing_pose_deg,
                                      timing,
                                      start_time_s=0.0):
        """
        [V2.1 ROBUST] 创建一个包含“接近-等待-挥拍”三阶段的完整击球动作序列播放器。

        此版本经过加固，可以智能处理 wait_duration 为 0 的情况，
        此时将自动跳过等待阶段，创建一个高效的两阶段动作序列。
        """
        # 1. 从 timing 字典中解析出三个阶段的时长
        t1_approach = timing['approach_duration']
        t3_wait = timing.get('wait_duration', 0.0)  # 使用 .get() 增加兼容性
        t2_swing = timing['swing_duration']

        # 2. 定义关键姿态
        current_joints_rad, _ = self.get_joint_states()
        current_slider_m = current_joints_rad[:2]
        current_arm_deg = [np.degrees(rad) for rad in current_joints_rad[2:]]
        current_pose_deg = current_slider_m + current_arm_deg

        approach_pose_deg = slider_approach_pos + arm_rest_pose_deg
        hit_pose_deg = slider_hit_pos + arm_swing_pose_deg

        # 3. 实例化一个空的运动序列播放器
        player = MotionSequencePlayer()

        # 4. 计算并添加【阶段一：接近 (Approach)】
        approach_start_time = start_time_s
        approach_end_time = approach_start_time + t1_approach

        executor_approach = self.create_scheduled_trajectory_executor(
            start_pose_m_and_deg=current_pose_deg,
            end_pose_m_and_deg=approach_pose_deg,
            start_time_s=approach_start_time,
            end_time_s=approach_end_time
        )
        player.add_motion_phase(executor_approach)
        print(f"  - [Phase 1: Approach] Scheduled from {approach_start_time:.2f}s to {approach_end_time:.2f}s.")

        # ======================================================================
        # [CORE FIX] 智能处理等待阶段
        # ======================================================================
        # 挥拍阶段的开始时间，取决于是否存在等待阶段
        swing_start_time = approach_end_time

        # 使用一个小的阈值(epsilon)来安全地比较浮点数
        if t3_wait > 1e-6:
            # 只有当等待时间 > 0 时，才创建和添加等待阶段
            wait_start_time = approach_end_time
            wait_end_time = wait_start_time + t3_wait

            executor_wait = self.create_scheduled_trajectory_executor(
                start_pose_m_and_deg=approach_pose_deg,
                end_pose_m_and_deg=approach_pose_deg,
                start_time_s=wait_start_time,
                end_time_s=wait_end_time
            )
            player.add_motion_phase(executor_wait)
            print(f"  - [Phase 2: Wait] Scheduled from {wait_start_time:.2f}s to {wait_end_time:.2f}s.")

            # 更新挥拍阶段的开始时间
            swing_start_time = wait_end_time
        else:
            print("  - [Phase 2: Wait] Skipped (duration is zero).")
        # ======================================================================

        # 5. 计算并添加【阶段三：挥拍 (Swing)】
        swing_end_time = swing_start_time + t2_swing

        executor_swing = self.create_scheduled_trajectory_executor(
            start_pose_m_and_deg=approach_pose_deg,
            end_pose_m_and_deg=hit_pose_deg,
            start_time_s=swing_start_time,
            end_time_s=swing_end_time
        )
        player.add_motion_phase(executor_swing)
        print(f"  - [Phase 3: Swing] Scheduled from {swing_start_time:.2f}s to {swing_end_time:.2f}s.")

        return player

    def close(self):
        """
        [MODIFIED] 控制器关闭时，不再负责断开运动学客户端的连接。
        这项工作由主程序在最后统一调用 KinematicsManager.shutdown() 完成。
        """
        print(f"RobotController for robot_id {self.robot_id} is being closed.")
        # 原来的 p.disconnect(self.kinematics_client_id) 行已被移除