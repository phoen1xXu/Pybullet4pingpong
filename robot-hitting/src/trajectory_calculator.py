# src/trajectory_calculator.py
import numpy as np
import math
import pybullet as p
from src.config import PhysicsConstants

# 轨迹积分默认步长(所有积分器/分析共用;环境侧按仿真步长显式传入 dt 覆盖)
DEFAULT_DT = 0.05


class TrajectoryCalculator:
    """
    纯数学的乒乓球轨迹计算器
    不依赖PyBullet物理引擎，使用数值积分方法计算球的飞行轨迹
    """

    def __init__(self, constants=None):
        """
        初始化轨迹计算器

        Args:
            constants: PhysicsConstants对象，包含所有物理参数
        """
        if constants is None:
            constants = PhysicsConstants()

        self.constants = constants

        # 物理常量一律在调用时从 self.constants 读取,不做 __init__ 快照——
        # 否则常量被修改时仿真端(同样运行时读取)与预测器会静默漂移。
        self.g = -9.81  # 重力加速度 (m/s²)

    def _calculate_air_resistance(self, velocity):
        """
        计算给定速度下的空气阻力向量

        Args:
            velocity: numpy数组，当前速度向量 [vx, vy, vz]

        Returns:
            drag_force: numpy数组，空气阻力向量
        """
        # 计算速度大小
        speed = np.linalg.norm(velocity)

        # 如果速度接近零，返回零向量
        if speed < 1e-6:
            return np.array([0.0, 0.0, 0.0])

        # 计算球的横截面积
        cross_section_area = math.pi * self.constants.BALL_RADIUS ** 2

        # 计算阻力大小: F = 0.5 * ρ * Cd * A * v²
        drag_magnitude = (0.5 * self.constants.AIR_DENSITY *
                          self.constants.DRAG_COEFFICIENT *
                          cross_section_area *
                          speed ** 2)

        # 计算阻力向量（与速度方向相反）
        drag_force = -drag_magnitude * (velocity / speed)

        return drag_force

    def analyze_trajectory(self, trajectory, first_landing_point, bounce_count, dt=DEFAULT_DT):
        """
        分析轨迹的统计信息

        Args:
            trajectory: 轨迹点列表
            first_landing_point: 列表，第一落点坐标 [x, y, z]，如果未击中球桌则为None
            bounce_count: 整数，总弹跳次数
            dt: 时间步长，统一使用 DEFAULT_DT

        Returns:
            analysis: 包含分析结果的字典
        """
        if not trajectory:
            return {}

        trajectory_array = np.array(trajectory)

        # 计算轨迹长度
        total_distance = 0.0
        for i in range(1, len(trajectory)):
            segment = np.array(trajectory[i]) - np.array(trajectory[i - 1])
            total_distance += np.linalg.norm(segment)

        # 找到最高点
        z_coords = trajectory_array[:, 2]
        max_height = np.max(z_coords)
        max_height_index = np.argmax(z_coords)

        # 计算飞行时间（使用统一的dt参数）
        flight_time = (len(trajectory) - 1) * dt

        # 计算落地位置
        landing_pos = trajectory[-1]

        # 计算平均速度
        if flight_time > 0:
            avg_speed = total_distance / flight_time
        else:
            avg_speed = 0.0

        analysis = {
            'total_points': len(trajectory),
            'total_distance': total_distance,
            'max_height': max_height,
            'max_height_position': trajectory[max_height_index],
            'flight_time': flight_time,
            'landing_position': landing_pos,
            'start_position': trajectory[0],
            'average_speed': avg_speed,
            'bounce_count': bounce_count,
            'first_landing_point': first_landing_point
        }

        return analysis

    @staticmethod
    def calculate_distance_to_trajectory(point, trajectory):
        """
        计算一个点到轨迹线的最短距离

        Args:
            point: 列表或元组，目标点坐标 [x, y, z]
            trajectory: 列表，轨迹点列表 [[x1,y1,z1], [x2,y2,z2], ...]

        Returns:
            distance: 浮点数，点到轨迹的最短距离。如果轨迹无效，返回无穷大
        """
        # 输入验证：检查轨迹是否至少包含两个点
        if len(trajectory) < 2:
            return float('inf')

        # 将点转换为numpy数组以便进行向量运算
        point = np.array(point, dtype=np.float64)

        # 初始化最小距离的平方（使用平方避免开方运算，提高效率）
        min_distance_sq = float('inf')

        # 遍历轨迹中的所有线段
        for i in range(len(trajectory) - 1):
            A = np.array(trajectory[i], dtype=np.float64)
            B = np.array(trajectory[i + 1], dtype=np.float64)

            # 定义向量 v (从A到B) 和 w (从A到P)
            v = B - A
            w = point - A

            # 计算投影长度的比例 t
            v_dot_v = np.dot(v, v)
            if v_dot_v == 0:  # A和B是同一个点，线段长度为0
                # 此时距离就是点P到点A的距离
                dist_sq = np.dot(w, w)
            else:
                t = np.dot(w, v) / v_dot_v
                # 限制 t 在 [0, 1] 范围内，找到线段上最近的点
                t = max(0, min(1, t))
                # 计算最近点 Q
                closest_point_on_segment = A + t * v
                # 计算P到Q的距离的平方
                dist_sq = np.sum((point - closest_point_on_segment) ** 2)

            # 更新最小距离的平方
            if dist_sq < min_distance_sq:
                min_distance_sq = dist_sq

        # 返回最终结果（对最小距离的平方开方）
        return np.sqrt(min_distance_sq)

    def _get_acceleration(self, velocity, angular_velocity=None):
        """
        计算给定速度下的加速度向量（含 Magnus 力）
        """
        # 重力
        force_gravity = np.array([0.0, 0.0, self.constants.BALL_MASS * self.g])

        # 空气阻力
        force_drag = self._calculate_air_resistance(velocity)

        # Magnus 力（若提供角速度）
        if angular_velocity is not None and self.constants.MAGNUS_COEFFICIENT > 0.0:
            force_magnus = self.constants.MAGNUS_COEFFICIENT * np.cross(angular_velocity, velocity)
        else:
            force_magnus = np.zeros(3)

        total_force = force_gravity + force_drag + force_magnus
        acceleration = total_force / self.constants.BALL_MASS
        return acceleration

    def calculate_trajectory_rk4(self, start_pos, initial_vel, table_z,
                                 max_duration=3.0, dt=DEFAULT_DT, max_bounces=1,
                                 initial_ang_vel=None):
        """
        使用RK4积分方法计算轨迹，支持 Magnus 力（当提供 initial_ang_vel 时）。
        """
        current_pos = np.array(start_pos, dtype=np.float64)
        current_vel = np.array(initial_vel, dtype=np.float64)
        # 角速度：假设整段飞行中近似恒定（不建模 spin 衰减）
        omega = np.array(initial_ang_vel, dtype=np.float64) if initial_ang_vel is not None else None

        trajectory = [current_pos.tolist()]
        first_landing_point = None
        bounce_count = 0

        num_steps = int(max_duration / dt)

        for step in range(num_steps):
            k1_vel = self._get_acceleration(current_vel, omega)
            k1_pos = current_vel

            k2_vel = self._get_acceleration(current_vel + 0.5 * dt * k1_vel, omega)
            k2_pos = current_vel + 0.5 * dt * k1_vel

            k3_vel = self._get_acceleration(current_vel + 0.5 * dt * k2_vel, omega)
            k3_pos = current_vel + 0.5 * dt * k2_vel

            k4_vel = self._get_acceleration(current_vel + dt * k3_vel, omega)
            k4_pos = current_vel + dt * k3_vel

            next_vel = current_vel + (dt / 6.0) * (k1_vel + 2 * k2_vel + 2 * k3_vel + k4_vel)
            next_pos = current_pos + (dt / 6.0) * (k1_pos + 2 * k2_pos + 2 * k3_pos + k4_pos)

            ball_bottom_current = current_pos[2] - self.constants.BALL_RADIUS
            ball_bottom_next = next_pos[2] - self.constants.BALL_RADIUS

            if (ball_bottom_next <= table_z and ball_bottom_current > table_z):
                bounce_count += 1

                t = (table_z - ball_bottom_current) / (ball_bottom_next - ball_bottom_current)
                impact_center_pos = current_pos + t * (next_pos - current_pos)

                if first_landing_point is None:
                    first_landing_point = impact_center_pos.tolist()
                    first_landing_point[2] = table_z

                current_vel = np.asarray(next_vel, dtype=np.float64).copy()
                # 法向：恢复系数
                current_vel[2] = -float(current_vel[2]) * float(self.constants.TABLE_RESTITUTION)
                # 切向：经验保留系数（模拟 PyBullet 接触摩擦造成的水平速度损失）
                tangential_retention = self.constants.TABLE_TANGENTIAL_RETENTION
                current_vel[0] *= tangential_retention
                current_vel[1] *= tangential_retention
                current_pos = np.asarray(impact_center_pos, dtype=np.float64)

                if bounce_count > max_bounces:
                    break
            else:
                current_pos = next_pos
                current_vel = next_vel

            trajectory.append(current_pos.tolist())

            if current_pos[2] < -1.0:
                break

        return trajectory, first_landing_point, bounce_count

    def calculate_trajectory_with_analysis_rk4(self, start_pos, initial_vel, table_z,
                                               max_duration=3.0, dt=DEFAULT_DT, max_bounces=1,
                                               initial_ang_vel=None):
        """
        使用RK4积分方法计算轨迹并同时返回分析结果
        """
        trajectory, first_landing_point, bounce_count = self.calculate_trajectory_rk4(
            start_pos, initial_vel, table_z, max_duration, dt, max_bounces,
            initial_ang_vel=initial_ang_vel
        )
        analysis = self.analyze_trajectory(trajectory, first_landing_point, bounce_count, dt)
        return trajectory, analysis

    @staticmethod
    def _shortest_distance_sq_between_segments(p1, p2, q1, q2):
        """
        [内部辅助] 计算两个3D线段之间最短距离的平方。
        这是一个经过优化的几何算法，避免在循环中开方。

        Args:
            p1, p2: 第一个线段的端点 (numpy arrays)。
            q1, q2: 第二个线段的端点 (numpy arrays)。

        Returns:
            float: 最短距离的平方。
        """
        u = p2 - p1
        v = q2 - q1
        w = p1 - q1

        a = np.dot(u, u)
        b = np.dot(u, v)
        c = np.dot(v, v)
        d = np.dot(u, w)
        e = np.dot(v, w)

        D = a * c - b * b
        s_c, t_c = D, D

        # 计算参数 s (在线段p1-p2上) 和 t (在线段q1-q2上)
        if D < 1e-7:  # 线段几乎平行
            s_n, t_n = 0.0, e
            s_d, t_d = 1.0, c
        else:  # 常规情况
            # [FIX] 在此为 s_d 和 t_d 提供默认值
            s_d, t_d = D, D
            s_n, t_n = (b * e - c * d), (a * e - b * d)

            # 如果 s 的最优解在 [0,1] 之外，则将其钳位
            if s_n < 0.0:
                s_n, t_n, t_d = 0.0, e, c
            elif s_n > s_c:
                s_n, t_n, t_d = s_c, e + b, c

        # 如果 t 的最优解在 [0,1] 之外，则将其钳位
        if t_n < 0.0:
            t_n = 0.0
            if -d < 0.0:
                s_n = 0.0
            elif -d > a:
                s_n = s_c
            else:
                s_n = -d
                s_c = a
        elif t_n > t_d:
            t_n = t_d
            if (-d + b) < 0.0:
                s_n = 0.0
            elif (-d + b) > a:
                s_n = s_c
            else:
                s_n = -d + b
                s_c = a

        s = 0.0 if abs(s_n) < 1e-7 else s_n / s_c
        t = 0.0 if abs(t_n) < 1e-7 else t_n / t_d

        diff_vec = w + (s * u) - (t * v)
        return np.dot(diff_vec, diff_vec)

    @staticmethod
    def calculate_shortest_distance_between_trajectories(trajectory1, trajectory2):
        """
        计算两条轨迹（由点列表定义）之间的最短空间距离。

        这个方法对于计算预测的球轨迹和预测的挥拍轨迹之间的接近程度非常有用，
        是强化学习奖励函数设计的关键工具。

        Args:
            trajectory1 (list of lists/tuples): 第一条轨迹的点列表 [[x,y,z], ...]。
            trajectory2 (list of lists/tuples): 第二条轨迹的点列表 [[x,y,z], ...]。

        Returns:
            float: 两条轨迹之间的最短欧氏距离。如果任一轨迹无效，则返回无穷大。
        """
        if not trajectory1 or not trajectory2 or len(trajectory1) < 2 or len(trajectory2) < 2:
            return float('inf')

        min_dist_sq = float('inf')

        # 遍历第一条轨迹的所有线段
        for i in range(len(trajectory1) - 1):
            p1 = np.array(trajectory1[i])
            p2 = np.array(trajectory1[i + 1])

            # 遍历第二条轨迹的所有线段
            for j in range(len(trajectory2) - 1):
                q1 = np.array(trajectory2[j])
                q2 = np.array(trajectory2[j + 1])

                dist_sq = TrajectoryCalculator._shortest_distance_sq_between_segments(p1, p2, q1, q2)

                if dist_sq < min_dist_sq:
                    min_dist_sq = dist_sq

        return np.sqrt(min_dist_sq)

    @staticmethod
    def calculate_trajectory_alignment_error(paddle_trajectory, ball_trajectory):
        """
        计算挥拍轨迹(paddle_trajectory)相对于球轨迹(ball_trajectory)的对齐误差。

        该方法遍历挥拍轨迹上的每一个点，计算其到球轨迹的最短距离。
        然后找出这些距离中的最大值和最小值，并返回它们的平均值。
        这个值可以被看作是挥拍轨迹在整体上偏离球轨迹的程度。

        Args:
            paddle_trajectory (list of lists/tuples): 挥拍轨迹的点列表 [[x,y,z], ...]。
            ball_trajectory (list of lists/tuples): 球轨迹的点列表 [[x,y,z], ...]。

        Returns:
            float: 对齐误差值。如果任一轨迹无效，则返回无穷大。
        """
        if not paddle_trajectory or not ball_trajectory or len(ball_trajectory) < 2:
            return float('inf')

        # 存储挥拍轨迹上每个点到球轨迹的最短距离
        distances = []

        # 遍历挥拍轨迹上的每一个点
        for paddle_point in paddle_trajectory:
            # 调用现有的、高效的“点到轨迹距离”计算方法
            dist = TrajectoryCalculator.calculate_distance_to_trajectory(
                point=paddle_point,
                trajectory=ball_trajectory
            )
            distances.append(dist)

        # 如果没有计算出任何有效距离，返回无穷大
        if not distances:
            return float('inf')

        # 找出这些距离中的最小值和最大值
        min_dist = min(distances)
        max_dist = max(distances)

        # 返回最小值和最大值的平均值作为最终的“对齐误差”
        alignment_error = (min_dist + max_dist) / 2.0

        return alignment_error

    @staticmethod
    def calculate_vector_alignment_sine(paddle_start, paddle_end, ball_start, ball_end, use_xy_plane=False):
        """
        计算两条由起点和终点定义的向量之间的夹角正弦值。
        新增 use_xy_plane 参数，用于仅在XY平面上评估对齐度。

        Args:
            paddle_start (list/tuple/np.ndarray): 挥拍轨迹的起始点 [x,y,z]。
            paddle_end (list/tuple/np.ndarray): 挥拍轨迹的终点 [x,y,z]。
            ball_start (list/tuple/np.ndarray): 球轨迹的起始点 [x,y,z]。
            ball_end (list/tuple/np.ndarray): 球轨迹的终点 [x,y,z]。
            use_xy_plane (bool): 如果为 True，则在计算前将所有点的z坐标置为0，
                                 从而只评估XY平面上的方向对齐度。

        Returns:
            float: 两个向量夹角的正弦值（范围在0到1之间）。
        """
        # 1. 将输入点转换为numpy数组
        p_start = np.array(paddle_start, dtype=np.float64)
        p_end = np.array(paddle_end, dtype=np.float64)
        b_start = np.array(ball_start, dtype=np.float64)
        b_end = np.array(ball_end, dtype=np.float64)

        # 2. 根据参数决定是否在XY平面上进行计算
        if use_xy_plane:
            p_start[2] = 0.0
            p_end[2] = 0.0
            b_start[2] = 0.0
            b_end[2] = 0.0

        # 3. 创建方向向量
        v_paddle = p_end - p_start
        v_ball = b_end - b_start

        # 4. 计算向量的模（长度）
        norm_paddle = np.linalg.norm(v_paddle)
        norm_ball = np.linalg.norm(v_ball)

        # 5. 处理零向量的边界情况
        if norm_paddle < 1e-6 or norm_ball < 1e-6:
            return 1.0

        # 6. 计算单位向量
        v_paddle_unit = v_paddle / norm_paddle
        v_ball_unit = v_ball / norm_ball

        # 7. 利用向量叉乘计算夹角正弦值
        cross_product_magnitude = np.linalg.norm(np.cross(v_paddle_unit, v_ball_unit))

        return cross_product_magnitude