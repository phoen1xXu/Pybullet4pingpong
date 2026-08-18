# scripts/validate_physics.py（改进版）
"""
验证 TrajectoryCalculator 和 PyBullet 仿真的一致性。
运行方式：python -m scripts.validate_physics
"""
import numpy as np
import pybullet as p
import pybullet_data
from src.config import TABLE_GEOMETRY
from src.scene_setup import TableLoader, PingPongServer
from src.trajectory_calculator import TrajectoryCalculator


def validate():
    # 1. 连接 PyBullet
    client = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)             # [改] 统一为 9.81，和 calculator 保持一致
    p.setTimeStep(1. / 120.)
    p.loadURDF("plane.urdf")

    table_loader = TableLoader(client)
    table_loader.load()
    server = PingPongServer(client)
    server.setup_ball_shapes()

    calculator = TrajectoryCalculator()
    ball_radius = server.constants.BALL_RADIUS
    table_z = TABLE_GEOMETRY.height
    # 桌面范围（用来判断落点是否真的在桌子上）
    x_bounds = (-TABLE_GEOMETRY.width / 2, TABLE_GEOMETRY.width / 2)
    y_bounds = (-TABLE_GEOMETRY.length / 2, TABLE_GEOMETRY.length / 2)

    test_cases = [
        ([0.0, 1.2, 1.0], [0.0, -4.0, 2.0]),
        ([0.5, 1.2, 1.0], [-0.3, -5.0, 2.5]),
        ([-0.5, 1.2, 1.1], [0.4, -4.5, 3.0]),
        ([0.0, 1.5, 0.9], [0.0, -6.0, 1.5]),
        ([0.3, 1.0, 1.2], [-0.2, -3.5, 2.0]),
    ]

    for i, (start, vel) in enumerate(test_cases):
        # ---------- 预测 ----------
        trajectory, analysis = calculator.calculate_trajectory_with_analysis_rk4(
            start_pos=start, initial_vel=vel, table_z=table_z,
            dt=1. / 120., max_duration=3.0
        )
        predicted_landing = analysis.get('first_landing_point')

        # ---------- 实际仿真：几何检测 + 插值 ----------
        ball_id = server.serve(start, vel)

        info = p.getDynamicsInfo(ball_id, -1, physicsClientId=client)
        print(f"  mass={info[0]}, linearDamping={info[6]}, angularDamping={info[7]}")

        actual_landing = None
        # 球底部第一次穿越 table_z（等价于球心 z 穿越 table_z + radius）
        target_center_z = table_z + ball_radius
        prev_pos = np.array(start, dtype=np.float64)

        for step_i in range(360):  # 3 秒
            server.update_aerodynamics()
            p.stepSimulation()
            if step_i % 30 == 0:  # 每 0.25s 打印一次
                pos, _ = p.getBasePositionAndOrientation(ball_id, physicsClientId=client)
                vel, _ = p.getBaseVelocity(ball_id, physicsClientId=client)
                print(f"    t={ step_i / 120:.3f}s  z={pos[2]:.4f}  vz={vel[2]:+.4f}  vy={vel[1]:+.4f}")
            curr_pos = np.array(
                p.getBasePositionAndOrientation(ball_id, physicsClientId=client)[0],
                dtype=np.float64
            )

            # 从上向下穿越桌面高度那一帧
            if prev_pos[2] > target_center_z >= curr_pos[2]:
                t = (target_center_z - prev_pos[2]) / (curr_pos[2] - prev_pos[2])
                landing_xy = prev_pos[:2] + t * (curr_pos[:2] - prev_pos[:2])
                actual_landing = [landing_xy[0], landing_xy[1], table_z]
                break

            prev_pos = curr_pos

        server.remove_ball(ball_id)

        # ---------- 对比 ----------
        if predicted_landing and actual_landing:
            err = np.linalg.norm(
                np.array(predicted_landing[:2]) - np.array(actual_landing[:2])
            )
            # 顺便标注一下是否真的落在桌子上（信息用途）
            on_table = (x_bounds[0] <= actual_landing[0] <= x_bounds[1] and
                        y_bounds[0] <= actual_landing[1] <= y_bounds[1])
            tag = "[桌上]" if on_table else "[桌外]"
            print(f"Case {i+1} {tag}: 预测=[{predicted_landing[0]:+.3f}, {predicted_landing[1]:+.3f}], "
                  f"实际=[{actual_landing[0]:+.3f}, {actual_landing[1]:+.3f}], "
                  f"误差={err*100:.2f}cm")
        else:
            print(f"Case {i+1}: 预测={predicted_landing}, 实际={actual_landing}")

    p.disconnect()


if __name__ == "__main__":
    validate()
