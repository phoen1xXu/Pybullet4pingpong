# src/kinematics_manager.py
"""
KinematicsManager (stub)

功能：提供一个独立的 DIRECT 模式 PyBullet 客户端，供 RobotController 用于
FK/IK 的"影子计算"，不干扰主仿真。

本 stub 只满足 RobotController.__init__ 的最小依赖。
如果需要用 calculate_fk_trajectory()，需在使用前手动调用
KinematicsManager.load_shadow_robot(urdf_path, base_position)。
"""
import pybullet as p
import pybullet_data


class KinematicsManager:
    _instance = None

    def __init__(self):
        self.client_id = p.connect(p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(),
                                  physicsClientId=self.client_id)
        p.setGravity(0, 0, 0, physicsClientId=self.client_id)
        self.robot_id = -1  # 未加载 shadow robot
        print(f"[KinematicsManager] Initialized DIRECT client {self.client_id}")

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def load_shadow_robot(cls, urdf_path, base_position=(0, 0, 0), use_fixed_base=True):
        """如果需要 FK 轨迹可视化，用这个方法加载 shadow robot。"""
        inst = cls.get_instance()
        inst.robot_id = p.loadURDF(
            urdf_path,
            basePosition=list(base_position),
            useFixedBase=use_fixed_base,
            physicsClientId=inst.client_id
        )
        print(f"[KinematicsManager] Loaded shadow robot id={inst.robot_id}")
        return inst.robot_id

    @classmethod
    def shutdown(cls):
        if cls._instance is not None:
            try:
                p.disconnect(cls._instance.client_id)
            except p.error:
                pass
            cls._instance = None
            print("[KinematicsManager] Shutdown")
