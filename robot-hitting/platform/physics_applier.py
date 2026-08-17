# platform/physics_applier.py
import pybullet as p
from src.config import PhysicsConstants

class PhysicsApplier:
    """UI 上的参数改完后调 apply()，把新值刷到当前场景。"""
    def __init__(self, env):
        self.env = env
        self.cid = env.physics_client_id

    def apply(self, params):
        # 重力
        p.setGravity(0, 0, -params['gravity'], physicsClientId=self.cid)

        # 球的动力学
        if self.env.ball_id is not None:
            p.changeDynamics(
                self.env.ball_id, -1,
                restitution=params['ball_restitution'],
                lateralFriction=params['ball_friction'],
                physicsClientId=self.cid,
            )
        # 桌面：遍历桌子所有 link
        n = p.getNumJoints(self.env.table_id, physicsClientId=self.cid)
        for i in range(-1, n):
            info = p.getJointInfo(self.env.table_id, i, physicsClientId=self.cid) if i >= 0 else None
            link_name = info[12].decode() if info else ''
            if 'net_link' in link_name:
                continue  # 网单独设
            p.changeDynamics(self.env.table_id, i,
                             restitution=params['table_restitution'],
                             lateralFriction=params['table_friction'],
                             physicsClientId=self.cid)

        # 空气阻力：直接改 PhysicsConstants 类属性，PingPongServer 每步读
        PhysicsConstants.AIR_DENSITY = params['air_density']
        PhysicsConstants.DRAG_COEFFICIENT = params['drag_coef']
        PhysicsConstants.MAGNUS_COEFFICIENT = params['magnus_coef']
