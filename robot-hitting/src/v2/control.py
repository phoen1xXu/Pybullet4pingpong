# src/v2/control.py — 关节速度控制基础层
"""软限位速度过滤(基础控制层, 不在 env 内做开关; env 与手控统一走本层下发)。

机制(需求): 关节已进入其物理限位的邻近缓冲带, 且当前目标速度方向仍**将该关节推向
限位(同向)** 时, 在真正下发的目标速度上把该轴速度压至 0 —— 避免撞上硬限位。
硬限位冲击会经串联臂动力学耦合放大成末端抖动(实测 joint5 撞上限后 joint7 位置
std 暴增至 0.22; 本层在源头拦截同向驱动即可消除)。反向(远离限位)指令不受影响,
关节仍可从限位处拉回。

开关在**本层**(构造参数 enabled, 默认 True), 不由 env/调用方透传。
"""
import numpy as np


class SoftLimitVelocity:
    """按关节物理限位过滤速度指令: 同向+进缓冲带 → 该轴置零。"""

    def __init__(self, limits, buffer_frac=0.05, enabled=True):
        # limits: 每关节 (lo, hi) 物理限位(rad 或 m), 顺序与关节一致
        self.limits = [tuple(float(x) for x in lim) for lim in limits]
        self.buffer_frac = float(buffer_frac)
        self.enabled = bool(enabled)

    def filter(self, target_vel, joint_pos):
        """返回下发的目标速度。target_vel/joint_pos 为物理量(rad/s 或 m/s)。

        仅当 enabled 且关节进入限位缓冲带且速度同向推向限位时置零该轴。
        """
        out = np.asarray(target_vel, dtype=float).copy()
        if not self.enabled:
            return out
        if out.ndim != 1 or len(out) != len(self.limits):
            raise ValueError('target_vel 长度须与 limits 一致')
        for i, (lo, hi) in enumerate(self.limits):
            buf = self.buffer_frac * (hi - lo)
            q = float(joint_pos[i])
            v = float(out[i])
            if v > 0 and q >= hi - buf:      # 推向上限
                out[i] = 0.0
            elif v < 0 and q <= lo + buf:    # 推向下限
                out[i] = 0.0
        return out


class GravityCompensatedServo:
    """重力补偿 + 速度闭环驱动(实测 pybullet 语义下唯一正确的组合形态)。

    根因: 纯 VELOCITY_CONTROL 零动作时臂重力下坠(马达 PID 在目标 0 时静态
    平衡力矩不足, 实测末端 j4-j7 0.8s 下坠 0.024-0.035 rad); 而纯 TORQUE_CONTROL
    不切断 VELOCITY 马达, 会被 URDF effort 上限的默认马达(target=0)钉住关节
    (实测下发的 tau[6]=86 N·m 乃至 ~600 N·m 都纹丝不动), 且纯扭矩速度闭环
    (kp*(vt-v) 无阻尼)会发散(实测 v 冲至 ±100)。见 tools/_tmp_decisive_test.py。

    机制(每子步, 两路命令叠加): vc 马达(target=软限位过滤后的目标速度,
    F=URDF effort 上限)负责速度闭环 + calculateInverseDynamics(q, v, 0)
    重力补偿扭矩负责抵消重力/科氏。零速度目标时 hold 抵消重力 → 姿态保持
    不坠; 非零目标时马达精准跟速(vc 基线同款表现)。保速度动作语义不变。

    与 SoftLimitVelocity 协同: 目标速度先经软限位过滤(推向限位置零), 再由本伺服执行。
    """

    def __init__(self, pb, body, joints, joint_force, enabled=True):
        self.pb = pb
        self.body = body
        self.joints = list(joints)
        self.force = np.asarray(joint_force, dtype=float)
        self.enabled = bool(enabled)

    def step_control(self, q, v, v_target, cid):
        """一次下发控制; q/v/v_target 为物理量(长度=关节数)。返回所用扭矩(调试用)。

        enabled=False 时退化为纯 VELOCITY_CONTROL(仅软限位由调用方处理)。
        """
        v_target = np.asarray(v_target, dtype=float)
        if not self.enabled or self.joints is None:
            self.pb.setJointMotorControlArray(
                self.body, self.joints, self.pb.VELOCITY_CONTROL,
                targetVelocities=np.clip(v_target, -1e9, 1e9).tolist(),
                forces=self.force.tolist(), physicsClientId=cid)
            return None
        q = np.asarray(q, dtype=float)
        v = np.asarray(v, dtype=float)
        self.pb.setJointMotorControlArray(
            self.body, self.joints, self.pb.VELOCITY_CONTROL,
            targetVelocities=np.clip(v_target, -1e9, 1e9).tolist(),
            forces=self.force.tolist(), physicsClientId=cid)
        tau_hold = self.pb.calculateInverseDynamics(
            self.body, q.tolist(), v.tolist(), [0.0] * len(self.joints),
            physicsClientId=cid)
        tau = np.clip(np.asarray(tau_hold, dtype=float), -self.force, self.force)
        self.pb.setJointMotorControlArray(self.body, self.joints, self.pb.TORQUE_CONTROL,
                                          forces=tau.tolist(), physicsClientId=cid)
        return tau

