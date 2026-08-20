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
