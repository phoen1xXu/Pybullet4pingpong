# src/v2/rewards.py
"""奖励管理器(忠实论文 Table V, SPEC §5; 组件和最大 4.0 = 1+1+0.4+0.3+0.3+1)。

结算规则(与 configs/rewards_return.yaml 对齐):
- 事件型: hit_ball 在状态机进入 P1_PADDLE 的触发步结算 +1(一次性);
  land_ball 进入 P2_TABLE 时 +1(含先 NET 后落台的序列)——评估口径 2.0 只取这两项;
- 限值型: velocity/acc/jerk/angle 在 done 步按 `min(cap, 1 - frac)` 结算,
  frac = 超限(关节×步)数 / (关节数 × 步数), cap = yaml 权重(0.4/0.3/0.3/1.0);
- 失败型: bad_collision 触发步计 -1(env 层面置 done); base_rotate_backwards /
  paddle_height 每步 -1 累计。
"""
import numpy as np
import yaml

from src.v2.clock import DT_STEP    # 缺省时基(env 会按实例 hz 传入 dt_step)
_LIMIT_KEYS = ('velocity', 'acceleration', 'jerk', 'angle')
_LIMIT_COMPONENT = {'velocity': 'velocity_penalty', 'acceleration': 'acceleration_penalty',
                    'jerk': 'jerk_penalty', 'angle': 'joint_angle_penalty'}
# 评估口径满分: 只计 hit_ball(+1) + land_ball(+1)(SPEC §1, 排除限值结算/负项)
MAX_EVENT = 2.0


class RewardManager:
    def __init__(self, cfg_path, joint_vel_limits, joint_ranges=None, dt_step=DT_STEP,
                 n_joints=8):
        with open(cfg_path, encoding='utf-8') as f:
            cfg = yaml.safe_load(f)
        self.dt_step = dt_step      # acc/jerk 差分时基 = env 的 1/hz(实例级, 防降/升频漂移)
        self.weights = cfg['components']
        self.limits = {k: np.asarray(v, dtype=float) for k, v in cfg['limits'].items()}
        self.angle_buffer = cfg['angle_buffer']
        self.base_threshold = cfg['base_threshold']
        self.paddle_height_z = cfg['paddle_height_z']
        self.mj_weight = self.weights.get('multi_joint_penalty', 0.0)
        self.mj_free = int(cfg.get('multi_joint', {}).get('free_joints', 3))
        self.orientation_w = self.weights.get('paddle_orientation_penalty', 0.0)
        self.cone_cos = float(cfg.get('paddle_orientation', {}).get('cone_cos', 0.7071))
        self.joint_vel_limits = np.asarray(joint_vel_limits, dtype=float)
        self.ranges = [(None, None)] * n_joints if joint_ranges is None else joint_ranges
        assert len(self.ranges) == n_joints
        self.reset()

    # ---------- episode 生命周期 ----------
    def reset(self):
        self.n_steps = 0
        self._hit = self._land = False
        self._viol = {k: 0 for k in _LIMIT_KEYS}
        self._prev_v = None
        self._prev_a = None
        self.totals = {k: 0.0 for k in self.weights}

    def step(self, entered_states=(), joint_pos=None, joint_vel=None,
             base_pos=0.0, paddle_z=None, paddle_n_y=None, collided=False, done=False):
        """返回本步奖励增量; 限值型在 done 步由 finish_episode 一次性结算。"""
        r = 0.0
        entered = set(entered_states)
        # 事件型(上升沿, 一次性)
        if not self._hit and 'P1_PADDLE' in entered:
            self._hit = True
            self.totals['hit_ball'] += self.weights['hit_ball']
            r += self.weights['hit_ball']
        if not self._land and 'P2_TABLE' in entered:
            self._land = True
            self.totals['land_ball'] += self.weights['land_ball']
            r += self.weights['land_ball']
        # 失败型(每步)
        if base_pos < self.base_threshold:
            self.totals['base_rotate_backwards'] += self.weights['base_rotate_backwards']
            r += self.weights['base_rotate_backwards']
        if paddle_z is not None and paddle_z < self.paddle_height_z:
            self.totals['paddle_height'] += self.weights['paddle_height']
            r += self.weights['paddle_height']
        # 拍面朝向: 黑胶朝外法向 n_y < cone_cos(与 +y 夹角 >45°)按线性缺口罚,
        # 越偏越重、边界连续(见 configs/rewards_return.yaml 的 paddle_orientation 块)
        if self.orientation_w and paddle_n_y is not None:
            pen = -self.orientation_w * max(0.0, self.cone_cos - float(paddle_n_y))
            self.totals['paddle_orientation_penalty'] += pen
            r += pen
        if collided:
            self.totals['bad_collision'] += self.weights['bad_collision']
            r += self.weights['bad_collision']
        # 多关节协同乱动惩罚: 归一化速度 u=|v|/lim 降序, 免罚前 mj_free 个,
        # 剩余第 mj_free+1..8 名的 u 求和 ×权重(只税"第 4 个及以上同时活跃"的关节)
        if self.mj_weight and joint_vel is not None:
            u = np.sort(np.abs(np.asarray(joint_vel, dtype=float)) / self.joint_vel_limits)[::-1]
            pen = -self.mj_weight * float(u[self.mj_free:].sum())   # 惩罚恒负, 与 totals 记账符号一致
            self.totals['multi_joint_penalty'] += pen
            r += pen
        # 限值占比计数(acc/jerk 依赖历史差分; 首步无历史, 跳过)
        if joint_vel is not None and len(joint_vel) == len(self.joint_vel_limits):
            self._count_limits(joint_pos, joint_vel)
        self.n_steps += 1
        return r

    def event_spikes(self):
        """本集至今的纯事件奖励累计:hit_ball/land_ball 各自上升沿 +1, 上限 MAX_EVENT。

        与 step 返回的 r 区分:r 含限值结算/失败项, 事件口径只取这两个 spike。
        env 每步把它写入 info['event_reward'], rollout 取终步值即得整集事件分。
        """
        return (self.weights['hit_ball'] if self._hit else 0.0) \
             + (self.weights['land_ball'] if self._land else 0.0)

    def finish_episode(self):
        """done 步调用: 限值型按 `min(cap, 1-frac)` 一次性结算, 返回结算增量(供 env 计入该步奖励)。"""
        delta = 0.0
        den = len(self.joint_vel_limits) * max(self.n_steps, 1)
        for key in _LIMIT_KEYS:
            comp = _LIMIT_COMPONENT[key]
            settlement = min(self.weights[comp], max(0.0, 1.0 - self._viol[key] / den))
            self.totals[comp] += settlement
            delta += settlement
        return delta

    @property
    def episode_total(self):
        return sum(self.totals.values())

    # ---------- 内部 ----------
    def _count_limits(self, joint_pos, joint_vel):
        v = np.abs(np.asarray(joint_vel, dtype=float))
        self._viol['velocity'] += int((v > self.joint_vel_limits).sum())
        if self._prev_v is not None:
            a = np.abs(v - self._prev_v) / self.dt_step
            self._viol['acceleration'] += int((a > self.limits['acceleration']).sum())
            if self._prev_a is not None:
                self._viol['jerk'] += int((np.abs(a - self._prev_a) / self.dt_step
                                          > self.limits['jerk']).sum())
            self._prev_a = a
        if joint_pos is not None:
            p = np.asarray(joint_pos, dtype=float)
            for i, (lo, hi) in enumerate(self.ranges):
                if lo is None or hi is None:
                    continue
                if p[i] < lo + self.angle_buffer or p[i] > hi - self.angle_buffer:
                    self._viol['angle'] += 1
        self._prev_v = v