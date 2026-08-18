# src/v2/latency.py
"""延迟采样 + 插值缓冲(SPEC §6.1, REF Table I ABB 行)。

三组件: ball / robot_obs / robot_action。每 episode 开始高斯采样一次、整集固定。
- 观测延迟: 每步结算真值帧入历史缓冲, 读回 t-τ 处两帧线性插值(预热期 clamp 首帧);
- 动作延迟: env.step 按到期时刻(τ_action 后)排队, 物理子步循环到期下发(队列中多条
  取最新一条)。
"""
from collections import deque

import numpy as np
import yaml

OBS_HISTORY = 64          # τ_max≈65ms → ~7 帧; 64 帧余量充足(200 步 ep 全量可存)


class DelayService:
    def __init__(self, cfg_path, enabled=True):
        with open(cfg_path, encoding='utf-8') as f:
            cfg = yaml.safe_load(f)['components']
        self.tau_stats = {k: (cfg[k]['mean'], cfg[k]['std']) for k in cfg}
        self.enabled = enabled
        self._obs_hist = deque(maxlen=OBS_HISTORY)
        self._action_queue = deque()
        self.resample()

    def resample(self):
        """episode 开始: 重新采样 τ(高斯, clamp ≥0)并清空帧/动作缓冲。"""
        self._obs_hist.clear()
        self._action_queue.clear()
        self.tau = {}
        for k, (mu, sigma) in self.tau_stats.items():
            v = np.random.normal(mu, sigma) if self.enabled else 0.0
            self.tau[k] = max(0.0, float(v))
        return self.tau

    # ---------- 观测 ----------
    def push_frame(self, t, ball6, joint16):
        """结算时刻的真实帧入历史(预测性地保留, 供延迟读回)。"""
        self._obs_hist.append((t, np.asarray(ball6, dtype=float),
                               np.asarray(joint16, dtype=float)))

    def read(self, t):
        """读回 t-τ 时刻的观测; 关延迟 = 最新帧原样(P1 真值语义)。"""
        if not self.enabled:
            return {'ball': self._obs_hist[-1][1].copy(),
                    'joint_state': self._obs_hist[-1][2].copy()}
        ball = self._sample(self._obs_hist, t - self.tau['ball'], 1)
        joint = self._sample(self._obs_hist, t - self.tau['robot_obs'], 2)
        return {'ball': ball, 'joint_state': joint}

    @staticmethod
    def _sample(hist, t_query, idx):
        """双帧线性插值; t_query 在窗外 clamp 到端帧。"""
        ts = np.array([h[0] for h in hist])
        if t_query <= ts[0]:
            return hist[0][idx].copy()
        k = int(np.searchsorted(ts, t_query, side='right')) - 1
        if k >= len(hist) - 1:
            return hist[-1][idx].copy()
        a = (t_query - ts[k]) / (ts[k + 1] - ts[k])
        return (1 - a) * hist[k][idx] + a * hist[k + 1][idx]

    # ---------- 动作 ----------
    def schedule_action(self, t, action):
        """入队; 返回到期时刻(= 关延迟时立即 t)。"""
        deadline = t if not self.enabled else t + self.tau['robot_action']
        self._action_queue.append((deadline, np.asarray(action, dtype=float)))
        return deadline

    def due_action(self, t_exec):
        """t_exec 前到期的动作中最新一条(同时到期多条取最后); 无则 None。"""
        due = None
        while self._action_queue and self._action_queue[0][0] <= t_exec:
            due = self._action_queue.popleft()[1]
        return due