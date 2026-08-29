# src/policies/snapshot_pool.py
"""V5 快照池自对弈对手(V5_PLAN §6.1): 冻结权重对手惰性加载与采样。

- `SnapshotPolicy`: 一个 (SAC, VecNormalize) 对手, 可调用接口 obs(33,) -> act(9,)。
  spawn 子进程安全: 序列化只携带路径, 权重在首个调用时于 worker 内加载。
- `SnapshotPool`: 池管理与采样。初始仅含 4B; 训练中主策略快照按 §6.1 入池。
"""
import os
import pickle
import random

import numpy as np
from stable_baselines3 import SAC

# 观测布局与 CompetitiveRallyEnv 一致
BALL_DIM = 10
OBS_DIM = 33


class SnapshotPolicy:
    """冻结权重对手: 观测前 10D 经其 vn 归一化后喂 SAC(确定性输出)。

    vn_dim: 该权重训练期的观测维度(4B=10D; 主策略快照=33D)。33D 权重直接
    归一化整段观测; 10D 权重只取来球块(与 v5_p1_gate.py 处理一致)。
    """

    def __init__(self, model_path: str, vn_path: str, vn_dim: int = BALL_DIM,
                 name: str = ''):
        self.model_path = model_path
        self.vn_path = vn_path
        self.vn_dim = vn_dim
        self.name = name or os.path.splitext(os.path.basename(model_path))[0]
        self._model = None
        self._vn = None

    def __getstate__(self):
        # spawn 序列化只传路径; 权重留在磁盘, worker 内首次调用时加载
        return {'model_path': self.model_path, 'vn_path': self.vn_path,
                'vn_dim': self.vn_dim, 'name': self.name}

    def _ensure_loaded(self):
        if self._model is None:
            self._vn = pickle.load(open(self.vn_path, 'rb'))
            # pickle.load 绕过 VecNormalize.load 的 vec_env 形状检查(10D 权重)
            self._vn.venv = None
            self._vn.training = False
            self._model = SAC.load(self.model_path, env=None)
            self._model.policy.set_training_mode(False)

    def __call__(self, obs) -> np.ndarray:
        self._ensure_loaded()
        x = np.asarray(obs, dtype=np.float32).reshape(1, -1)
        assert x.shape[1] == OBS_DIM, f'对手收到非 33D 观测: {x.shape}'
        if self.vn_dim < OBS_DIM:
            x = x[:, :self.vn_dim]
        xn = self._vn.normalize_obs(x)
        action, _ = self._model.predict(xn, deterministic=True)
        return action[0]


class SnapshotPool:
    """冻结权重池: `to_opponent_policy()` 产出 v5 env 可注入的对手闭包。

    采样: 对手按池权重分布采样, 并在每 RESAMPLE_EVERY 次调用后轮换
    (训练早期池仅 4B 时轮换无效果; 入池后对手在回合间轮换, 收窄到
    固定对手的语义由评估侧冻结集合保证)。
    """

    RESAMPLE_EVERY = 500

    def __init__(self, policies, weights=None):
        if len(policies) == 0:
            raise ValueError('快照池不能为空')
        self.policies = list(policies)
        n = len(policies)
        self.weights = (list(weights) if weights is not None
                        else [1.0 / n] * n)
        assert len(self.weights) == n
        self._call_count = 0
        self._current = None

    # ---------------------------------------------------------- 序列化(spawn)
    def __getstate__(self):
        return {'policies': self.policies, 'weights': self.weights,
                'resample_every': self.RESAMPLE_EVERY}

    def __setstate__(self, state):
        self.policies = state['policies']
        self.weights = state['weights']
        self.RESAMPLE_EVERY = state['resample_every']
        self._call_count = 0
        self._current = None

    # ---------------------------------------------------------- 池操作
    def add(self, policy: SnapshotPolicy) -> None:
        """入池(全量保留至 8, 超出按文档 v1: 直接替换最早者, 权重重归一)。"""
        if len(self.policies) >= 8:
            self.policies.pop(0)
            self.weights.pop(0)
        self.policies.append(policy)
        self.weights.append(0.0)

    def _renormalize(self):
        total = sum(self.weights)
        if total > 0:
            self.weights = [w / total for w in self.weights]

    def sample_weight(self) -> SnapshotPolicy:
        self._renormalize()
        return random.choices(self.policies, weights=self.weights, k=1)[0]

    # ---------------------------------------------------------- env 注入点
    def to_opponent_policy(self):
        """返回可注入 CompetitiveRallyEnv 的对手闭包(线程内单例采样)。"""
        def opponent_policy(obs):
            if self._current is None or \
                    self._call_count % self.RESAMPLE_EVERY == 0:
                self._current = self.sample_weight()
            self._call_count += 1
            return self._current(np.asarray(obs, dtype=np.float32))
        return opponent_policy

    def describe(self) -> str:
        return ', '.join(f'{p.name}(w={w:.2f})'
                         for p, w in zip(self.policies, self.weights))