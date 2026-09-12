# src/policies/snapshot_pool.py
"""V5 快照池自对弈对手(V5_PLAN §6.1): 冻结权重对手惰性加载与采样。

- `SnapshotPolicy`: 一个 (SAC, VecNormalize) 对手, 可调用接口 obs(33,) -> act(9,)。
  spawn 子进程安全: 序列化只携带路径, 权重在首个调用时于 worker 内加载。
- `SnapshotPool`: 池管理与采样, 自身可调用, 直接注入 env(无闭包, spawn 可
  序列化)。初始仅含 4B; 训练中主策略快照按 §6.1 入池: worker 内池实例在
  采样轮换点重扫 snapshot_dir, 自发现磁盘上新快照(进程隔离下无需同步消息)。
"""
import glob
import os
import pickle
import random

import numpy as np
from stable_baselines3 import SAC

from src.obs_layout import BALL_DIM


class SnapshotPolicy:
    """冻结权重对手: 观测按前缀切片后经其 vn 归一化喂 SAC(确定性输出)。

    vn_dim: 该权重训练期的观测维度(4B=10D; P3 前快照=33D; P3 后=54D),
    传 None 表示从权重自带的归一化统计推断。观测布局是追加式的, 故旧权重
    取前缀即可继续使用 —— 与 v5_p1_gate.py 只取来球块的处理同源。
    """

    def __init__(self, model_path: str, vn_path: str, vn_dim=None,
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

    def __setstate__(self, state):
        # 还原时补回惰性加载占位, 否则 worker 内 __call__ 首调即 AttributeError
        self.model_path = state['model_path']
        self.vn_path = state['vn_path']
        self.vn_dim = state['vn_dim']
        self.name = state['name']
        self._model = None
        self._vn = None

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
        if self.vn_dim is None:
            # 权重自带的归一化统计就是其训练期观测维度
            self.vn_dim = int(np.asarray(self._vn.obs_rms.mean).shape[0])
        assert x.shape[1] >= self.vn_dim, \
            f'对手收到 {x.shape[1]}D 观测, 不足其归一化维度 {self.vn_dim}D'
        x = x[:, :self.vn_dim]
        xn = self._vn.normalize_obs(x)
        action, _ = self._model.predict(xn, deterministic=True)
        return action[0]


class SnapshotPool:
    """冻结权重池: 可调用 obs -> act, 直接注入 v5 env(替代闭包对手)。

    采样: 对手按池权重分布采样, 并在每 RESAMPLE_EVERY 次调用后轮换; 轮换点
    同时重扫 snapshot_dir, 把训练中新保存的快照并入池(多进程 worker 侧的
    更新通道)。训练早期池仅 4B 时轮换无效果; 入池后对手在回合间轮换,
    收窄到固定对手的语义由评估侧冻结集合保证。
    """

    RESAMPLE_EVERY = 500

    def __init__(self, policies, weights=None, snapshot_dir=None):
        if len(policies) == 0:
            raise ValueError('快照池不能为空')
        self.policies = list(policies)
        n = len(policies)
        self.weights = (list(weights) if weights is not None
                        else [1.0 / n] * n)
        assert len(self.weights) == n
        self.snapshot_dir = snapshot_dir
        self._call_count = 0
        self._current = None

    # ---------------------------------------------------------- 序列化(spawn)
    def __getstate__(self):
        return {'policies': self.policies, 'weights': self.weights,
                'resample_every': self.RESAMPLE_EVERY,
                'snapshot_dir': self.snapshot_dir}

    def __setstate__(self, state):
        self.policies = state['policies']
        self.weights = state['weights']
        self.RESAMPLE_EVERY = state['resample_every']
        self.snapshot_dir = state.get('snapshot_dir')
        self._call_count = 0
        self._current = None

    # ---------------------------------------------------------- env 注入点
    def __call__(self, obs) -> np.ndarray:
        """env 注入点: 轮换点重扫快照目录并重采样, 其余调用复用当前对手。"""
        if self._current is None or \
                self._call_count % self.RESAMPLE_EVERY == 0:
            self.refresh()
            self._current = self.sample_weight()
        self._call_count += 1
        return self._current(np.asarray(obs, dtype=np.float32))

    # ---------------------------------------------------------- 池操作
    @staticmethod
    def _scan_snapshots(snapshot_dir):
        """扫描目录内 snap_*.zip(须有同名 .vn.pkl), 按步数升序返回对手列表。"""
        if not snapshot_dir or not os.path.isdir(snapshot_dir):
            return []
        zips = sorted(glob.glob(os.path.join(snapshot_dir, 'snap_*.zip')),
                      key=lambda p: int(os.path.basename(p).split('_')[1]
                                        .split('.')[0]))
        out = []
        for zp in zips:
            vp = zp.replace('.zip', '.vn.pkl')
            if os.path.exists(vp):
                out.append(SnapshotPolicy(zp, vp, vn_dim=None,
                                          name=os.path.basename(zp)))
        return out

    def refresh(self) -> None:
        """重扫快照目录, 把新快照并入池(按路径去重)。

        多进程模式下 worker 在采样轮换点经 __call__ 触发本方法, 完成与
        父进程保存动作之间的跨进程同步; 单进程模式下回调保存后直接调用
        同一对象, 立即生效。
        """
        known = {p.model_path for p in self.policies}
        for p in self._scan_snapshots(self.snapshot_dir):
            if p.model_path not in known:
                self.add(p)

    def add(self, policy: SnapshotPolicy) -> None:
        """入池。池满 8 替换最早者; 新成员以均匀权重重归一(权重恒 >0,
        保证人人可被采到)。按胜率贡献裁剪的策略(V5_PLAN §12.3)训练期可改。
        """
        if len(self.policies) >= 8:
            self.policies.pop(0)
            self.weights.pop(0)
        self.policies.append(policy)
        self.weights.append(1.0)
        self._renormalize()

    def _renormalize(self):
        total = sum(self.weights)
        if total > 0:
            self.weights = [w / total for w in self.weights]

    def sample_weight(self) -> SnapshotPolicy:
        self._renormalize()
        return random.choices(self.policies, weights=self.weights, k=1)[0]

    def describe(self) -> str:
        return ', '.join(f'{p.name}(w={w:.2f})'
                         for p, w in zip(self.policies, self.weights))