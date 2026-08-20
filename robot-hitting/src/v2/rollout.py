# src/v2/rollout.py
"""BGS rollout 适配层(P3c): PolicyNet × GoogleV1Env 的 episode 采样器。

- GoogleV1Env 已返回 176 维平铺 obs(env 边界展平, 见 env.py OBS_DIM);
  RunningNormalizer 归一(训练器侧, §8.1.6) → net.act;
- net 输出 8 维 ∈[-1,1] 直接进 env.step(§6.2 clip×vel_limit 映射在 env 内做);
- RolloutWorker 常驻 env + net: evaluate(θ, n) = 设定一次 θ、连续 n 集
  (每集独立 reset, seed 由基 + 自增给出; 同 base 同 θ → 同结果)。
  单进程形态即 P3d multiprocessing 池的 worker body(见 §8.2)。
"""
import numpy as np

from src.v2.env import OBS_DIM, GoogleV1Env
from src.v2.policy_np import IN_CH, N_HISTORY, PolicyNp


def obs_vec(obs):
    """obs dict {ball:(8,6), joint_state:(8,16)} → (176,) float32。

    与 env._build_obs 的展平布局逐位一致(帧序先拼 [ball|joint](T,22) 再 reshape)——
    锁死 BGS 观测布局 = Gymnasium 观测布局(见 test_gym_env 一致性断言)。
    """
    frame = np.concatenate([obs['ball'], obs['joint_state']], axis=1)
    return frame.astype(np.float32).reshape(OBS_DIM)


class _TorchNetAdapter:
    """torch 后端兼容壳: 与 PolicyNp 同 API(懒导入, 主进程/测试路径用)。"""

    @property
    def flat_size(self):
        return self._net.flat_size if self._net is not None else _torch_flat_size()

    def set_flat_theta(self, theta):
        if self._net is None:
            from src.v2.policy_net import PolicyNet
            self._net = PolicyNet()
        self._net.set_flat_theta(theta)

    def act(self, obs):
        return self._net.act(obs)

    def __init__(self):
        self._net = None


def _torch_flat_size():
    from src.v2.policy_net import PolicyNet
    return PolicyNet().flat_size


class RolloutWorker:
    def __init__(self, seed=0, net_backend='np', **env_kwargs):
        self.env = GoogleV1Env(render=False, with_robot=True, **env_kwargs)
        # 前向后端: 'np' 纯 numpy(worker 进程免 torch, ~1GB/进程 → ~50MB,
        # bench_throughput 标定 24+ worker 内存崩溃的修复); 'torch' 与原版一致
        self._net_backend = net_backend
        self.net = PolicyNp() if net_backend == 'np' else _TorchNetAdapter()
        self._seed = int(seed)
        self._n_run = 0                            # 已跑集数(种子偏移)
        # 观测统计收集(并行训练器: worker 端累加原始观测, 主进程 merge, §8.1.6)
        self._obs_sum = np.zeros(OBS_DIM, dtype=np.float64)
        self._obs_sumsq = np.zeros(OBS_DIM, dtype=np.float64)
        self._obs_count = 0

    def close(self):
        self.env.close()

    def drain_obs_stat(self):
        """返回并清零本 worker 自上次 drain 以来所有观测的 (sum, sumsq, count)。"""
        stat = (self._obs_sum.copy(), self._obs_sumsq.copy(), self._obs_count)
        self._obs_sum[:] = 0.0
        self._obs_sumsq[:] = 0.0
        self._obs_count = 0
        return stat

    def evaluate(self, theta, n_episodes=1, normalizer=None, apply_stat=None):
        """设定 θ → n 集 rollout; 返回 (rewards, event_rewards, infos list[dict])。

        event_rewards: 每集只计 hit_ball+land_ball 事件奖励(评估口径 2.0,
        排除限值结算常数; solve 判定用此口径, 见 trainer.py §8.2 决议)。

        归一化二选一:
        - normalizer:  训练器侧 RunningNormalizer, 每步先 update 再 normalize(P3c 路径);
        - apply_stat:  (mean, std) 只应用不更新(P3d 并行路径; 统计照常累加,
          由 drain_obs_stat 交回主进程合并)。
        """
        self.net.set_flat_theta(theta)
        rewards = np.empty(n_episodes, dtype=np.float32)
        event_rewards = np.empty(n_episodes, dtype=np.float32)
        infos = []
        for k in range(n_episodes):
            rewards[k], event_rewards[k], info = self._run_episode(normalizer, apply_stat)
            infos.append(info)
        return rewards, event_rewards, infos

    def _run_episode(self, normalizer, apply_stat):
        obs, _ = self.env.reset(seed=self._seed + self._n_run)
        self._n_run += 1
        total, event_total = 0.0, 0.0
        info = {}
        terminated = False
        while not terminated:
            v = np.asarray(obs, dtype=np.float64)   # obs 已是 env 平铺的 176 维
            self._obs_sum += v
            self._obs_sumsq += v * v
            self._obs_count += 1
            if apply_stat is not None:
                mean, std = apply_stat
                v = (v - mean) / (std + 1e-6)
            elif normalizer is not None:
                normalizer.update(v)
                v = normalizer.normalize(v)
            action = self.net.act(v.reshape(N_HISTORY, IN_CH))
            obs, reward, terminated, _, info = self.env.step(action)
            total += reward
            # 事件奖励口径: 限 hit+land 纯事件分(评估 §1; 触拍/落台事件每集至多一次)。
            # env 侧 info['event_reward'] 已是本集累计的纯 spike(见 env.py), 取终步值即整集分
            # —— 早期实现误用整步 reward(含限值结算/负项)累加, 会突破 2.0 上限(探路 §3.3)。
            event_total = info.get('event_reward', 0.0)
        info = dict(info)
        info['episode_reward'] = float(total)
        info['event_reward'] = float(event_total)
        return total, event_total, info