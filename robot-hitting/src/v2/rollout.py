# src/v2/rollout.py
"""BGS rollout 适配层(P3c): PolicyNet × GoogleV1Env 的 episode 采样器。

- obs dict(8 帧窗) → 展平 176 维 → RunningNormalizer 归一(训练器侧, §8.1.6) → net.act;
- net 输出 8 维 ∈[-1,1] 直接进 env.step(§6.2 clip×vel_limit 映射在 env 内做);
- RolloutWorker 常驻 env + net: evaluate(θ, n) = 设定一次 θ、连续 n 集
  (每集独立 reset, seed 由基 + 自增给出; 同 base 同 θ → 同结果)。
  单进程形态即 P3d multiprocessing 池的 worker body(见 §8.2)。
"""
import numpy as np

from src.v2.env import GoogleV1Env
from src.v2.policy_net import IN_CH, N_HISTORY, PolicyNet

OBS_DIM = N_HISTORY * IN_CH                       # 176


def obs_vec(obs):
    """obs dict {ball:(8,6), joint_state:(8,16)} → (176,) float32。

    帧序布局: 先按帧拼 [ball|joint](T,22) 再展平 —— 与 PolicyNet 输入的
    (T, C) 帧语义一致(全窗分段拼接会被 reshape 错排)。
    """
    frame = np.concatenate([obs['ball'], obs['joint_state']], axis=1)
    return frame.astype(np.float32).reshape(OBS_DIM)


class RolloutWorker:
    def __init__(self, seed=0, **env_kwargs):
        self.env = GoogleV1Env(render=False, with_robot=True, **env_kwargs)
        self.net = PolicyNet()
        self._seed = int(seed)
        self._n_run = 0                            # 已跑集数(种子偏移)

    def close(self):
        self.env.close()

    def evaluate(self, theta, n_episodes=1, normalizer=None):
        """设定 θ → n 集 rollout; 返回 (rewards array, infos list[dict])。

        normalizer: 训练器侧 RunningNormalizer(§8.1.6), 每步先 update 后 normalize。
        """
        self.net.set_flat_theta(theta)
        rewards = np.empty(n_episodes, dtype=np.float32)
        infos = []
        for k in range(n_episodes):
            rewards[k], info = self._run_episode(normalizer)
            infos.append(info)
        return rewards, infos

    def _run_episode(self, normalizer):
        obs, _ = self.env.reset(seed=self._seed + self._n_run)
        self._n_run += 1
        total, info = 0.0, {}
        terminated = False
        while not terminated:
            v = obs_vec(obs)
            if normalizer is not None:
                normalizer.update(v)
                v = normalizer.normalize(v)
            action = self.net.act(v.reshape(N_HISTORY, IN_CH))
            obs, reward, terminated, _, info = self.env.step(action)
            total += reward
        info = dict(info)
        info['episode_reward'] = float(total)
        return total, info