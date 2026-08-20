# src/v2/tests/test_gym_env.py
"""Gymnasium/sb3 native 适配测试(SPEC §1 对照算法): env 合规 + PPO 短学 + 观测布局一致性。"""
import numpy as np
import pytest
from stable_baselines3 import PPO

from src.v2.env import GoogleV1Env
from src.v2.rollout import OBS_DIM, obs_vec


def test_check_env_conformance():
    """gymnasium.Env 接口合规(reset/step/spaces/render/metadata)。"""
    from gymnasium.utils import env_checker
    env = GoogleV1Env(render=False, with_robot=True, latency=False, randomize=False)
    try:
        obs, info = env.reset(seed=7)
        assert isinstance(obs, np.ndarray) and obs.shape == (OBS_DIM,)
        assert obs.dtype == np.float32
        assert env.observation_space.contains(obs)
        a = env.action_space.sample()
        assert env.action_space.contains(a) and a.shape == (8,)
        env_checker.check_env(env)                    # gym API 严格校验
    finally:
        env.close()


def test_flat_obs_matches_obs_vec_layout():
    """env 平铺 obs 与 BGS obs_vec 布局逐位一致(BGS/PPO 观测同构)。"""
    env = GoogleV1Env(render=False, with_robot=True, latency=False, randomize=False)
    try:
        flat, _ = env.reset(seed=3)
        frame = flat.reshape(8, 22)
        rebuilt = obs_vec({'ball': frame[:, :6], 'joint_state': frame[:, 6:]})
        assert np.allclose(rebuilt, flat)             # env flatten == obs_vec 布局
    finally:
        env.close()


def test_ppo_smoke_learn_save_load(tmp_path):
    """PPO 极小步 smoke + save/load(对照算法可运行; 达标保存→续跑进阶的基础)。"""
    env = GoogleV1Env(render=False, with_robot=True, latency=False, randomize=False)
    model = None
    try:
        model = PPO("MlpPolicy", env, n_steps=64, batch_size=32, n_epochs=1,
                    learning_rate=1e-3, device="cpu", seed=0, verbose=0)
        model.learn(total_timesteps=256)
        path = str(tmp_path / "ppo_test")
        model.save(path)
        loaded = PPO.load(path)
        assert loaded is not None
        assert loaded.observation_space.shape == (OBS_DIM,)
    finally:
        # sb3 持有同一 env, 关闭一次即可(避免双重 disconnect)
        model.env.close() if model is not None else env.close()
