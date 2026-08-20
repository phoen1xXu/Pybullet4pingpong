# src/v2/tests/test_observation.py
"""观测测试(SPEC §6.1/§11): 8 帧滚动窗、warm-up 零填充、帧拼接、env 级形状。"""
import numpy as np
import pytest

from src.v2.env import GoogleV1Env
from src.v2.observation import BALL_DIM, N_HISTORY, ObservationBuilder


@pytest.fixture()
def ob():
    return ObservationBuilder()


def test_reset_returns_zero_padded_window(ob):
    obs = ob.reset()
    assert obs['ball'].shape == (N_HISTORY, 6)
    assert obs['joint_state'].shape == (N_HISTORY, 16)
    assert not obs['ball'].any()
    assert not obs['joint_state'].any()


def test_update_appends_frame_rolling_eviction(ob):
    ob.reset()
    for t in range(12):                            # 12 帧 > 8 窗 → 最先 4 帧被淘汰
        obs = ob.update([float(t)] * 3 + [0.0, 0.0, 0.0], np.zeros(16))
    assert np.allclose(obs['ball'][-1, :3], 11.0)    # 最新帧在窗尾(pos 段)
    assert np.allclose(obs['ball'][-2, :3], 10.0)
    assert np.allclose(obs['ball'][0, :3], 4.0)      # 最旧存活帧(12-8)
    assert obs['ball'].shape == (N_HISTORY, 6)


def test_warmup_zero_padding(ob):
    ob.reset()
    for _ in range(3):
        obs = ob.update([1.0, 2.0, 3.0, 0.0, 0.0, 0.0], np.zeros(16))
    assert np.allclose(obs['ball'][:5], 0.0)       # 未入窗的 5 帧保持零
    assert np.allclose(obs['ball'][5:], [[1, 2, 3, 0, 0, 0]] * 3)


def test_joint_frame_composition(ob):
    ob.reset()
    jp = np.arange(8, dtype=float)
    jv = np.arange(8, dtype=float) * 2.0
    obs = ob.update([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], np.concatenate([jp, jv]))
    assert np.allclose(obs['ball'][-1], [1, 2, 3, 4, 5, 6])
    assert np.allclose(obs['joint_state'][-1, :8], jp)
    assert np.allclose(obs['joint_state'][-1, 8:], jv)


def test_joint_none_pads_zeros(ob):
    ob.reset()
    obs = ob.update([1.0, 2.0, 3.0, 0.0, 0.0, 0.0])   # 无机器人(关节段补零)
    assert not obs['joint_state'].any()


def test_reset_clears_window(ob):
    ob.update([1.0] * 6, np.zeros(16))
    obs = ob.reset()
    assert not obs['ball'].any()


def test_env_obs_shapes_and_stability():
    # 关延迟: 本测试验证窗形状/移动性, 延迟冻结语义由 test_latency.py 覆盖
    e = GoogleV1Env(render=False, with_robot=True, latency=False)
    try:
        obs, _ = e.reset(seed=0)
        assert obs.shape == (176,)                  # env 返回平铺 176(见 env.py OBS_DIM)
        assert obs.dtype == np.float32
        # 平铺布局 = 逐帧 [ball6 | joint16] 展平(与 obs_vec 一致)
        assert obs.reshape(N_HISTORY, 22).shape == (N_HISTORY, 22)
        prev = obs.reshape(N_HISTORY, 22)[-1, :6].copy()   # 末帧 ball 段(布局 [ball6|joint16])
        for _ in range(3):
            obs, _, done, _, _ = e.step(np.zeros(8))
            assert obs.shape == (176,)
            assert np.all(np.isfinite(obs))
            if done:
                break
        else:
            assert not np.array_equal(obs.reshape(N_HISTORY, 22)[-1, :6], prev)  # 结算后球位应变化
    finally:
        e.close()