# src/v2/tests/test_latency.py
"""延迟三组件测试(SPEC §6.1/§11): τ 采样确定性、观测=历史插值、动作按期下发。"""
import numpy as np
import pytest
import yaml

from src.v2.env import GoogleV1Env, LATENCY_CFG
from src.v2.latency import DelayService


def test_tau_constants_match_table_i():
    cfg = yaml.safe_load(open(LATENCY_CFG, encoding='utf-8'))['components']
    assert cfg['ball']['mean'] == pytest.approx(0.040)
    assert cfg['ball']['std'] == pytest.approx(0.0082)
    assert cfg['robot_obs']['mean'] == pytest.approx(0.029)
    assert cfg['robot_obs']['std'] == pytest.approx(0.0082)
    assert cfg['robot_action']['mean'] == pytest.approx(0.071)
    assert cfg['robot_action']['std'] == pytest.approx(0.0057)


def test_tau_resampled_per_episode_and_seed_deterministic():
    e = GoogleV1Env(render=False, with_robot=False)
    try:
        e.reset(seed=1)
        tau_a = dict(e.latency_delay.tau)
        e.reset(seed=1)
        tau_b = dict(e.latency_delay.tau)
        assert tau_a == tau_b                       # 同 seed 可复现
        e.reset(seed=2)
        tau_c = dict(e.latency_delay.tau)
        assert tau_a != tau_c                       # 跨 seed 正常变化(μ≠0 前提下几乎必然)
        assert all(v >= 0.0 for v in tau_c.values())
    finally:
        e.close()


def test_disabled_reads_latest_frame():
    sv = DelayService(LATENCY_CFG, enabled=False)
    for k in range(5):
        sv.push_frame(k * 0.01, [10.0 * k] * 6, np.zeros(16))
    obs = sv.read(0.04)
    assert np.allclose(obs['ball'], 40.0)           # 关延迟 = 最新帧原样
    assert sv.tau['ball'] == 0.0 and sv.tau['robot_obs'] == 0.0 \
        and sv.tau['robot_action'] == 0.0


def test_observation_read_matches_history_interpolation():
    sv = DelayService(LATENCY_CFG, enabled=True)
    sv.tau['ball'] = 0.025                          # 固定 τ: 读回 2.5 帧前
    sv.tau['robot_obs'] = 0.0
    for k in range(11):
        sv.push_frame(k * 0.01, [10.0 * k] * 6, np.zeros(16))
    obs = sv.read(0.10)                             # t_q = 0.075 → 0.07/0.08 帧中点
    assert obs['ball'][0] == pytest.approx(75.0, abs=1e-9)
    # 分段采样应仍逐维正确(整帧单调, 任取一维验证)
    assert np.allclose(obs['ball'], 75.0)


def test_read_clamps_at_buffer_edges():
    sv = DelayService(LATENCY_CFG, enabled=True)
    sv.tau['ball'] = 0.10
    for k in range(5):
        sv.push_frame(k * 0.01, [float(k)] * 6, np.zeros(16))
    assert sv.read(0.03)['ball'][0] == 0.0          # t_q < 首帧 → 首帧(t=0)
    sv.tau['ball'] = -0.03                          # t_q > 末帧 clamp
    assert sv.read(99.0)['ball'][0] == 4.0          # → 末帧


def test_joint_obs_delay_independent_from_ball():
    sv = DelayService(LATENCY_CFG, enabled=True)
    sv.tau['ball'] = 0.0
    sv.tau['robot_obs'] = 0.04                      # 4 帧前
    for k in range(11):
        sv.push_frame(k * 0.01, np.zeros(6), np.arange(16, dtype=float) + k)
    obs = sv.read(0.10)
    assert np.allclose(obs['ball'], 0.0)            # ball 无延迟 → 最新帧
    assert np.allclose(obs['joint_state'], np.arange(16, dtype=float) + 6.0)


def test_action_scheduled_at_tau_and_queued():
    """τ_action=50ms: 动作在 t=0.050 首个子步下发, 后续动作仍在队列(节拍=20Hz/50ms)。"""
    e = GoogleV1Env(render=False, with_robot=True)
    try:
        e.reset(seed=3)
        e.latency_delay.tau['robot_action'] = 0.05
        sent = []
        orig = e._send_action_now
        e._send_action_now = lambda vel: sent.append(e.sim_t)
        for _ in range(4):
            e.step(np.zeros(8))
            if sent:
                break
        assert sent[0] == pytest.approx(0.050, abs=0.002)
        assert len(e.latency_delay._action_queue) >= 1   # 后续动作仍在排队(0.2s 内已入队 4 条, 到期 1 条)
    finally:
        e.close()


def test_latency_disabled_action_applies_next_substep():
    e = GoogleV1Env(render=False, with_robot=True, latency=False)
    try:
        e.reset(seed=3)
        sent = []
        orig = e._send_action_now
        e._send_action_now = lambda vel: sent.append(e.sim_t)
        e.step(np.zeros(8))
        assert sent and sent[0] == pytest.approx(0.001, abs=0.002)
    finally:
        e.close()


def test_env_with_latency_runs_episode():
    """开延迟的整回合: 形状/账目/终局不受影响(随机策略冒烟缩版)。"""
    e = GoogleV1Env(render=False, with_robot=True)
    try:
        e.reset(seed=5)
        s = 0.0
        for _ in range(200):
            obs, r, done, _, info = e.step(np.random.uniform(-1.0, 1.0, size=8))
            assert obs.shape == (176,)                          # 平铺观测(见 env.py OBS_DIM)
            assert np.all(np.isfinite(obs))
            assert np.all(np.isfinite(r))
            s += r
            if done:
                assert info['outcome'] in ('DONE_P1_WINPOINT', 'DONE_P1_LOSEPOINT')
                break
        assert e.reward_mgr.episode_total == pytest.approx(s, abs=1e-6)
    finally:
        e.close()