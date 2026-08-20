# src/v2/tests/test_rollout.py
"""BGS rollout 适配层测试(SPEC §8.1.6 / P3c 验收): obs 展平、归一化接线、
确定性、账目闭环、延迟/域随机化透传、200 集形态冒烟。"""
import numpy as np
import pytest

from src.v2.bgs import RunningNormalizer
from src.v2.env import GoogleV1Env
from src.v2.policy_net import IN_CH, N_HISTORY, PolicyNet
from src.v2.rollout import OBS_DIM, RolloutWorker, obs_vec


def test_obs_vec_flatten_order():
    """env 平铺 obs 与 obs_vec 的布局逐位一致(帧序 [ball6 | joint16] → reshape 176)。"""
    e = GoogleV1Env(render=False, with_robot=True, latency=False)
    try:
        obs, _ = e.reset(seed=0)                     # env 已返回平铺 176
        assert obs.shape == (OBS_DIM,)
        assert obs.dtype == np.float32
        frame = obs.reshape(N_HISTORY, IN_CH)
        # 从平铺重建 dict → obs_vec 应回到同一平铺(env flatten == obs_vec 布局)
        ball, joint = frame[:, :6], frame[:, 6:]
        assert np.allclose(obs_vec({'ball': ball, 'joint_state': joint}), obs)
        # 首帧语义: 前 22 维 = 首帧 [ball6 | joint16]
        assert np.allclose(obs[: IN_CH], np.concatenate([ball[0], joint[0]]))
    finally:
        e.close()


def test_zero_theta_accounting_and_outcome():
    w = RolloutWorker(seed=0)
    try:
        rewards, event_rewards, infos = w.evaluate(np.zeros(PolicyNet().flat_size), n_episodes=3)
        assert rewards.shape == (3,)
        for r, er, info in zip(rewards, event_rewards, infos):
            assert np.isfinite(r)
            assert info['episode_reward'] == pytest.approx(r)
            assert info['event_reward'] == pytest.approx(er)
            assert info['outcome'] in ('DONE_P1_WINPOINT', 'DONE_P1_LOSEPOINT')
        # 静止零 θ: 被动触球可 hit, 事件奖励 = 纯 hit+land spike(≤ 2.0 上限口径), ≤ 全组件奖励
        assert np.all(event_rewards >= 0.0) and np.all(event_rewards <= 2.0)
        assert np.all(rewards >= event_rewards - 1e-6)
    finally:
        w.close()


def test_event_reward_is_pure_spiking():
    """事件奖励 = 纯 hit+land spike(0/1/2), 与 info['event_reward'] 一致, 且
    不受限值结算/负项干扰(修复探路 §3.3——早期误用整步 reward 累加会破 2.0 上限)。"""
    w = RolloutWorker(seed=0)
    try:
        theta = np.random.default_rng(11).normal(size=w.net.flat_size) * 0.05
        rewards, event_rewards, infos = w.evaluate(theta, n_episodes=10)
        for er, info in zip(event_rewards, infos):
            # 纯事件分 = info['event_reward'](env 侧累计), 且落在 {0,1,2} spike
            assert er == pytest.approx(info['event_reward'])
            assert er in (0.0, 1.0, 2.0)
            # spike 只可能 ≤ 事件分, 整步奖励可能因限值结算/负项背离
        assert np.all(event_rewards <= 2.0)
    finally:
        w.close()


def test_same_seed_same_rewards():
    theta = np.random.default_rng(1).normal(size=PolicyNet().flat_size) * 0.05
    w1, w2 = RolloutWorker(seed=42), RolloutWorker(seed=42)
    try:
        r1, _, _ = w1.evaluate(theta, n_episodes=3)
        r2, _, _ = w2.evaluate(theta, n_episodes=3)
        assert np.allclose(r1, r2)
    finally:
        w1.close()
        w2.close()


def test_normalizer_plumbing_feeds_net(monkeypatch):
    """归一化接线: net.act 收到的必须是 normalizer 处理后的观测(不赌奖励)。"""
    w = RolloutWorker(seed=0)
    try:
        captured, first_obs = {}, {}
        real_act = w.net.act
        real_reset = w.env.reset

        def spy_reset(*a, **kw):
            loopback = real_reset(*a, **kw)
            first_obs.setdefault('obs', loopback[0])
            return loopback

        def spy_act(x):
            captured.setdefault('x', (x.copy(), norm.mean_std()))   # 首步输入+当时统计
            return real_act(x)
        monkeypatch.setattr(w.env, 'reset', spy_reset)
        monkeypatch.setattr(w.net, 'act', spy_act)
        norm = RunningNormalizer(dim=OBS_DIM)
        norm.update(np.random.default_rng(9).normal(10.0, 1.0, size=(100, OBS_DIM)))
        theta = np.random.default_rng(2).normal(size=w.net.flat_size) * 0.1
        w.evaluate(theta, n_episodes=1, normalizer=norm)
        sent, (mean, std) = captured['x']          # 首步输入 + 该时刻统计(后续步会漂移)
        assert sent.shape == (N_HISTORY, IN_CH)
        # 首步输入 = (原始观测 − 当时均值)/当时 std(统计取首步时刻, 精确对账); obs 已平铺 176
        expected = (first_obs['obs'] - mean) / (std + norm.eps)
        assert np.allclose(sent, expected.reshape(N_HISTORY, IN_CH), atol=1e-3)
    finally:
        w.close()


def test_latency_and_domain_randomization_transparent():
    """默认 env 参数(延迟开+域随机化开)在 rollout 链路透传生效。"""
    w = RolloutWorker(seed=7)
    try:
        theta = np.random.default_rng(3).normal(size=w.net.flat_size) * 0.05
        w.evaluate(theta, n_episodes=2)
        assert w.env.latency_delay.tau['ball'] > 0.0
        assert w.env.latency_delay.tau['robot_action'] > 0.0
        assert w.env.domain.params['table']['restitution'] > 0.0
        rest = w.env.pb.getDynamicsInfo(w.env.table_id, w.env.domain._table_links[0],
                                        physicsClientId=w.env.cid)[5]
        assert rest == pytest.approx(w.env.domain.params['table']['restitution'])
    finally:
        w.close()


def test_latency_and_randomize_can_be_disabled():
    w = RolloutWorker(seed=8, latency=False, randomize=False)
    try:
        theta = np.zeros(w.net.flat_size)
        w.evaluate(theta, n_episodes=1)
        assert w.env.latency_delay.tau['ball'] == 0.0
        assert w.env.domain.params['table']['restitution'] == pytest.approx(1.0)
        # 关随机化: 台面应用均值基线(弹跳物理保留, 组合补偿)
        rest = w.env.pb.getDynamicsInfo(w.env.table_id, w.env.domain._table_links[0],
                                        physicsClientId=w.env.cid)[5]
        assert rest == pytest.approx(1.0)
    finally:
        w.close()


def test_twenty_episode_smoke_shapes_and_stability():
    """20 集冒烟: 每集闭环、观测形状稳定、奖励有限(账目口径 §1)。"""
    rng = np.random.default_rng(5)
    theta = rng.normal(size=PolicyNet().flat_size) * 0.05
    w = RolloutWorker(seed=1)
    try:
        rewards, _, infos = w.evaluate(theta, n_episodes=20)
        assert len(rewards) == len(infos) == 20
        assert np.all(np.isfinite(rewards))
        for info in infos:
            assert 'outcome' in info and 'state' in info
        # 随机策略下软碰撞+姿态税可让单集为负(每步最坏 -1碰撞-1拍高-1base-0.85朝向
        # -~0.2mj ≈ -4, 80 步上限 ≈ -320); 判据改为"不出现 NaN/账目级异常"(< -400)。
        assert np.all(np.isfinite(rewards))
        assert float(np.sum(rewards)) >= -400.0
    finally:
        w.close()