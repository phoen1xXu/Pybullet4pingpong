# src/v2/tests/test_env_serve.py
"""发球有效性测试(SPEC §7 三准则):

1. 拒绝采样: env.reset 预滚校验, 坏球(坠地/触网/对方台)被拒绝重采;
2. 确定性: 同 seed 两次 reset 产出发球一致;
3. 网碰撞物理: 发球速度球正击网 → NET 事件应触发, 球不得穿网而过(1ms 子步 + CCD)。
"""
import numpy as np
import pybullet as p
import pytest

from src.v2 import env as env_mod
from src.v2.ball import step_aero
from src.v2.env import GoogleV1Env

BAD_SERVE = (np.array([1.0, -0.3, 0.5]), np.zeros(3))     # 台外自由落体 → GROUND 首触


@pytest.fixture()
def env():
    e = GoogleV1Env(render=False, with_robot=False)
    yield e
    e.close()


def first_event(env, max_steps=60):
    """reset 后跑到首个接触事件, 返回其类型。"""
    for _ in range(max_steps):
        _, _, done, _, info = env.step(np.zeros(8))
        if info['events']:
            return info['events'][0]
    raise AssertionError(f'{max_steps} 步内无接触事件')


def test_reset_rejects_bad_serve(monkeypatch):
    """首个样本=坠地坏球 → 拒绝采样应再采样, 最终回合首事件必须是 TABLE_ARM。"""
    calls = {'n': 0}
    real = env_mod.sample_serve

    def queue(d, shape='gauss'):
        calls['n'] += 1
        return BAD_SERVE if calls['n'] == 1 else real(d, shape=shape)

    monkeypatch.setattr(env_mod, 'sample_serve', queue)
    env = GoogleV1Env(render=False, with_robot=False)
    try:
        env.reset(seed=0)
        assert calls['n'] >= 2, '坏球未被拒绝重采'
        assert first_event(env) == 'TABLE_ARM'
    finally:
        env.close()


def test_reset_fallback_all_bad_does_not_hang(monkeypatch):
    """全部样本都坏时必须走"接受末样本"兜底, 不得死循环(σ 校准后联合概率 ~1e-20)。"""
    monkeypatch.setattr(env_mod, 'sample_serve', lambda d, shape='gauss': BAD_SERVE)
    env = GoogleV1Env(render=False, with_robot=False, serve_max_attempts=4)
    try:
        env.reset(seed=0)
        assert env.ball_id is not None
    finally:
        env.close()


def test_serve_check_can_be_disabled(monkeypatch):
    """options={'serve_check': False} 跳过预滚(测量工具/校准用), 坏球直接出场。"""
    monkeypatch.setattr(env_mod, 'sample_serve', lambda d, shape='gauss': BAD_SERVE)
    env = GoogleV1Env(render=False, with_robot=False)
    try:
        env.reset(seed=0, options={'serve_check': False})
        assert first_event(env) == 'GROUND'
    finally:
        env.close()


def test_reset_rejection_deterministic(env):
    """同 seed 两次 reset(拒绝采样开启) → 相同发球初始条件。"""
    env.reset(seed=3)
    pos1, _ = p.getBasePositionAndOrientation(env.ball_id, physicsClientId=env.cid)
    vel1, _ = p.getBaseVelocity(env.ball_id, physicsClientId=env.cid)
    env.reset(seed=3)
    pos2, _ = p.getBasePositionAndOrientation(env.ball_id, physicsClientId=env.cid)
    vel2, _ = p.getBaseVelocity(env.ball_id, physicsClientId=env.cid)
    assert np.allclose(pos1, pos2) and np.allclose(vel1, vel2)


def test_rejected_serves_over_twenty_resets(env):
    """拒绝采样开启下连续 20 个回合: 每回合首事件都须为本侧台(有效发球保证)。"""
    for seed in range(20):
        env.reset(seed=seed)
        ev = first_event(env)
        assert ev == 'TABLE_ARM', f'seed={seed} 首事件 {ev}, 拒绝采样后仍出现坏球'


def test_net_collision_at_serve_speed(env):
    """发球速度(6.5m/s)球正击网: NET 事件触发 + 球不得穿网到对侧(1ms 子步 + CCD)。"""
    env.reset(seed=0)
    p.removeBody(env.ball_id, physicsClientId=env.cid)
    env.ball_id = env._spawn_ball([0.3, 0.15, 0.07], np.array([0.0, -6.5, 0.0]))
    # z 相对台面 0.07 → 网带内(网高 0.1525), 正中网面
    net_fired = False
    for _ in range(10):
        _, _, _, _, info = env.step(np.zeros(8))
        if 'NET' in (info['events'] or []):
            net_fired = True
            break
    assert net_fired, '6.5m/s 正击网未触发 NET 事件'
    # NET 已使状态机终局, env.step 会抛 done 守卫 → 改裸物理推进, 观察 0.3s 内不得穿网
    for _ in range(300):
        step_aero(env.pb, [env.ball_id], cid=env.cid)
        p.stepSimulation(physicsClientId=env.cid)
        y = p.getBasePositionAndOrientation(env.ball_id, physicsClientId=env.cid)[0][1]
        assert y > -0.2, f'球穿过网面到对侧(y={y:.3f}), CCD/子步未拦截'


def test_net_tolerance_off_table(env):
    """对照: 球从网顶上方飞过(合法过网) → 不得触发 NET。"""
    env.reset(seed=0)
    p.removeBody(env.ball_id, physicsClientId=env.cid)
    env.ball_id = env._spawn_ball([0.3, 0.15, 0.30], np.array([0.0, -6.5, 0.0]))
    # z=0.30 高于网顶(0.1525+球半径 0.02=0.1725), 飞过应无 NET 事件
    for _ in range(15):
        _, _, _, _, info = env.step(np.zeros(8))
        if 'NET' in (info['events'] or []):
            pytest.fail('过网高度足够却触发 NET(误判)')
    y = p.getBasePositionAndOrientation(env.ball_id, physicsClientId=env.cid)[0][1]
    assert y < -0.5, '合法过网的球应已到对侧'