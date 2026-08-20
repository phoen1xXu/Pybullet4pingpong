# src/v2/tests/test_rewards.py
"""奖励测试(SPEC §11): 组件上下界、总上限 4.0、评估口径 2.0、限值数组正确性。

限值型组件口径: done 时 `min(cap, 1 - 超限(关节×步)占比)` 一次结算(cap 组权重);
"完美回合" 总奖励 = 1+1+0.4+0.3+0.3+1 = 4.0, 评估口径只取 hit+land = 2.0。
"""
import numpy as np
import pytest
import yaml

from src.v2.env import GoogleV1Env, REWARD_CFG, ROBOT_CFG
from src.v2.rewards import RewardManager

VEL_LIMITS = [1.0, 2.0, 4.5, 4.5, 7.6, 10.7, 14.5, 14.5]
UNI_RANGES = [(-1.0, 1.0)] * 8


@pytest.fixture()
def rm():
    return RewardManager(REWARD_CFG, VEL_LIMITS, UNI_RANGES)


def run(rm, n, **kw):
    """跑 n 步(每步零关节速度、不触发负项); finish=False 时由调用方收尾再结算。"""
    total = 0.0
    for i in range(n):
        total += rm.step(entered_states=kw.get('entered', ()),
                         joint_pos=np.zeros(8), joint_vel=np.zeros(8))
    if kw.get('finish', True):
        total += rm.finish_episode()
    return total


def test_hit_land_fire_once_on_rising_edge(rm):
    run(rm, 2, entered=('P1_TABLE',))                    # 非 P1_PADDLE, 不触发
    assert rm.totals['hit_ball'] == 0.0
    run(rm, 1, entered=('P1_PADDLE',), finish=False)
    assert rm.totals['hit_ball'] == 1.0                  # 触发步 +1
    run(rm, 1, entered=('P1_PADDLE',), finish=False)     # 同状态再进不重复
    assert rm.totals['hit_ball'] == 1.0
    run(rm, 1, entered=('P2_TABLE',), finish=False)
    assert rm.totals['land_ball'] == 1.0


def test_event_spikes_pure_hit_land(rm):
    """event_spikes = 纯事件分累计(hit+land, 评估口径), 不混入限值结算/负项。"""
    assert rm.event_spikes() == pytest.approx(0.0)
    run(rm, 1, entered=('P1_PADDLE',), finish=False)
    assert rm.event_spikes() == pytest.approx(1.0)       # 仅 hit
    run(rm, 1, entered=('P2_TABLE',), finish=False)
    assert rm.event_spikes() == pytest.approx(2.0)       # hit + land, 上限 2.0
    run(rm, 1, entered=('P1_PADDLE',), finish=False)     # 重复触发不再累计
    assert rm.event_spikes() == pytest.approx(2.0)


def test_perfect_episode_total_is_4(rm):
    """健康回合: 无违限 + hit + land → done 步结算后合计恰为 4.0(仿真口径上限)。"""
    steps = run(rm, 5, entered=('P1_TABLE',), finish=False)
    assert steps == 0.0                                    # 纯等待段无任何奖励
    total = run(rm, 1, entered=('P1_PADDLE', 'P2_TABLE'))
    assert total == pytest.approx(4.0, abs=1e-9)           # 事件 2.0 + 限值结算 2.0
    for comp, cap in (('velocity_penalty', 0.4), ('acceleration_penalty', 0.3),
                      ('jerk_penalty', 0.3), ('joint_angle_penalty', 1.0)):
        assert rm.totals[comp] == pytest.approx(cap, abs=1e-9), comp
    assert rm.episode_total == pytest.approx(4.0, abs=1e-9)
    assert rm.totals['hit_ball'] + rm.totals['land_ball'] == pytest.approx(2.0)  # 评估口径
    assert all(rm.totals[k] == 0.0 for k in
               ('bad_collision', 'base_rotate_backwards', 'paddle_height'))


def test_full_violation_scores_floor_to_zero(rm):
    """全步违限(vel/acc/jerk/angle 同时) → 四个限值型结算都 ≈0。

    速率差分用 |v|(交替 ±100 会被取模抵消), vel 限值分级(最小 1.0) → 用全程
    ≥20 的 8 值循环序列(邻差 30/60/90/120 及负向): vel/angle 全违, acc 恒超,
    jerk 每步 |Δa| 非零; 首二步无差分历史, 20 步下残差 ≤ 0.1。
    """
    vels = ([300, 330, 390, 480, 600, 570, 510, 420] * 2
            + [300, 330, 390, 480])                       # 20 步, 全部 |v| ≥ 300
    for k in range(20):
        rm.step(entered_states=(), joint_pos=np.full(8, 5.0),
                joint_vel=np.full(8, float(vels[k])))
    assert rm._viol['velocity'] == 8 * 20
    assert rm._viol['angle'] == 8 * 20
    rm.finish_episode()
    for comp in ('velocity_penalty', 'acceleration_penalty',
                 'jerk_penalty', 'joint_angle_penalty'):
        assert rm.totals[comp] == pytest.approx(0.0, abs=0.12), comp


def test_angle_buffer_partial_violation(rm):
    """角缓冲: |pos| > 限−0.05 才计违; 半违限 → score=0.5。"""
    for k in range(6):                                   # 3 步超 0.95, 3 步在 0.9
        pos = np.full(8, 0.96 if k % 2 == 0 else 0.90)
        rm.step(entered_states=(), joint_pos=pos, joint_vel=np.zeros(8))
    rm.finish_episode()
    assert rm.totals['joint_angle_penalty'] == pytest.approx(0.5, abs=1e-9)


def test_negative_components_accumulate_per_step(rm):
    total = run(rm, 1, finish=False)                     # 1 步正常(−3 步后总计 −3−2)
    for _ in range(3):
        total += rm.step(entered_states=(), joint_pos=np.zeros(8),
                         joint_vel=np.zeros(8), base_pos=-3.0)   # < -2.0 → 每步 -1
    for _ in range(2):
        total += rm.step(entered_states=(), joint_pos=np.zeros(8),
                         joint_vel=np.zeros(8), paddle_z=0.70)   # < 0.885 → 每步 -1
    assert rm.totals['base_rotate_backwards'] == pytest.approx(-3.0)
    assert rm.totals['paddle_height'] == pytest.approx(-2.0)
    assert total == pytest.approx(-5.0)


def test_paddle_orientation_ramp_penalty(rm):
    """拍面朝向缺口惩罚: 锥内(n_y≥cone_cos)不罚; 越偏线性加重, 每步结算。"""
    assert rm.orientation_w > 0, 'config 未接线 paddle_orientation_penalty'
    r = rm.step(entered_states=(), joint_pos=np.zeros(8), joint_vel=np.zeros(8),
                paddle_n_y=0.9)                                    # 锥内
    assert r == pytest.approx(0.0)
    assert rm.totals['paddle_orientation_penalty'] == pytest.approx(0.0)
    rm.step(entered_states=(), joint_pos=np.zeros(8), joint_vel=np.zeros(8),
            paddle_n_y=0.6)                                        # 偏 0.1071
    w, c = rm.orientation_w, rm.cone_cos
    assert rm.totals['paddle_orientation_penalty'] == pytest.approx(-w * (c - 0.6))
    rm.step(entered_states=(), joint_pos=np.zeros(8), joint_vel=np.zeros(8),
            paddle_n_y=-1.0)                                       # 完全背对
    assert rm.totals['paddle_orientation_penalty'] == pytest.approx(
        -w * ((c - 0.6) + (c + 1.0)))


def test_bad_collision_single_charge(rm):
    r = rm.step(entered_states=(), joint_pos=np.zeros(8), joint_vel=np.zeros(8),
                collided=True)
    assert r == pytest.approx(-1.0)
    assert rm.totals['bad_collision'] == pytest.approx(-1.0)


def test_limit_arrays_match_spec(rm):
    lim = yaml.safe_load(open(REWARD_CFG, encoding='utf-8'))['limits']
    assert lim['acceleration'] == [0.2, 0.2, 1.0, 1.0, 1.0, 1.5, 2.5, 3.0]
    assert lim['jerk'] == [0.92, 0.92, 1.76, 0.9, 0.95, 0.65, 1.5, 1.0]
    robot_lim = yaml.safe_load(open(ROBOT_CFG, encoding='utf-8'))['velocity_limits']
    assert rm.joint_vel_limits.tolist() == robot_lim


@pytest.fixture()
def env():
    e = GoogleV1Env(render=False, with_robot=True)
    yield e
    e.close()


def test_env_rewards_wired_from_robot_cfg(env):
    """env 的 RewardManager 注入真实 vel 限值(单一真相源: robot_return.yaml 不重复)。"""
    robot_lim = yaml.safe_load(open(ROBOT_CFG, encoding='utf-8'))['velocity_limits']
    assert env.reward_mgr.joint_vel_limits.tolist() == robot_lim
    assert len(env._joint_ranges) == 8
    assert all(lo < hi for lo, hi in env._joint_ranges)


def test_random_episode_reward_consistent(env):
    """随机策略整回合: 步奖励和 == episode_total, 无限值型空走/totals 缺键。"""
    env.reset(seed=1)
    reward_sum = 0.0
    for _ in range(200):
        _, r, done, _, _ = env.step(np.random.uniform(-1.0, 1.0, size=8))
        reward_sum += r
        if done:
            break
    assert env.reward_mgr.episode_total == pytest.approx(reward_sum, abs=1e-6)
    for k in env.reward_mgr.totals:
        assert np.isfinite(env.reward_mgr.totals[k]), k


def test_no_robot_env_returns_zero_reward():
    e = GoogleV1Env(render=False, with_robot=False)
    try:
        e.reset(seed=0)
        for _ in range(5):
            _, r, done, _, info = e.step(np.zeros(8))
            assert r == 0.0
            if done:
                break
    finally:
        e.close()