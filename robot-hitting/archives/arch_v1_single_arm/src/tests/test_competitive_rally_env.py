"""V5 零和对抗环境单元测试(V5_PLAN §5)。

覆盖: 33D 观测形态与分块、轮流发球、零和终局奖励、飞行样本与裁判类别。
运行: archives 根下 `../../.venv311/Scripts/python.exe -m pytest src/tests/test_competitive_rally_env.py -q`
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np

from src.envs.competitive_rally_env import CompetitiveRallyEnv
from src.training.launch_config import LaunchConfig

CFG = LaunchConfig(serve_x_range=(-0.50, 0.50), serve_y_range=(-0.70, -0.40))


def _scripted(obs, env=None):
    """简单回球器: 击球点跟随来球落点 x, 朝对手半台中部挥。"""
    o = np.asarray(obs, dtype=np.float64)
    hp = np.array([0.3 * o[0], -0.8, 1.05])
    return np.array([hp[0], hp[1], hp[2], 0.0, 1.0, 0.2, 0.0, 4.5, 0.6],
                    dtype=np.float32)


def _zero_policy(obs):
    """全零动作: 必然挥空(失误), 用于验证不依赖命中的裁判/记账行为。"""
    return np.zeros(9, dtype=np.float32)


def _deep_pick(obs, env, agent=None):
    """取预测轨迹上最深可及点挥拍(局部坐标)。可行性检查必过、挥拍真实执行,
    使发球在挥拍期间落台并触发裁判事件; 命中率不保证(测试只依赖事件发生)。"""
    agent = agent if agent is not None else env.current_agent
    traj = env.predicted_trajectory
    if not traj or len(traj) < 3:
        return np.zeros(9, dtype=np.float32)
    t = np.asarray(traj)
    loc = np.array([env._world_to_local(agent, p[:3]) for p in t])
    half_swing = int(round((env.SWING_DURATION / 2) / env.SIM_TIME_STEP))
    min_appr = int(round(env.APPROACH_MIN_TIME / env.SIM_TIME_STEP))
    cand = np.where((loc[:, 1] > -1.2) & (loc[:, 1] < -0.45) &
                    (loc[:, 2] > 0.78) & (loc[:, 2] < 1.25))[0]
    if len(cand) == 0:
        return np.zeros(9, dtype=np.float32)
    feasible = cand[cand >= half_swing + min_appr]
    if len(feasible) == 0:
        return np.zeros(9, dtype=np.float32)
    hp = loc[int(feasible[-1])]
    return np.array([hp[0], hp[1], hp[2], 0.0, 1.0, 0.2, 0.0, 4.5, 0.6],
                    dtype=np.float32)


def _make_env(opponent_policy=None):
    if opponent_policy is None:
        opponent_policy = _zero_policy
    return CompetitiveRallyEnv(render_mode=None, verbose=False,
                               launch_config=CFG, opponent_policy=opponent_policy)


def test_obs_blocks_and_bounds():
    env = _make_env()
    try:
        obs, info = env.reset(seed=0)
        assert obs.shape == (33,)
        assert env.observation_space.shape == (33,)
        # 来球块(0:10)在基类界内; 历史块(10:30)每 5 维一行 [marker, hx, hy, lx, ly];
        # 对手块(30:33)形态正确
        # reset 即决分(发球落台后对手接空, 二跳/出界定胜负)时返回全零哨兵观测,
        # 由下一拍 step 的 _pending_terminal 分支立刻给出终局; 哨兵无界内语义。
        # 弹道取自全局 np.random, 该分支带随机性, 不能假设单次 reset 必然不决分。
        sentinel = env._point_decided and np.allclose(obs, 0.0)
        if not sentinel:
            assert np.all(obs[:10] >= env.OBS_LOW[:10] - 1e-5)
            assert np.all(obs[:10] <= env.OBS_HIGH[:10] + 1e-5)
        rows = obs[10:30].reshape(-1, 5)
        for row in rows:
            if np.allclose(row, 0.0, atol=1e-6):
                continue
            assert row[0] in (0.0, 1.0), row
            assert np.all(np.isfinite(row[1:])), row
        assert env._exchange_history.maxlen == env.HISTORY_WINDOW
        assert obs[32] in (0.0, 1.0)
    finally:
        env.close()


def test_serve_alternates_across_episodes():
    env = _make_env()
    try:
        env.reset(seed=1)
        s0 = env._serve_agent
        env.reset(seed=1)
        s1 = env._serve_agent
        assert s0 != s1, (s0, s1)
    finally:
        env.close()


def test_episodes_end_with_zero_sum_terminal():
    """无论谁赢, 终局奖励必须落在 ±1(+ε 过程项), 且 winner/loser 互补。"""
    env = _make_env()
    try:
        for _ in range(2):
            obs, _ = env.reset(seed=0)
            seen = None
            for _ in range(40):
                act = (np.zeros(9, dtype=np.float32)
                       if np.allclose(obs, 0.0) else _scripted(obs))
                obs, r, term, trunc, info = env.step(act)
                if term:
                    assert abs(r) >= 0.98, r
                    assert info['winner'] in ('A', 'B')
                    assert info['loser'] == ('B' if info['winner'] == 'A'
                                             else 'A')
                    seen = info['outcome']
                    break
                if trunc:
                    seen = info['outcome']
                    break
            assert seen is not None, '回合未在 40 步内结束'
    finally:
        env.close()


def test_flight_log_classifies_physically():
    """裁判飞行样本: 类别词表合法, 且真实挥拍使发球落台, 必然产生 S 类样本。"""
    env = _make_env(opponent_policy=lambda obs: _deep_pick(obs, env,
                                                           env.OPPONENT_SIDE))
    try:
        obs, _ = env.reset(seed=3)
        for _ in range(20):
            act = (np.zeros(9, dtype=np.float32) if np.allclose(obs, 0.0)
                   else _deep_pick(obs, env, env.TRAINED_SIDE))
            obs, r, term, trunc, info = env.step(act)
            if term or trunc:
                break
        classes = [f['class'] for f in env.flight_log if f['class'] is not None]
        assert len(classes) >= 1, classes
        assert all(c in ('S', 'N', 'O', 'L') for c in classes)
    finally:
        env.close()


def test_history_block_fills_after_exchanges():
    """接发方挥空后发球方的交换进历史块: 数次 reset 中至少一次观测到非空历史。"""
    env = _make_env()
    try:
        saw_nonzero = False
        for i in range(3):
            obs, _ = env.reset(seed=5)
            if not np.allclose(obs[10:30], 0.0, atol=1e-6):
                saw_nonzero = True
                break
        assert saw_nonzero, '3 次 reset 内历史块始终全零(发球交换未入账)'
    finally:
        env.close()


def test_history_block_within_bounds_for_both_strikers():
    """历史块按击球方局部系表达后, 两侧条目(击球点在己方/落点在对方)都应在观测界内。

    回归: 此前条目按观测者系变换, 对手为击球方的条目 hy/ly 越界被裁剪成常数,
    抹掉对手落点信息。现改为击球方系, 界(_HIST 口径)对两侧条目均成立。
    """
    env = _make_env()
    try:
        env.reset(seed=0)
        env._exchange_history.clear()
        # A 击球: 击球点在 A 半台(世界 -y), 落在 B 半台(世界 +y)
        env._exchange_history.append({
            'striker': 'A',
            'hit': np.array([0.20, -0.80, 1.00], dtype=np.float32),
            'land': np.array([-0.10, 0.75, 0.78], dtype=np.float32)})
        # B 击球: 击球点在 B 半台(世界 +y), 落在 A 半台(世界 -y)
        env._exchange_history.append({
            'striker': 'B',
            'hit': np.array([-0.15, 0.85, 1.00], dtype=np.float32),
            'land': np.array([0.05, -0.70, 0.78], dtype=np.float32)})
        for viewer in ('A', 'B'):
            block = env._history_block(viewer)
            lo = env.OBS_LOW[10:10 + len(block)]
            hi = env.OBS_HIGH[10:10 + len(block)]
            oob = np.where((block < lo - 1e-4) | (block > hi + 1e-4))[0]
            assert oob.size == 0, (viewer, oob.tolist(), block[oob], lo[oob], hi[oob])
    finally:
        env.close()


def test_hit_detection_registers_contact_and_continues_rally():
    """拍触球必须被登记并推进回合(碰撞事件竞态回归)。

    此前裁判 `_referee_tick` 先于挥拍 watch 路径消费碰撞转变事件并丢弃拍触球,
    导致活回合中 `_hit_happened` 恒为假、`_on_paddle_contact` 从不触发、
    `rally_count` 恒 0。修复后拍触球事件由裁判暂存、经 `_poll_collision_event`
    返还 watch 路径。本测试用固定种子(确定性仿真, 同 gate A 约定)断言至少
    一个回合出现登记的拍触球且 `rally_count` 推进到 >=1。

    注: 发球位置取自全局 `np.random`(launch_ball), 不由 `reset(seed)` 的
    gymnasium RNG 控制, 故每集前显式 `np.random.seed`, 与 gate A 同款处理。
    """
    env = CompetitiveRallyEnv(render_mode=None, verbose=False, launch_config=CFG)
    env.opponent_policy = lambda obs: _deep_pick(obs, env, env.OPPONENT_SIDE)
    trained = lambda obs: _deep_pick(obs, env, env.TRAINED_SIDE)
    contact_fires = [0]
    orig_cb = env._on_paddle_contact

    def counted_cb(agent):
        contact_fires[0] += 1
        return orig_cb(agent)

    env._on_paddle_contact = counted_cb
    max_rally = 0
    try:
        for seed in (31, 34, 65, 70, 77):
            contact_fires[0] = 0
            np.random.seed(seed)
            obs, _ = env.reset(seed=seed)
            done, steps = False, 0
            while not done and steps < 40:
                act = (np.zeros(9, dtype=np.float32) if np.allclose(obs, 0.0)
                       else trained(obs))
                obs, r, term, trunc, info = env.step(act)
                done = term or trunc
                steps += 1
            max_rally = max(max_rally, env.rally_count)
            if env.rally_count >= 1:
                assert contact_fires[0] >= 1, \
                    'rally 推进但 _on_paddle_contact 未触发'
                break
        assert max_rally >= 1, \
            '5 个固定种子内无回合推进到 >=1: 拍触球登记可能仍失效'
    finally:
        env.close()