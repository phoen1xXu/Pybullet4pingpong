"""V5 零和对抗环境单元测试(V5_PLAN §5)。

覆盖: 54D 观测形态与分块(含轨迹采样/有效期/偏离残差)、轮流发球、零和终局奖励、飞行样本与裁判类别。
运行: archives 根下 `../../.venv311/Scripts/python.exe -m pytest src/tests/test_competitive_rally_env.py -q`
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np

from src.envs.competitive_rally_env import CompetitiveRallyEnv, make_env
from src.obs_layout import (HORIZON_MAX, LEGACY_DIM, OBS_DIM, TRAJ_DIM,
                            traj_indices)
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
        assert obs.shape == (OBS_DIM,)
        assert env.observation_space.shape == (OBS_DIM,)
        # 来球块(0:10)在基类界内; 历史块(10:30)每 5 维一行 [marker, hx, hy, lx, ly];
        # 对手块(30:33)形态正确
        # reset 即决分(发球落台后对手接空, 二跳/出界定胜负)时返回全零哨兵观测,
        # 由下一拍 step 的 _pending_terminal 分支立刻给出终局; 哨兵无界内语义。
        # 弹道取自 env.np_random(launch_ball rng, reset(seed) 播种), 该分支
        # 带随机性, 不能假设单次 reset 必然不决分。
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
    """接发方挥空后发球方的交换进历史块: 数次 reset 中至少一次历史非空。

    注: 球权交接判据加入速度方向后(见 test_opponent_whiff_...), 接发方挥空时
    球继续飞出并在 reset 内由裁判判分, 观测返回全零哨兵; 故此处查交换历史本体,
    历史分片的编码与界由 test_history_block_within_bounds_for_both_strikers 覆盖。
    """
    env = _make_env()
    try:
        saw_nonzero = False
        for i in range(3):
            env.reset(seed=5)
            if len(env._exchange_history) > 0:
                saw_nonzero = True
                break
        assert saw_nonzero, '3 次 reset 内发球方交换始终未入历史(发球交换未入账)'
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

    注: 发球位置取自 `env.np_random`(launch_ball rng), 由 `reset(seed)` 播种;
    种子列表按该口径实测标定(28/50 出拍触球, 低命中率与门禁 B 的接发错位一致)。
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
        for seed in (28, 50):
            contact_fires[0] = 0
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
            '标定种子内无回合推进到 >=1: 拍触球登记可能仍失效'
    finally:
        env.close()


def test_volley_violation_decides_loser_immediately():
    """接球方在来球首落台前触球 = volley 违例, 违例方即判负(评审补测)。

    只测裁决逻辑本身(状态驱动, 不依赖物理命中): 违例方为训练方时
    `_step_faulty` 置位(小罚), 对手违例时训练方无责。
    """
    env = _make_env()
    try:
        env.reset(seed=0)
        env._open_exchange(striker=None)   # 强制"飞行未落台"状态
        env._on_paddle_contact('A')
        assert env._point_decided
        assert env._point_outcome == 'volley'
        assert env._point_loser == 'A' and env._step_faulty
    finally:
        env.close()

    env = _make_env()
    try:
        env.reset(seed=0)
        env._open_exchange(striker=None)
        env._on_paddle_contact('B')
        assert env._point_decided
        assert env._point_outcome == 'volley'
        assert env._point_loser == 'B' and not env._step_faulty
    finally:
        env.close()


def test_whiff_no_immediate_loss_uses_physical_verdict():
    """挥空不立即判负: 等物理裁决后结算, 'missed' 仅作标签(评审 §3)。

    打桩 _swing_once(挥完未触球)与物理续跑裁决, 只验证接线: 胜负来自
    裁判裁决, outcome 标签保留 'missed', 挥空小罚保留。
    发球方设为 B(A 接发), 使 reset 不进入对手回合 —— 否则接发方挥空会让
    球飞出并在 reset 内直接判分, 短路掉本测试要验的 step 路径。
    """
    env = _make_env()
    try:
        env._episode_no = 1          # B 发球, A 接发
        env.reset(seed=0)
        env._swing_once = lambda agent, action: ('swung', None, None)

        def fake_wait():
            env._point_decided = True
            env._point_outcome = 'hit_but_out'
            env._point_loser = 'B'      # 对手球出界: 物理判训练方胜

        env._wait_point_decided = fake_wait
        obs, r, term, trunc, info = env.step(np.zeros(9))
        assert term and not trunc
        assert info['winner'] == 'A' and info['loser'] == 'B'
        assert info['outcome'] == 'missed'
        assert abs(r - (env.R_WIN + env.R_FAULTY_STRIKE)) < 1e-9
    finally:
        env.close()

    env = _make_env()
    try:
        env._episode_no = 1          # B 发球, A 接发
        env.reset(seed=0)
        env._swing_once = lambda agent, action: ('swung', None, None)

        def fake_wait():
            env._point_decided = True
            env._point_outcome = 'double_bounce'
            env._point_loser = 'A'      # 球权回本方二跳: 物理判训练方负

        env._wait_point_decided = fake_wait
        obs, r, term, trunc, info = env.step(np.zeros(9))
        assert term and not trunc
        assert info['winner'] == 'B' and info['loser'] == 'A'
        assert info['outcome'] == 'missed'
        assert abs(r - (env.R_LOSE + env.R_FAULTY_STRIKE)) < 1e-9
    finally:
        env.close()


def test_whiff_physical_continuation_loses_on_second_bounce():
    """真实物理: 训练方挥空后, 裁判空转续跑直到给出裁决(评审 §3 回归)。

    B 发球(A 接发), 发球必合法落入 A 半台(裁判 S 类); A 挥空后不立即判负,
    球在 A 半台二跳(或出台未回击)由物理裁判决出 A 负, 标签保留 'missed'。
    """
    env = CompetitiveRallyEnv(render_mode=None, verbose=False,
                              launch_config=CFG, opponent_policy=_zero_policy)
    try:
        env._episode_no = 1          # B 发球, A 接发
        obs, info = env.reset(seed=7)
        assert not env._point_decided
        env._swing_once = lambda agent, action: ('swung', None, None)
        obs, r, term, trunc, info = env.step(np.zeros(9))
        assert term and not trunc
        assert info['winner'] == 'B' and info['loser'] == 'A'
        assert info['outcome'] == 'missed'
        assert abs(r - (env.R_LOSE + env.R_FAULTY_STRIKE)) < 1e-9
    finally:
        env.close()


def test_env_factory_serializes_and_constructs(monkeypatch):
    """env 工厂必须可 pickle 往返并构造环境(多进程 spawn 回归, 评审 §2.1)。

    修复前 make_env 返回嵌套闭包, pickle.dumps 直接 AttributeError; 现为
    模块级 _make_env 的 partial, 对手(SnapshotPool)只序列化路径, 且 policy
    反序列化后 `_model`/`_vn` 占位恢复(spawn worker 首调不再 AttributeError)。
    对手惰性加载被替身打桩, 本测试只验序列化与构造链路。
    """
    import pickle
    from src.policies.snapshot_pool import SnapshotPolicy, SnapshotPool
    monkeypatch.setattr(SnapshotPolicy, '__call__',
                        lambda self, obs: np.zeros(9, dtype=np.float32))
    pool = SnapshotPool(
        [SnapshotPolicy('a.zip', 'a.vn', vn_dim=10, name='a')], snapshot_dir=None)
    factory = make_env(seed=3, opponent_policy=pool, launch_config=CFG)
    clone = pickle.loads(pickle.dumps(factory))
    env = clone()
    try:
        assert isinstance(env.env, CompetitiveRallyEnv)
        obs, info = env.reset(seed=3)
        assert obs.shape == (OBS_DIM,)
    finally:
        env.close()


def test_wait_ball_into_half_requires_inbound_velocity():
    """球权交接判据必须含速度方向: 正在飞离的球不得交回球权。

    回归: 对手挥拍失败(球未被击回)时球仍在本方半台且正在飞离, 旧判据
    `pos[1] * sign > 0` 只看位置便立即放行, 训练方拿到过期球权对着飞走的球
    挥拍, 击球点必然落在预测轨迹之外被判 missed_far_from_traj —— 对手未回击
    本该判对手负的一分变成己方失分。状态驱动(打桩球状态与物理步), 不依赖真实命中。
    """
    env = _make_env()
    try:
        env.reset(seed=0)
        env._hold_ready_all = lambda: None
        ticks = [0]
        state = {'pos': np.array([0.0, -1.0, 1.0]),
                 'vel': np.array([0.0, 3.0, 0.0])}
        env._get_ball_state = lambda: (state['pos'], state['vel'], None)

        # 球在 A 半台(y<0) 但 vy>0 = 正飞离: 必须继续等, 不得交回球权
        env._point_decided = False
        env._sim_step = lambda: ticks.__setitem__(0, ticks[0] + 1)
        ret = env._wait_ball_into_half('A')
        assert ticks[0] == env.WAIT_MAX_STEPS, \
            f'飞离球在第 {ticks[0]} 步被当作已交回球权(应等到超时): ret={ret}'
        assert env._point_decided and ret is not None

        # 球在 A 半台且 vy<0 = 正飞入: 首步即交回
        env._point_decided = False
        ticks[0] = 0
        state['vel'] = np.array([0.0, -3.0, 0.0])
        ret = env._wait_ball_into_half('A')
        assert ret is None and ticks[0] == 1, (ret, ticks[0])

        # 飞离球在等待期间由裁判裁决(球飞抵对方半台二跳等): 返回终局而非球权
        env._point_decided = False
        ticks[0] = 0
        state['vel'] = np.array([0.0, 3.0, 0.0])

        def sim_with_verdict():
            ticks[0] += 1
            if ticks[0] >= 3:
                env._point_decided = True
                env._point_outcome = 'double_bounce'
                env._point_loser = 'B'

        env._sim_step = sim_with_verdict
        assert env._wait_ball_into_half('A') == ('double_bounce', 'B')
        assert ticks[0] == 3
    finally:
        env.close()


def test_opponent_whiff_does_not_hand_stale_ball_to_trained_side():
    """对手挥空后球权不得交回训练方: 球正飞离本方半台时必须等裁判裁决。

    回归: 旧交接判据只看位置符号, A 发球后球仍在 A 半台且正飞离时立即放行,
    训练方拿到过期观测对着飞走的球挥拍, 必被判 missed_far_from_traj ——
    对手未接住本该判对手负的一分变成己方失分。修复后 reset 内等到物理裁决
    (球落对方半台后二跳/落地), 以终局而非过期观测收场。
    """
    env = _make_env()          # opponent 为全零动作: 接发必然挥空
    try:
        env._episode_no = 0    # A 发球, B 接发
        env.reset(seed=0)
        assert env._pending_terminal is not None, \
            '对手挥空后球权被交回训练方(应等裁判裁决, 以终局收场)'
        winner, outcome = env._pending_terminal
        assert winner == env.TRAINED_SIDE, (winner, outcome)
        assert outcome in ('double_bounce', 'no_return'), outcome
        obs, r, term, trunc, info = env.step(np.zeros(9))
        assert term and not trunc
        assert info['winner'] == 'A' and info['loser'] == 'B'
        assert r > 0
    finally:
        env.close()


def test_obs_layout_is_single_source_of_truth():
    """布局常量与 env 的界必须一致, 且前缀块的位置不能被人挪动。

    追加式布局是"旧快照靠前缀切片当对手"的前提: 一旦新块插到中间, 这里会响。
    """
    from src.envs.hitting_env_base import HittingEnvBase
    from src.obs_layout import (BALL_DIM, HISTORY_DIM, HORIZON_DIM,
                                OPPONENT_DIM, RESIDUAL_DIM, SIM_TIME_STEP)
    assert SIM_TIME_STEP == HittingEnvBase.SIM_TIME_STEP
    assert OBS_DIM == (BALL_DIM + HISTORY_DIM + OPPONENT_DIM
                       + TRAJ_DIM + HORIZON_DIM + RESIDUAL_DIM)
    lo = CompetitiveRallyEnv.OBS_LOW
    hi = CompetitiveRallyEnv.OBS_HIGH
    assert lo.shape == hi.shape == (OBS_DIM,)
    assert np.allclose(lo[:BALL_DIM], HittingEnvBase.OBS_LOW)
    assert np.allclose(hi[:BALL_DIM], HittingEnvBase.OBS_HIGH)
    assert np.isclose(hi[LEGACY_DIM + TRAJ_DIM], HORIZON_MAX)   # 有效期维
    assert lo[LEGACY_DIM + TRAJ_DIM + 1] == -1.0               # 残差首维哨兵


def test_trajectory_block_samples_local_coords_and_horizon():
    """轨迹块: 按固定时刻取样、短轨迹填零、有效期截到实际覆盖时长。"""
    env = _make_env()
    try:
        env.reset(seed=0)
        dt = env.SIM_TIME_STEP
        traj = [[0.0, -0.01 * i, 1.0] for i in range(200)]
        env.predicted_trajectory = traj
        blk = env._trajectory_block('A')
        assert blk.shape == (TRAJ_DIM + 1,)
        for i, k in enumerate(traj_indices(dt)):
            assert np.allclose(blk[3 * i:3 * i + 3], traj[k]), i
        assert np.isclose(blk[TRAJ_DIM], HORIZON_MAX)   # 199*dt > 0.6

        # 短轨迹: 越尾的采样点填零, 有效期回落到实际覆盖时长
        env.predicted_trajectory = traj[:30]
        blk = env._trajectory_block('A')
        assert np.allclose(blk[:3], traj[24])
        assert np.allclose(blk[3:TRAJ_DIM], 0.0)
        assert np.isclose(blk[TRAJ_DIM], 29 * dt)

        # 空轨迹与单点轨迹不抛、不越界
        env.predicted_trajectory = []
        assert np.allclose(env._trajectory_block('A'), 0.0)
        env.predicted_trajectory = [[0.0, 0.0, 1.0]]
        blk = env._trajectory_block('A')
        assert np.allclose(blk[:TRAJ_DIM], 0.0) and blk[TRAJ_DIM] == 0.0
    finally:
        env.close()


def test_trajectory_block_mirrors_for_opponent():
    """B 侧的轨迹采样走镜像坐标(与动作击球点同系, 两侧共用同一策略)。"""
    env = _make_env()
    try:
        env.reset(seed=0)
        env.predicted_trajectory = [[0.3, 0.5, 1.0]] * 200
        a = env._trajectory_block('A')
        b = env._trajectory_block('B')
        assert np.allclose(a[:3], [0.3, 0.5, 1.0])
        assert np.allclose(b[:3], [-0.3, -0.5, 1.0])
    finally:
        env.close()


def test_contact_residual_block_roundtrip():
    """残差通道: [偏离量/容差(截断), 拍面是否碰到球], 两侧互不串。

    B 侧的初值不假定为哨兵 —— reset 阶段对手就会接发挥拍并被记录。
    """
    env = _make_env()
    try:
        env.reset(seed=0)
        assert list(env._contact_residual_block('A')) == [-1.0, 0.0]
        b_before = list(env._contact_residual_block('B'))
        env._last_contact_dist = 0.06              # = 容差的一半
        env._last_swing_hit = True
        env._record_contact_residual('A', ('swung', None, None, None))
        assert np.allclose(env._contact_residual_block('A'), [0.5, 1.0])
        env._last_contact_dist = 0.24              # = 容差的两倍
        env._last_swing_hit = False
        env._record_contact_residual('A', ('fault', 'missed_far_from_traj',
                                           None, None))
        assert np.allclose(env._contact_residual_block('A'), [2.0, 0.0])
        assert list(env._contact_residual_block('B')) == b_before
    finally:
        env.close()


def test_contact_residual_survives_episode_reset():
    """残差跨集保留: 本环境一分一集, 而"瞄偏了"必然终结该集 —— 若随 rally 复位,
    刚写进去的残差会在下一拍观测生成前被清掉, 通道永远读不到拒绝信号。

    回归: 旧实现把 `_last_contact_residual` 建在 `_reset_rally_state` 里, 实测
    14 集(含 7 次 far)观测第 52-54 维恒为 [-1, 0], far 旗从未出现过 1。
    """
    env = _make_env()
    try:
        env.reset(seed=0)
        env._last_contact_dist = 0.24
        env._last_swing_hit = False
        env._record_contact_residual('A', ('swung', None, None, None))
        assert np.allclose(env._contact_residual_block('A'), [2.0, 0.0])
        env.reset(seed=1)                          # 换一集
        obs = env._generate_observation('A')
        assert np.allclose(obs[52:54], [2.0, 0.0]), \
            '残差被 rally 复位清掉了(跨集反馈通道失效)'
    finally:
        env.close()


class _FakeController:
    """只满足 `_swing_once` 调用契约的桩控制器(不碰物理)。"""

    def solve_ik(self, pos, orn):
        return np.zeros(8, dtype=np.float64)

    def get_joint_states(self):
        return np.zeros(8, dtype=np.float64), None


def _straight_traj(n=100):
    """只沿 y 变化的直线轨迹: 加 z 偏移不会把 argmin 拽走, 于是"超容差"与
    "排不下时序"两件事可以分开测。"""
    return np.stack([np.zeros(n), np.linspace(-1.30, -0.60, n),
                     np.full(n, 1.05)], axis=1)


def _diagonal_traj(n=100):
    """xy 平面斜向推进的轨迹: 抬高计划点会让"最近点"回落到更早的时刻。"""
    return np.stack([np.linspace(0.00, 0.10, n),
                     np.linspace(-0.90, -0.80, n),
                     np.linspace(1.05, 1.00, n)], axis=1)


def _stub(env, loc, idx=80, dz=0.0):
    """装预测轨迹并打桩 IK/执行, 使 `_swing_once` 只走判定逻辑。

    轨迹全在击球盒内([-1,1]×[-1.8,-0.5]×[0.85,1.5]), 裁剪不参与。
    返回 (action, 计划接触点索引)。
    """
    env.predicted_trajectory = [env._local_to_world('A', p, is_vec=False)
                                for p in loc]
    hp = loc[idx].copy()
    hp[2] += dz
    action = np.array([hp[0], hp[1], hp[2], 0.0, 1.0, 0.2, 0.0, 4.5, 0.6],
                      dtype=np.float32)
    env._get_controller = lambda agent: _FakeController()
    env._make_target_orientation = lambda *a, **k: np.array([0., 0., 0., 1.])
    env._execute_joint_interp = lambda *a, **k: None
    return action, idx


def test_far_plan_executes_swing_and_defers_to_physics():
    """超容差不再取消挥拍: 照常执行并返 'swung', 偏多少就挥多少。

    回归: 旧实现直接返 ('fault','missed_far_from_traj'), 球拍一步不动。容差是
    "拍子会不会碰到球"的代理, 而真实判据是拍-球碰撞检测 —— 代理比物理更悲观,
    且容差内再准无收益、容差外恒定判负, 回报在阈值上阶跃, 策略拿不到精度梯度。
    """
    env = _make_env()
    try:
        env.reset(seed=0)
        action, idx = _stub(env, _straight_traj(), dz=0.30)
        res = env._swing_once('A', action)
        assert res[0] == 'swung', f'超容差仍取消了挥拍: {res}'
        assert env._last_swing_far is True
        assert env._last_swing_hit is False        # 桩执行不产生碰撞
        assert env._last_contact_dist > env.CONTACT_MAX_DIST
        assert env._last_contact_idx == idx, '最近点索引未 stash, 无法排时序'
    finally:
        env.close()


def test_far_plan_with_past_nearest_point_stays_infeasible():
    """超容差且最近点已近到排不下半个挥拍时仍判 fault —— 但改判 insufficient_time。

    这是真实物理约束而非容差判罚: 最近点索引就是"球离计划点最近"的时刻, 它若
    已经过去/来不及, 硬挥只是对着空气抡。该 outcome 与 far 一样只作诊断标签,
    胜负同样交物理裁决, 不构成新的阶跃判罚。
    """
    env = _make_env()
    try:
        env.reset(seed=0)
        action, _ = _stub(env, _diagonal_traj(), dz=0.30)
        res = env._swing_once('A', action)
        assert res[0] == 'fault' and res[1] == 'missed_insufficient_time', res
    finally:
        env.close()


def test_far_aborts_swing_knob_preserves_legacy_behaviour():
    """FAR_ABORTS_SWING=True 时仍是历史行为(v3/v4 及旧 ckpt 的语义保证)。"""
    env = _make_env()
    try:
        env.reset(seed=0)
        action, _ = _stub(env, _straight_traj(), dz=0.30)
        env.FAR_ABORTS_SWING = True
        res = env._swing_once('A', action)
        assert res[0] == 'fault' and res[1] == 'missed_far_from_traj'
        assert env._last_swing_far is True
    finally:
        env.close()


def test_far_planned_miss_keeps_diagnostic_label():
    """瞄偏了且挥了没碰到: outcome 沿用 missed_far_from_traj 诊断标签, 但胜负
    仍由物理裁决(与挥空同款), 不再预先判负 —— 标签语义已从"被拒"变为"瞄得偏"。
    """
    env = _make_env()
    try:
        env._episode_no = 1          # B 发球, A 接发
        env.reset(seed=0)
        env._swing_once = lambda agent, action: ('swung', None, None)
        env._hit_happened = False
        env._last_swing_far = True

        def fake_wait():
            env._point_decided = True
            env._point_outcome = 'hit_but_out'
            env._point_loser = 'B'      # 对手球出界: 物理判训练方胜

        env._wait_point_decided = fake_wait
        obs, r, term, trunc, info = env.step(np.zeros(9))
        assert term and not trunc
        assert info['outcome'] == 'missed_far_from_traj'
        assert info['winner'] == 'A' and info['loser'] == 'B'
        assert abs(r - (env.R_WIN + env.R_FAULTY_STRIKE)) < 1e-9
    finally:
        env.close()


def test_far_fault_uses_physical_verdict():
    """远轨迹失败与挥空同款: 不立即判负, 胜负由物理裁决(两侧语义对齐)。

    回归: 该支路原为固定 `_finalize_point_step(False, outcome)`, 而对手侧同类
    失败本就不判分 —— 对手没接住的分会被判成训练方失分。
    """
    env = _make_env()
    try:
        env._episode_no = 1          # B 发球, A 接发: reset 不进入对手回合
        env.reset(seed=0)
        env._swing_once = lambda agent, action: (
            'fault', 'missed_far_from_traj', None, None)

        def fake_wait():
            env._point_decided = True
            env._point_outcome = 'hit_but_out'
            env._point_loser = 'B'      # 对手球出界: 物理判训练方胜

        env._wait_point_decided = fake_wait
        obs, r, term, trunc, info = env.step(np.zeros(9))
        assert term and not trunc
        assert info['winner'] == 'A' and info['loser'] == 'B'
        assert info['outcome'] == 'missed_far_from_traj'
        assert abs(r - (env.R_WIN + env.R_FAULTY_STRIKE)) < 1e-9
    finally:
        env.close()