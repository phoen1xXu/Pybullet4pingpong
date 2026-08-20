# src/v2/tests/test_env_robot.py
"""随机策略冒烟(带机器人): 关节速度控制链路 → 球事件 → 终局闭合。

覆盖 P1 动作管线: 8 维 ±1 动作 → clip → vel_limit 缩放 → VELOCITY_CONTROL → 物理步。
200 集全量统计见 tools/smoke_random_policy.py(本文件只做 pytest 集成冒烟)。
"""
import numpy as np
import pytest

from src.v2.env import GoogleV1Env

SEEDS = [0, 1, 42]


def run_episode(seed):
    env = GoogleV1Env(render=False, with_robot=True)
    env.reset(seed=seed)
    n_steps = 0
    hit_paddle = False
    final = None
    try:
        for _ in range(env.max_episode_steps):
            a = np.random.uniform(-1.0, 1.0, size=8)
            _, _, done, _, info = env.step(a)
            n_steps += 1
            hit_paddle = hit_paddle or any('PADDLE_ARM' == e for e in (info.get('events') or []))
            if done:
                final = info
                break
        return final, n_steps, hit_paddle
    finally:
        env.close()


@pytest.mark.parametrize('seed', SEEDS)
def test_random_policy_with_robot_runs_to_end(seed):
    # 命中率/终局统计交给 tools/smoke_random_policy.py (200 集口径), 这里只验链路闭合
    final, n_steps, _hit = run_episode(seed)
    assert final is not None, f'seed={seed} 上限步数(2.0s)内未终结'
    assert final['outcome'] in ('DONE_P1_WINPOINT', 'DONE_P1_LOSEPOINT'), final
    assert 1 <= n_steps <= 80


def test_robot_control_caches():
    """关节名全部匹配 + 限速 8 维 + 驱动力非零(动作管线前置条件)。"""
    env = GoogleV1Env(render=False, with_robot=True)
    try:
        env.reset(seed=1)
        assert len(env._joint_idx) == 8
        assert env._vel_limits.shape == (8,)
        assert all(f > 0 for f in env._joint_force)
    finally:
        env.close()


def test_random_policy_moves_robot_joints():
    """随机策略 50 步后关节必须离开初始位姿(防控制链路静默失效)。

    初始位姿取 env._initial_joint_pos(可非零, configs/robot_return.yaml), 判据为
    相对初始位的位移而非绝对离 0 距离(否则非零初始姿态会让本测试恒真失真)。"""
    env = GoogleV1Env(render=False, with_robot=True)
    try:
        env.reset(seed=7)
        start = np.array([env.pb.getJointState(env.robot_id, i, physicsClientId=env.cid)[0]
                          for i in env._joint_idx])
        for _ in range(50):
            try:
                env.step(np.random.uniform(-1.0, 1.0, size=8))
            except RuntimeError:
                break                    # 回合提前终局(20Hz 下球飞行 ~0.5-1s 即落定), 位移判据已在终局前验证
        moved = [abs(env.pb.getJointState(env.robot_id, i, physicsClientId=env.cid)[0] - s) > 1e-3
                 for i, s in zip(env._joint_idx, start)]
        assert any(moved), '随机策略 50 步后无关节离开初始位姿, 控制链路未生效'
    finally:
        env.close()


# ---------- 手动几何自碰撞(URDF_USE_SELF_COLLISION 关闭后) ----------

def test_self_collision_resting_pairs_tolerated():
    """复位后 '既有重叠对' 被快照容忍: rail↔slider、拍堆叠等设计性接触不判坏。"""
    env = GoogleV1Env(render=False, with_robot=True)
    try:
        env.reset(seed=0)
        assert env._resting_pairs, '复位快照应为非空(默认姿态存在设计性重叠)'
        assert env._robot_collision() is False
    finally:
        env.close()


def test_self_collision_new_pairs_flagged():
    """真实新出现的非 j3/j4 自重叠必须触发 bad_collision。

    复现探针结果: j7/j8(可控索引 6/7)= -3.0 时 link5↔拍 link(10-14) 重叠,
    该对不在复位快照、也不在排除集 {6,7}(j3/j4 child link)。"""
    env = GoogleV1Env(render=False, with_robot=True)
    try:
        env.reset(seed=0)
        pb, cid = env.pb, env.cid
        for j, x in ((env._joint_idx[6], -3.0), (env._joint_idx[7], -3.0)):
            pb.resetJointState(env.robot_id, j, x, physicsClientId=cid)
        for _ in range(5):
            pb.stepSimulation(physicsClientId=cid)
        new_pairs = env._self_overlap_pairs() - env._resting_pairs
        assert new_pairs, 'j7/j8=-3.0 未产生新自碰撞对(几何探针已确认应触发)'
        assert any(8 in frozenset(p) for p in new_pairs), new_pairs   # link5 ↔ 拍
        assert not (new_pairs & {frozenset((a, b)) for a in (6, 7) for b in range(-1, 15)}
                    ), '新对不得涉及排除的 j3/j4 link(6/7)'
        assert env._robot_collision() is True
    finally:
        env.close()


def test_self_overlap_detail_dedup_single_orientation():
    """getClosestPoints 对同一 link 对正反报两次(5,13)与(13,5), 明细必须只出一对,
    否则可视化会在同一位置叠两张字。"""
    env = GoogleV1Env(render=False, with_robot=True)
    try:
        env.reset(seed=0)
        pb, cid = env.pb, env.cid
        for j, x in ((env._joint_idx[6], -3.0), (env._joint_idx[7], -3.0)):
            pb.resetJointState(env.robot_id, j, x, physicsClientId=cid)
        for _ in range(5):
            pb.stepSimulation(physicsClientId=cid)
        detail = env._self_overlap_detail()
        keys = [frozenset((a, b)) for a, b, _d, _pa, _pb in detail]
        assert len(keys) == len(set(keys)), '明细含正反重复对, 可视化会叠字'
        assert len(detail) == len(env._self_overlap_pairs()), '明细与 pair 集合数量不一致'
    finally:
        env.close()


def test_self_collision_folded_j3j4_tolerated():
    """旧'穿透配置'折叠位姿判 False 是正确语义: 其重叠对全是设计性对(rail↔y_slider,
    handle↔rubber 堆叠), 落在复位快照内被容忍; j3/j4 折叠不触发误报(纠偏记录 §5)。"""
    env = GoogleV1Env(render=False, with_robot=True)
    try:
        env.reset(seed=0)
        folded = [0.274, -0.921, -3.672, -1.936, 0.078, 3.302, 0.427, 2.754]
        pb, cid = env.pb, env.cid
        for j, x in zip(env._joint_idx, folded):
            pb.resetJointState(env.robot_id, j, x, physicsClientId=cid)
        for _ in range(5):
            pb.stepSimulation(physicsClientId=cid)
        assert env._robot_collision() is False
    finally:
        env.close()


# ---------- 碰撞软惩罚(2026-08-20 决议): 不再即刻终结, 持续碰撞兜底 ----------

def test_collision_no_longer_terminates_immediately():
    """软碰撞: 触发自碰的回合在 grace 内不 done, 每步仍扣 -1(惩罚梯度可穿透碰撞区)。"""
    env = GoogleV1Env(render=False, with_robot=True, latency=False, randomize=False)
    try:
        env.reset(seed=0)
        pb, cid = env.pb, env.cid
        for j, x in ((env._joint_idx[6], -3.0), (env._joint_idx[7], -3.0)):
            pb.resetJointState(env.robot_id, j, x, physicsClientId=cid)
        for _ in range(5):
            pb.stepSimulation(physicsClientId=cid)
        assert env._robot_collision() is True      # 探针预置重叠
        r0 = env.reward_mgr.totals['bad_collision']
        for k in range(10):                        # 10 步 < grace 20
            _, _r, done, _, _ = env.step(np.zeros(8))
            assert done is False, f'软碰撞不应在 grace 内终结 (step {k})'
        assert env.reward_mgr.totals['bad_collision'] < r0 - 1.5   # 每步 -1 累计
    finally:
        env.close()


def test_sustained_collision_aborts_after_grace():
    """持续碰撞 ≥ collision_grace_steps 连续步 → 兜底终结并固判负(防永久互穿)。"""
    env = GoogleV1Env(render=False, with_robot=True, latency=False, randomize=False,
                      collision_grace_steps=5)
    try:
        env.reset(seed=0)
        pb, cid = env.pb, env.cid
        for j, x in ((env._joint_idx[6], -3.0), (env._joint_idx[7], -3.0)):
            pb.resetJointState(env.robot_id, j, x, physicsClientId=cid)
        for _ in range(5):
            pb.stepSimulation(physicsClientId=cid)
        done, steps, info = False, 0, {}
        for _ in range(30):
            _, _, d, _, info = env.step(np.zeros(8))
            steps += 1
            if d:
                done = True
                break
        assert done is True, '持续碰撞必须在 grace 后终结'
        assert steps >= 5
        assert info['outcome'] == 'DONE_P1_LOSEPOINT'
    finally:
        env.close()


# ---------- 重力补偿伺服(GravityCompensatedServo, 速度动作语义) ----------

def test_servo_zero_target_no_gravity_droop():
    """零速度目标 2s 物理时间: 重力补偿必须消除原 VELOCITY_CONTROL 的下坠
    (修复前实测末端 j4-j7 0.8s 下坠 0.024-0.035 rad)。"""
    env = GoogleV1Env(render=False, with_robot=True, latency=False, randomize=False)
    try:
        env.reset(seed=0)
        pb, cid = env.pb, env.cid
        start = np.array([pb.getJointState(env.robot_id, i, physicsClientId=cid)[0]
                          for i in env._joint_idx])
        for _ in range(2000):                            # 2s × 1ms 子步, 目标保持零
            env._apply_control()
            pb.stepSimulation(physicsClientId=cid)
        droop = np.abs(np.array([pb.getJointState(env.robot_id, i, physicsClientId=cid)[0]
                                 for i in env._joint_idx]) - start)
        assert droop.max() < 1e-3, f'零目标下坠 {droop.max():.4f} rad(应 ≈0)'
    finally:
        env.close()


def test_servo_tracks_velocity_command():
    """速度指令经 _send_action_now 下发: 0.45s 后 j6 稳态速度跟踪目标(3 rad/s)。

    同时隐式验证: TORQUE_CONTROL 叠加在 VELOCITY 马达上的混合实现有效
    (纯 torque 会被默认马达钉住、纯 vc 会下坠, 二者都曾造成跟踪失败)。"""
    env = GoogleV1Env(render=False, with_robot=True, latency=False, randomize=False)
    try:
        env.reset(seed=0)
        pb, cid = env.pb, env.cid
        jid = env._joint_idx[6]
        q0 = pb.getJointState(env.robot_id, jid, physicsClientId=cid)[0]
        vt = np.zeros(8); vt[6] = 3.0
        env._send_action_now(vt)
        for _ in range(450):                             # 0.45s
            env._apply_control()
            pb.stepSimulation(physicsClientId=cid)
        q1 = pb.getJointState(env.robot_id, jid, physicsClientId=cid)[0]
        v1 = pb.getJointState(env.robot_id, jid, physicsClientId=cid)[1]
        assert abs(v1 - 3.0) < 0.05, f'j6 稳态速度 {v1:.3f} 未跟踪 3 rad/s'
        assert abs((q1 - q0) - 3.0 * 0.45) < 0.05, f'j6 位移 {q1 - q0:.4f} != 1.35'
    finally:
        env.close()