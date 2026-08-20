# src/v2/tests/test_env_smoke.py
"""GoogleV1Env 骨架冒烟: 发球→事件→状态机→终局的整链(无机器人, 无奖励/动作)。

随机性由 seed 固定; 断言的只是"回合总能终结、事件确实产生、状态机语义闭合"。
"""
import pytest

from src.v2.env import GoogleV1Env, CONFIG_DIR


def run_episode(seed):
    env = GoogleV1Env(render=False, with_robot=False)   # urdf_dir 默认 assets/(规格 §2)
    env.reset(seed=seed)
    events_seen = []
    final = None
    try:
        for _ in range(env.max_episode_steps):
            _, _, done, _, info = env.step()
            events_seen.extend(info.get('events') or [])
            if done:
                final = info
                break
        return final, events_seen, env.state_machine.state
    finally:
        env.close()


@pytest.mark.parametrize('seed', [7, 42, 20260818])
def test_episode_terminates_with_semantic_outcome(seed):
    final, events, state = run_episode(seed)
    assert final is not None, f"seed={seed} 上限步数(2.0s)内未终结"
    assert final['outcome'] in ('DONE_P1_LOSEPOINT', 'DONE_P1_WINPOINT'), final
    assert events, f"seed={seed} 全程无任何接触事件, 物理通路应已失效"
    # 发球至少发生一次本体侧弹起(正常起手), 或已判输(坏球)
    assert state.startswith('DONE_') or state in ('P1_TABLE', 'P1_PADDLE', 'P1_NET', 'P2_TABLE'), state


def test_no_robot_always_lose():
    """无机器人挡拍 → 无论球打到哪, 结果必为 LOSEPOINT。"""
    for seed in (7, 42):
        final, _, _ = run_episode(seed)
        assert final['outcome'] == 'DONE_P1_LOSEPOINT', final


def test_timeout_after_p2_table_is_win():
    """球已合法落对方台(P2_TABLE)后无新事件 → 超时兜底必须判 WIN, 不得误判 LOSE。"""
    env = GoogleV1Env(render=False, with_robot=False)
    try:
        env.reset(seed=1)
        for ev in ('TABLE_ARM', 'PADDLE_ARM', 'TABLE_OPP'):
            env.state_machine.transition(ev)
        assert env.state_machine.state == 'P2_TABLE'
        env.step_count = env.max_episode_steps - 1
        env.pb.removeBody(env.ball_id, physicsClientId=env.cid)
        env.ball_id = None                       # 此后不再有任何接触事件
        _, _, done, _, info = env.step()
        assert done, '步数耗尽必须终结'
        assert info['outcome'] == 'DONE_P1_WINPOINT', info
    finally:
        env.close()


def test_reset_starts_clean():
    env = GoogleV1Env(render=False, with_robot=False)
    try:
        info = env.reset(seed=1)
        assert env.state_machine.state == 'P1_LAUNCH'
        assert not env.state_machine.is_terminal
    finally:
        env.close()


# ---------- 决策频率(hz)参数化 ----------

def test_hz_derives_clock_quantities():
    """hz 是单一旋钮: 改一处, 子步数/超时步数/步长全联动(2.0s 超时语义不变)。"""
    from src.v2 import clock
    cases = {20: (0.05, 50, 40), 40: (0.025, 25, 80), 100: (0.01, 10, 200)}
    for hz, (dt, sub, mes) in cases.items():
        env = GoogleV1Env(render=False, with_robot=False, hz=hz)
        try:
            assert env.dt_step == pytest.approx(dt)
            assert env.substeps == sub, f'hz={hz} substeps'
            assert env.max_episode_steps == mes, f'hz={hz} max_episode_steps'
            assert env.hz == hz
        finally:
            env.close()
    env = GoogleV1Env(render=False, with_robot=False)
    try:
        assert env.hz == clock.ENV_HZ, '缺省 hz 必须跟随 clock.ENV_HZ'
    finally:
        env.close()


def test_hz_changes_timeout_semantics_kept_2s():
    """实际步进: hz=20 与 hz=40 在相同仿真时长里, 步数按比例翻倍(超时语义 2.0s)。"""
    envs = []
    try:
        for hz in (20, 40):
            env = GoogleV1Env(render=False, with_robot=False, hz=hz)
            envs.append(env)
            env.reset(seed=3, options={'serve_check': False})
            for _ in range(env.max_episode_steps):
                _, _, done, _, _ = env.step()
                if done:
                    break
            # 无机器人且无效发球会离线坠地 → 终局在球事件而非超时; 这里只验时钟量纲
            assert abs(env.sim_t - env.step_count * env.dt_step) < 1e-9
        assert envs[1].step_count >= envs[0].step_count * 2 - 2   # 同物理流程, 40Hz 步数 ≈ 2 倍
    finally:
        for env in envs:
            env.close()