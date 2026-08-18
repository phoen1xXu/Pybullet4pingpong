# src/v2/tests/test_state_machine.py
"""状态机纯逻辑测试: 全部胜利/失败序列 + 回退规则 + 终态保持 + config 完整性。"""
import os

import pytest

from src.v2.state_machine import StateMachine, FALLBACK_STATE
from src.v2.env import CONFIG_DIR

WIN = 'DONE_P1_WINPOINT'
LOSE = 'DONE_P1_LOSEPOINT'


def make_sm():
    return StateMachine.from_yaml(os.path.join(CONFIG_DIR, 'state_machine_return.yaml'))


def run_seq(sm, events):
    out = []
    for ev in events:
        out.append(sm.transition(ev))
    return sm, out


# ---------- 两条胜利序列(论文 REF §3.2) ----------

def test_win_sequence_direct_hit():
    sm = make_sm()
    sm, steps = run_seq(sm, ['TABLE_ARM', 'PADDLE_ARM', 'TABLE_OPP'])
    assert steps == ['P1_TABLE', 'P1_PADDLE', 'P2_TABLE']
    assert not sm.is_terminal                     # P2_TABLE 待下一事件落定
    sm.transition('GROUND')
    assert sm.state == WIN and sm.outcome == WIN


def test_win_sequence_net_variant():
    sm = make_sm()
    sm, steps = run_seq(sm, ['TABLE_ARM', 'PADDLE_ARM', 'NET', 'TABLE_OPP'])
    assert steps == ['P1_TABLE', 'P1_PADDLE', 'P1_NET', 'P2_TABLE']
    sm.transition('NET')
    assert sm.outcome == WIN


# ---------- 失利序列 ----------

@pytest.mark.parametrize('events', [
    ['GROUND'],                       # 发球没过网落地
    ['NET'],                          # 发球撞网
    ['TABLE_OPP'],                    # 发球落对方半台
    ['PADDLE_ARM'],                   # 发球直接打机器人拍(坏球)
    ['TABLE_ARM', 'TABLE_ARM'],       # 本侧台弹两次(漏接双弹)
    ['TABLE_ARM', 'TABLE_OPP'],       # 弹起后直接过网未被击
    ['TABLE_ARM', 'PADDLE_ARM', 'TABLE_ARM'],   # 回球落本侧(短球)
    ['TABLE_ARM', 'PADDLE_ARM', 'GROUND'],      # 回球落地
    ['TABLE_ARM', 'PADDLE_ARM', 'NET', 'NET'],  # 触网后二次触网且未过
    ['TABLE_ARM', 'PADDLE_ARM', 'NET', 'TABLE_ARM'],  # 触网后落回本侧
    ['TABLE_ARM', 'PADDLE_ARM', 'NET', 'GROUND'],
    ['ROBOT_BODY'],                     # 发球直接砸机器人身体
    ['TABLE_ARM', 'PADDLE_ARM', 'ROBOT_BODY'],   # 回球误打身体(非拍)
])
def test_lose_sequences(events):
    sm = make_sm()
    sm, _ = run_seq(sm, events)
    assert sm.is_terminal and sm.outcome == LOSE, f"{events} 应为 LOSEPOINT, 实际 {sm.state}"


def test_unknown_event_falls_back_to_lose():
    sm = make_sm()
    sm.transition('ROCKET_LAUNCH')                # config 未枚举的事件
    assert sm.outcome == LOSE


def test_terminal_sticky():
    sm = make_sm()
    run_seq(sm, ['TABLE_ARM', 'PADDLE_ARM', 'TABLE_OPP'])
    sm.transition('GROUND')
    sm.transition('TABLE_ARM')                    # 终态后再喂事件
    assert sm.outcome == WIN and sm.state == WIN


def test_reset_clears_state():
    sm = make_sm()
    run_seq(sm, ['TABLE_ARM', 'PADDLE_ARM'])
    assert sm.state == 'P1_PADDLE'
    sm.reset()
    assert sm.state == 'P1_LAUNCH' and not sm.is_terminal


# ---------- config 完整性(防配置自伤) ----------

def test_config_integrity():
    sm = make_sm()
    with open(os.path.join(CONFIG_DIR, 'state_machine_return.yaml'), encoding='utf-8') as f:
        import yaml
        cfg = yaml.safe_load(f)
    states, events, trans = set(cfg['states']), set(cfg['events']), cfg['transitions']
    targets = {v for m in trans.values() for v in m.values()}
    assert targets <= states, f"迁移目标不在 states 里: {targets - states}"
    assert set(trans) <= states, f"入键不在 states 里: {set(trans) - states}"
    for st, m in trans.items():
        unknown = set(m) - events
        assert not unknown, f"state={st} 引用了未声明事件 {unknown}"
    assert FALLBACK_STATE in states
    for st in states:
        if st not in trans:
            continue                                # 终态无需迁移表
    assert 'DONE_P1_WINPOINT' not in trans and 'DONE_P1_LOSEPOINT' not in trans