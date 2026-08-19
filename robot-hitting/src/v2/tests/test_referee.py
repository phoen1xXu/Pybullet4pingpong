# src/v2/tests/test_referee.py
"""裁判接触事件测试(物理): 台面/网/地/拍分类 + 上升沿锁存。

用 DIRECT 模式脚本化摆球位置, 逐类验证事件产出与防抖。
"""
import os

import numpy as np
import pybullet as p
import pybullet_data
import pytest

from src.v2.referee import Referee
from src.v2.ball import TABLE_TOP_Z
from src.v2.env import ASSET_DIR


@pytest.fixture()
def env():
    pb = p
    cid = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=cid)
    p.setGravity(0, 0, -9.81, physicsClientId=cid)
    p.setTimeStep(1 / 240, physicsClientId=cid)
    plane = p.loadURDF('plane.urdf', physicsClientId=cid)
    table = p.loadURDF(os.path.join(ASSET_DIR, 'table', 'pingpong_table5.urdf'),
                       basePosition=[0, 0, 0], useFixedBase=True, physicsClientId=cid)
    yield pb, cid, plane, table
    p.disconnect(cid)


def place_ball(pb, cid, xyz, urdf=os.path.join(ASSET_DIR, 'ball', 'urdf', 'ball.urdf')):
    bid = p.loadURDF(urdf, basePosition=xyz, physicsClientId=cid)
    p.changeDynamics(bid, -1, restitution=0.9, lateralFriction=0.1,
                     linearDamping=0.0, angularDamping=0.0, physicsClientId=cid)
    return bid


def settle(pb, n=30):
    for _ in range(n):
        p.stepSimulation()


def test_table_arm_side(env):
    pb, cid, plane, table = env
    ref = Referee(pb, table, plane, cid=cid)
    bid = place_ball(pb, cid, [0.3, -1.0, TABLE_TOP_Z + 0.04])
    event = None
    for _ in range(60):
        settle(pb, 1)
        evs = ref.step(bid)
        if evs:
            event = evs[0]
            break
    assert event == 'TABLE_ARM', f"实际 {event}"
    p.removeBody(bid, physicsClientId=cid)


def test_table_opp_side(env):
    pb, cid, plane, table = env
    ref = Referee(pb, table, plane, cid=cid)
    bid = place_ball(pb, cid, [0.3, +0.6, TABLE_TOP_Z + 0.04])
    event = None
    for _ in range(60):
        settle(pb, 1)
        evs = ref.step(bid)
        if evs:
            event = evs[0]
            break
    assert event == 'TABLE_OPP', f"实际 {event}"
    p.removeBody(bid, physicsClientId=cid)


def test_table_side_link_mapping(env):
    """表侧分类按链路名: table_link_1(=+y 半台)→TABLE_OPP, table_link_2(−y)→TABLE_ARM。"""
    pb, cid, plane, table = env
    ref = Referee(pb, table, plane, cid=cid)
    idx = {pb.getJointInfo(table, i, physicsClientId=cid)[12].decode(): i
           for i in range(pb.getNumJoints(table, physicsClientId=cid))}
    assert 'table_link_1' in idx and 'table_link_2' in idx
    assert ref._table_side_kind[idx['table_link_1']] == 'TABLE_OPP'
    assert ref._table_side_kind[idx['table_link_2']] == 'TABLE_ARM'


def test_classify_both_halves_prefers_arm(env):
    """同一步同时触两半台(压中线, 无网接触——物理上被网遮罩, 故用接触列表直测) →
    确定性判 TABLE_ARM, 不依赖接触列表顺序。"""
    pb, cid, plane, table = env
    ref = Referee(pb, table, plane, cid=cid)
    idx = {pb.getJointInfo(table, i, physicsClientId=cid)[12].decode(): i
           for i in range(pb.getNumJoints(table, physicsClientId=cid))}
    fake = [
        (1, 999, table, -1, idx['table_link_1'], (0.0, 0.003, 0.78), (0.0, 0.003, 0.78), (0, 0, 1), 0.0, 0.0),
        (1, 999, table, -1, idx['table_link_2'], (0.0, -0.003, 0.78), (0.0, -0.003, 0.78), (0, 0, 1), 0.0, 0.0),
    ]
    bid = place_ball(pb, cid, [0.3, -1.0, TABLE_TOP_Z + 0.04])
    orig = pb.getContactPoints
    pb.getContactPoints = lambda *a, **k: fake
    try:
        assert ref.step(bid) == ['TABLE_ARM'], '两半台同触应按 TABLE_ARM 确定性判定'
    finally:
        pb.getContactPoints = orig
    p.removeBody(bid, physicsClientId=cid)


def test_net_event(env):
    pb, cid, plane, table = env
    ref = Referee(pb, table, plane, cid=cid)
    bid = place_ball(pb, cid, [0.3, 0.0, TABLE_TOP_Z + 0.14])   # 网平面, 网顶之下
    event = None
    for _ in range(60):
        settle(pb, 1)
        evs = ref.step(bid)
        if evs:
            event = evs[0]
            break
    assert event == 'NET', f"实际 {event}"
    p.removeBody(bid, physicsClientId=cid)


def test_ground_event(env):
    pb, cid, plane, table = env
    ref = Referee(pb, table, plane, cid=cid)
    bid = place_ball(pb, cid, [0.3, -3.0, 0.10])
    event = None
    for _ in range(60):
        settle(pb, 1)
        evs = ref.step(bid)
        if evs:
            event = evs[0]
            break
    assert event == 'GROUND', f"实际 {event}"
    p.removeBody(bid, physicsClientId=cid)


def test_paddle_event(env):
    pb, cid, plane, table = env
    robot = p.loadURDF(os.path.join(ASSET_DIR, 'combined_robot_paddle', 'urdf',
                                    'combined_robot_paddle.urdf'),
                       basePosition=[0, -2.5, 0], useFixedBase=True, physicsClientId=cid)
    assert robot >= 0, '机器人 URDF 加载失败'
    ref = Referee(pb, table, plane, robot_id=robot, cid=cid)
    rubber = next(i for i in range(p.getNumJoints(robot, physicsClientId=cid))
                  if 'rubber_link' in p.getJointInfo(robot, i, physicsClientId=cid)[12].decode().lower())
    pos, _ = p.getLinkState(robot, rubber, physicsClientId=cid)[:2]
    _, top = p.getAABB(robot, rubber, physicsClientId=cid)      # 拍到顶面
    bid = place_ball(pb, cid, [pos[0], pos[1], top[2] + 0.03])  # x 与拍面 slab 对齐(宽仅~1cm)
    event = None
    for _ in range(120):
        settle(pb, 1)
        evs = ref.step(bid)
        if evs:
            event = evs[0]
            break
    assert event == 'PADDLE_ARM', f"实际 {event}"
    p.removeBody(bid, physicsClientId=cid)


def test_robot_body_event(env):
    """球触机器人非拍部位 → ROBOT_BODY(失败事件), 不得静默忽略。"""
    pb, cid, plane, table = env
    robot = p.loadURDF(os.path.join(ASSET_DIR, 'combined_robot_paddle', 'urdf',
                                    'combined_robot_paddle.urdf'),
                       basePosition=[0, -2.5, 0], useFixedBase=True, physicsClientId=cid)
    ref = Referee(pb, table, plane, robot_id=robot, cid=cid)
    body = next(i for i in range(p.getNumJoints(robot, physicsClientId=cid))
                if 'ee_link' not in p.getJointInfo(robot, i, physicsClientId=cid)[12].decode().lower()
                and 'rubber_link' not in p.getJointInfo(robot, i, physicsClientId=cid)[12].decode().lower())
    lo, hi = p.getAABB(robot, body, physicsClientId=cid)
    bid = place_ball(pb, cid, [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, hi[2] + 0.05])
    event = None
    for _ in range(120):
        settle(pb, 1)
        evs = ref.step(bid)
        if evs:
            event = evs[0]
            break
    assert event == 'ROBOT_BODY', f"实际 {event}"
    p.removeBody(bid, physicsClientId=cid)


def test_latch_single_fire_while_holding(env):
    """连续接触只触发一次(上升沿锁存)。"""
    pb, cid, plane, table = env
    ref = Referee(pb, table, plane, cid=cid)
    bid = place_ball(pb, cid, [0.3, -1.0, TABLE_TOP_Z + 0.04])
    fired = []
    for _ in range(120):
        settle(pb, 1)
        fired.extend(ref.step(bid))
    assert fired.count('TABLE_ARM') == 1, f"同一接触应只发一次: {fired}"
    p.removeBody(bid, physicsClientId=cid)


def test_latch_refires_after_separation(env):
    """断开后再接触重新触发(双弹语义)。"""
    pb, cid, plane, table = env
    ref = Referee(pb, table, plane, cid=cid)
    bid = place_ball(pb, cid, [0.3, -1.0, TABLE_TOP_Z + 0.04])
    first = None
    for _ in range(60):
        settle(pb, 1)
        evs = ref.step(bid)
        if evs:
            first = evs[0]
            break
    assert first == 'TABLE_ARM'
    p.resetBasePositionAndOrientation(bid, [0.5, -1.0, 0.10], [0, 0, 0, 1],
                                      physicsClientId=cid)     # 移到地面, 断开台面接触
    for _ in range(30):
        settle(pb, 1)
        ref.step(bid)
    p.resetBasePositionAndOrientation(bid, [0.3, -1.0, TABLE_TOP_Z + 0.04], [0, 0, 0, 1],
                                      physicsClientId=cid)     # 传回台面重新接触
    second = []
    for _ in range(60):
        settle(pb, 1)
        second.extend(ref.step(bid))
    assert 'TABLE_ARM' in second, "断开重触应再次触发 TABLE_ARM"