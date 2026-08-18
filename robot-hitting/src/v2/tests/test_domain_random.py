# src/v2/tests/test_domain_random.py
"""域随机化测试(SPEC §7, REF Table VIII Tuned): 数值入库、episode 级采样确定性、应用落到物理体。"""
import numpy as np
import pytest
import yaml

from src.v2.env import GoogleV1Env, PHYSICS_CFG

# getDynamicsInfo 下标(probe 验证): 0=mass, 1=lateralFriction, 5=restitution,
# 6=rollingFriction, 7=spinningFriction


def test_config_matches_table_viii_tuned():
    cfg = yaml.safe_load(open(PHYSICS_CFG, encoding='utf-8'))
    rand = cfg['randomize']
    assert rand['table']['restitution']['mean'] == pytest.approx(0.9)
    assert rand['table']['restitution']['std'] == pytest.approx(0.15)
    assert rand['paddle']['restitution']['mean'] == pytest.approx(0.7)
    assert rand['paddle']['restitution']['std'] == pytest.approx(0.15)
    fixed = cfg['fixed']
    assert fixed['table']['lateralFriction'] == pytest.approx(0.1)
    assert fixed['table']['rollingFriction'] == pytest.approx(0.1)
    assert fixed['paddle']['mass'] == pytest.approx(0.08)          # 80g
    assert fixed['paddle']['lateralFriction'] == pytest.approx(0.2)


def test_resample_seed_deterministic_and_episode_fixed():
    e = GoogleV1Env(render=False, with_robot=True)
    try:
        e.reset(seed=1)
        a = dict(e.domain.params['table']), dict(e.domain.params['paddle'])
        e.reset(seed=1)
        b = dict(e.domain.params['table']), dict(e.domain.params['paddle'])
        assert a == b                                # 同 seed 可复现
        e.reset(seed=2)
        c = dict(e.domain.params['table']), dict(e.domain.params['paddle'])
        assert a != c                                # 跨 seed 变化(μ≠0 前提下几乎必然)
        for params in (c[0], c[1]):
            assert params['restitution'] >= 0.0      # clamp ≥0
    finally:
        e.close()


def test_apply_reaches_table_and_paddle_links():
    e = GoogleV1Env(render=False, with_robot=True)
    try:
        e.reset(seed=7)
        wanted = e.domain.params
        for i in e.domain._table_links:
            d = p_dyn(e, e.table_id, i)
            assert d[5] == pytest.approx(wanted['table']['restitution'], abs=1e-6)
            assert d[1] == pytest.approx(0.1)        # 固定摩擦同表落地
        for i in e.domain._paddle_links:
            d = p_dyn(e, e.robot_id, i)
            assert d[5] == pytest.approx(wanted['paddle']['restitution'], abs=1e-6)
            assert d[0] == pytest.approx(0.08, abs=1e-6)   # 拍面 80g
            assert d[1] == pytest.approx(0.2)
    finally:
        e.close()


def test_disabled_preserves_urdf_defaults():
    e = GoogleV1Env(render=False, with_robot=True, randomize=False)
    try:
        e.reset(seed=7)
        for i in e.domain._table_links:
            d = p_dyn(e, e.table_id, i)
            assert d[5] == pytest.approx(0.0)        # URDF 无 restitution 标签 → 0
            assert d[1] == pytest.approx(0.5)        # URDF 默认 lateralFriction 0.5
        for i in e.domain._paddle_links:
            d = p_dyn(e, e.robot_id, i)
            assert d[5] == pytest.approx(0.0)
            assert d[0] == pytest.approx(0.02)       # URDF 原始橡胶质量, 未被覆盖
    finally:
        e.close()


def test_without_robot_paddle_skipped():
    """无机器人: 构造/采样/应用不触碰拍面(apply 分支跳过)。"""
    e = GoogleV1Env(render=False, with_robot=False)
    try:
        e.reset(seed=2)
        assert e.domain._paddle_links == []
        assert 'paddle' in e.domain.params            # 采样仍在(供脚本查询), 应用跳过
    finally:
        e.close()


def p_dyn(e, body_id, link_id):
    return e.pb.getDynamicsInfo(body_id, link_id, physicsClientId=e.cid)