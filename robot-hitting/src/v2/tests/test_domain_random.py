# src/v2/tests/test_domain_random.py
"""域随机化测试(SPEC §7, REF Table VIII Tuned): 数值入库、episode 级采样确定性、应用落到物理体。"""
import numpy as np
import pytest
import yaml

from src.v2.env import GoogleV1Env, PHYSICS_CFG

# getDynamicsInfo 下标(probe 验证): 0=mass, 1=lateralFriction, 5=restitution,
# 6=rollingFriction, 7=spinningFriction


def test_config_matches_table_viii_tuned():
    """数值=Table VIII Tuned + pybullet 组合补偿(2026-08-18 实测: 0.9×0.9→有效 e≈0.59,
    1.0×1.0→0.842 ≈ 论文 0.9 语义; 见 physics_default.yaml 注)。"""
    cfg = yaml.safe_load(open(PHYSICS_CFG, encoding='utf-8'))
    rand = cfg['randomize']
    assert rand['table']['restitution']['mean'] == pytest.approx(1.0)
    assert rand['table']['restitution']['std'] == pytest.approx(0.15)
    assert rand['paddle']['restitution']['mean'] == pytest.approx(1.0)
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


def test_disabled_applies_mean_baseline():
    """关随机化 = 应用随机项均值(Table VIII 基线物理, 而非 URDF 原值——
    URDF 台面无 restitution=0 会让接触零反弹, 与论文基线不符)。"""
    e = GoogleV1Env(render=False, with_robot=True, randomize=False)
    try:
        e.reset(seed=7)
        assert e.domain.params['table']['restitution'] == pytest.approx(1.0)
        for i in e.domain._table_links:
            d = p_dyn(e, e.table_id, i)
            assert d[5] == pytest.approx(1.0)        # 有效 e≈0.84(组合补偿, 均值基线)
            assert d[1] == pytest.approx(0.1)        # fixed 表 friction 照常落地
        for i in e.domain._paddle_links:
            d = p_dyn(e, e.robot_id, i)
            assert d[5] == pytest.approx(1.0)
            assert d[0] == pytest.approx(0.08)       # fixed 拍面 80g 照常落地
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