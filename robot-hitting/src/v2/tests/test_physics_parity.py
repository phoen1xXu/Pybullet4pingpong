# src/v2/tests/test_physics_parity.py
"""球动力学物理对标(SPEC §11, 延续 V1 validate_physics 思路)。

风阻 F = -0.5ρCdA|v|v 是非线性项, 一般无闭式解; 两条 1D 模态(竖直自由落体 /
水平纯减速)恰好可解耦成解析解, 用于锁定 step_aero + pybullet 1ms 积分的整体
误差(半隐式欧拉一阶 → 阈值取实测偏差 ~4 倍: <2cm)。同时锁死 Table VIII 常量
与"URDF 3.31g 球质量被 2.7g 运行时覆盖"这一归档差异。
"""
import os

import numpy as np
import pytest
import pybullet as p

from src.v2.ball import (A_CROSS, BALL_DYNAMICS, CD, G, MASS, RADIUS, RHO, step_aero)
from src.v2.env import GoogleV1Env, ASSET_DIR

DT = 1.0 / 1000.0
K_DRAG = 0.5 * RHO * CD * A_CROSS      # 风阻系数(质量无关)


def _free_client(gravity):
    cid = p.connect(p.DIRECT)
    p.setGravity(0, 0, gravity, physicsClientId=cid)
    p.setTimeStep(DT, physicsClientId=cid)
    return cid


def _spawn_ball(cid, z, vel):
    """无重力/重力自定义的空世界: 只装球(应用与 env._spawn_ball 相同的动力学参数)。"""
    bid = p.loadURDF(os.path.join(ASSET_DIR, 'ball', 'urdf', 'ball.urdf'),
                     basePosition=[0, 0, z], physicsClientId=cid)
    p.resetBaseVelocity(bid, vel, [0, 0, 0], physicsClientId=cid)
    p.changeDynamics(bid, -1, **BALL_DYNAMICS, physicsClientId=cid)
    return bid


def test_table_viii_constants():
    assert RADIUS == pytest.approx(0.020)
    assert MASS == pytest.approx(0.0027)              # 论文 2.7g
    assert CD == pytest.approx(0.47)
    assert BALL_DYNAMICS['restitution'] == pytest.approx(1.0)   # 组合补偿值, 有效 e≈0.84
    assert BALL_DYNAMICS['mass'] == pytest.approx(0.0027)


def test_urdf_mass_overridden_to_paper_value():
    """归档 URDF 球 3.31g(V1 遗留)须被运行时覆盖为 2.7g, 否则物性不符论文。"""
    cid = _free_client(-9.81)
    try:
        bid = _spawn_ball(cid, 1.0, (0, 0, 0))
        mass = p.getDynamicsInfo(bid, -1, physicsClientId=cid)[0]
        assert mass == pytest.approx(MASS, abs=1e-5), f'URDF 球质量未覆盖: {mass}'
    finally:
        p.disconnect(cid)


def test_vertical_fall_matches_tanh_solution():
    """自由落体(水平速度 0, 合速度=竖直): z(t) = z0 - (vt²/g)·ln cosh(gt/vt)。"""
    cid = _free_client(-9.81)
    try:
        z0 = 5.0
        bid = _spawn_ball(cid, z0, (0, 0, 0))
        mass = p.getDynamicsInfo(bid, -1, physicsClientId=cid)[0]
        vt = np.sqrt(mass * G / K_DRAG)
        worst = 0.0
        t = 0.0
        for _ in range(1000):                                    # 1.0s 飞行
            z = p.getBasePositionAndOrientation(bid, physicsClientId=cid)[0][2]
            z_an = z0 - (vt ** 2 / G) * np.log(np.cosh(G * t / vt))
            worst = max(worst, abs(z - z_an))
            step_aero(p, [bid], cid=cid)
            p.stepSimulation(physicsClientId=cid)
            t += DT
        v, _ = p.getBaseVelocity(bid, physicsClientId=cid)
        v_an = vt * np.tanh(G * t / vt)
        assert worst < 0.02, f'自由落体最大偏差 {worst * 100:.1f}cm'
        assert float(np.linalg.norm(v)) == pytest.approx(float(v_an), rel=0.02)
    finally:
        p.disconnect(cid)


def test_horizontal_deceleration_matches_log_solution():
    """水平纯减速(重力 0): x(t) = (m/k)·ln(1 + k·v0·t/m), v(t) = v0·m/(m + k·v0·t)。"""
    cid = _free_client(0.0)
    try:
        v0 = 7.0
        bid = _spawn_ball(cid, 1.0, (v0, 0, 0))
        mass = p.getDynamicsInfo(bid, -1, physicsClientId=cid)[0]
        worst = 0.0
        t = 0.0
        for _ in range(1000):                                    # 1.0s 飞行
            x = p.getBasePositionAndOrientation(bid, physicsClientId=cid)[0][0]
            x_an = (mass / K_DRAG) * np.log(1 + K_DRAG * v0 * t / mass)
            worst = max(worst, abs(x - x_an))
            step_aero(p, [bid], cid=cid)
            p.stepSimulation(physicsClientId=cid)
            t += DT
        v, _ = p.getBaseVelocity(bid, physicsClientId=cid)
        v_an = v0 * mass / (mass + K_DRAG * v0 * t)
        assert worst < 0.02, f'水平减速最大偏差 {worst * 100:.1f}cm'
        assert float(np.linalg.norm(v)) == pytest.approx(float(v_an), rel=0.02)
    finally:
        p.disconnect(cid)


def test_env_spawned_ball_matches_table_dynamics():
    """env 真实发球路径的球: 质量/恢复系数与 Table VIII Tuned 一致(单一真相源)。"""
    e = GoogleV1Env(render=False, with_robot=False)
    try:
        start = np.array([0.35, 1.70, 0.58])
        vel = np.array([0.0, -6.9, 0.0])
        e.reset(seed=0)
        bid = e._spawn_ball(start, vel)
        info = p.getDynamicsInfo(bid, -1, physicsClientId=e.cid)
        assert info[0] == pytest.approx(MASS, abs=1e-5)          # 质量被覆盖
        assert info[5] == pytest.approx(1.0)                     # restitution(索引 5, 组合补偿)
    finally:
        e.close()