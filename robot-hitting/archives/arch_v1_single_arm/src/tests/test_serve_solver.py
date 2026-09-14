"""发球求解器测试(N2)。阶段一无气动 ⟹ 闭式解即精确解, 往返允许浮点级容差。

覆盖面(与模块 docstring 的设计承诺一一对应):
  time 模式          黄金值 + 往返 atol=1e-12 + 过网量自洽(由 v0 前推核对)
  net_clearance 模式 余量精确兑现 + 弦下不可行 + 非法余量(<球半径)拒绝
  min_speed 模式     闭式 T*/vmin + 出手⊥落点速度 + 网格扫描最优性 + 撞网拒绝
  闸门              time_bound / speed_bound
  重力注入           9.8 与 9.81 各自自洽且互不相同(常数同源红线)
  性质              过网余量对 T 单调
  到达查询          双穿越黄金值(独立二次方程复算) + 顶点之上无穿越
  校验              方向/出台/未实现 extra/非正 T/形状
  采样器            seed 可复现 + 默认区间全可行 + 拒绝采样出口

运行: archives 根下 `../../.venv311/Scripts/python.exe -m pytest src/tests/test_serve_solver.py -q`
"""
import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.serve_solver import (PlaneCrossing, ServeRanges, ServeSolver,  # noqa: E402
                              ServeSpec, sample_feasible)

G = 9.81
SOLVER = ServeSolver()                      # 全默认口径(config 数值, 注入式)
CONTACT_Z = 0.78                            # 台面 0.76 + 球半径 0.02
NET_TOP = 0.9125
BALL_R = 0.02

# 案例 A: 旧 launcher 默认分布里的一个典型发球(手算黄金值已独立复核)
SPEC_A = ServeSpec(start=np.array([0.1, 1.15, 1.0]),
                   landing=np.array([-0.2, -0.9133]),
                   extra='time', extra_value=0.55)
V0_A = np.array([-0.3 / 0.55, -2.0633 / 0.55, -0.22 / 0.55 + 0.5 * G * 0.55])


def _forward(p0, v0, t, g=G):
    """独立前推(测试自己的参考实现, 不走被测代码)。"""
    pos = np.array(p0) + np.array(v0) * t
    pos[2] -= 0.5 * g * t * t
    return pos


# ------------------------------------------------------------------- time 模式

def test_time_mode_roundtrip_exact():
    sol = SOLVER.solve(SPEC_A)
    assert sol.feasible and sol.reason is None
    # 黄金值(手算)
    assert np.allclose(sol.v0, V0_A, atol=1e-12)
    assert sol.T == pytest.approx(0.55)
    # 往返: 闭式前推落在请求落点上, 浮点级相等 —— 本模块的核心卖点
    end = _forward(SPEC_A.start, sol.v0, sol.T)
    assert np.allclose(end, [SPEC_A.landing[0], SPEC_A.landing[1], CONTACT_Z],
                       atol=1e-12)
    # 过网量自洽: 报告的 net_pos 用 v0 前推复核
    at_net = _forward(SPEC_A.start, sol.v0, sol.t_net)
    assert np.allclose(at_net, sol.net_pos, atol=1e-12)
    assert sol.net_clearance == pytest.approx(at_net[2] - NET_TOP, abs=1e-12)
    assert sol.net_clearance > BALL_R                     # 默认分布合法过网
    # 派生速度
    assert np.allclose(sol.landing_vel,
                       [V0_A[0], V0_A[1], V0_A[2] - G * 0.55], atol=1e-12)


def test_time_mode_net_hit():
    # 起点 0.90 + 短 T 的平弹道: 弦在网处只有 0.833, T=0.25 顶不过网顶+球半径
    spec = ServeSpec(start=np.array([0.0, 1.15, 0.90]),
                     landing=np.array([0.0, -0.9133]),
                     extra='time', extra_value=0.25)
    sol = SOLVER.solve(spec)
    assert not sol.feasible
    assert sol.reason == 'net_hit'
    assert np.all(np.isnan(sol.v0))


# ---------------------------------------------------------- net_clearance 模式

def test_net_clearance_exact():
    m = 0.10
    spec = ServeSpec(start=SPEC_A.start, landing=SPEC_A.landing,
                     extra='net_clearance', extra_value=m)
    sol = SOLVER.solve(spec)
    assert sol.feasible
    # 余量精确兑现: 由 v0 前推(独立路径)得到球心过网高度 == 网顶 + m
    at_net = _forward(spec.start, sol.v0, sol.t_net)
    assert at_net[2] - NET_TOP == pytest.approx(m, abs=1e-9)
    assert sol.net_clearance == pytest.approx(m, abs=1e-9)
    # 往返仍浮点级精确
    assert np.allclose(_forward(spec.start, sol.v0, sol.T),
                       [-0.2, -0.9133, CONTACT_Z], atol=1e-12)


def test_net_clearance_below_chord():
    # 高出手点: 起落弦在网处已 1.32 m, 请求余量 0.10(高度 1.0125)低于弦
    spec = ServeSpec(start=np.array([0.0, 1.15, 2.0]),
                     landing=np.array([0.0, -0.9133]),
                     extra='net_clearance', extra_value=0.10)
    sol = SOLVER.solve(spec)
    assert not sol.feasible
    assert sol.reason == 'net_below_chord'
    # 复算弦高佐证: 1.32 附近
    phi = 1.15 / (1.15 + 0.9133)
    assert 2.0 + phi * (0.78 - 2.0) == pytest.approx(1.32, abs=1e-3)


def test_net_clearance_illegal_margin():
    # 余量 0.01 < 球半径 0.02: 可解但轨迹擦网, 拒绝
    spec = ServeSpec(start=SPEC_A.start, landing=SPEC_A.landing,
                     extra='net_clearance', extra_value=0.01)
    sol = SOLVER.solve(spec)
    assert not sol.feasible
    assert sol.reason == 'net_hit'


# -------------------------------------------------------------- min_speed 模式

def test_min_speed_golden():
    spec = ServeSpec(start=SPEC_A.start, landing=SPEC_A.landing,
                     extra='min_speed', extra_value=0.0)
    sol = SOLVER.solve(spec)
    assert sol.feasible
    D = math.sqrt(0.3 ** 2 + 2.0633 ** 2 + 0.22 ** 2)   # 全三维位移(含 x)
    dz = -0.22
    assert sol.T == pytest.approx(math.sqrt(2 * D / G), rel=1e-12)
    assert np.linalg.norm(sol.v0) == pytest.approx(math.sqrt(G * (D + dz)),
                                                   rel=1e-12)
    # 经典性质: 最省力弹道的出手速度与落点速度正交
    assert abs(float(np.dot(sol.v0, sol.landing_vel))) < 1e-9
    # 该几何下弧线高, 合法过网
    assert sol.net_clearance > BALL_R
    # 往返精确
    assert np.allclose(_forward(spec.start, sol.v0, sol.T),
                       [-0.2, -0.9133, CONTACT_Z], atol=1e-12)


def test_min_speed_optimality():
    spec = ServeSpec(start=SPEC_A.start, landing=SPEC_A.landing,
                     extra='min_speed', extra_value=0.0)
    vmin = np.linalg.norm(SOLVER.solve(spec).v0)
    for T in np.linspace(0.40, 1.20, 33):
        s = SOLVER.solve(ServeSpec(start=spec.start, landing=spec.landing,
                                   extra='time', extra_value=float(T)))
        assert s.feasible
        assert np.linalg.norm(s.v0) >= vmin - 1e-9


def test_min_speed_net_hit():
    # 近距低弧: 最省力弹道是可行的最平弧线, 顶不过网
    spec = ServeSpec(start=np.array([0.0, 0.30, 0.80]),
                     landing=np.array([0.0, -0.20]),
                     extra='min_speed', extra_value=0.0)
    sol = SOLVER.solve(spec)
    assert not sol.feasible
    assert sol.reason == 'net_hit'


# ----------------------------------------------------------------------- 闸门

def test_time_bound():
    # 巨余量 ⟹ 解出的 T ≈ 2.23 s 越过默认上界 2.0
    spec = ServeSpec(start=SPEC_A.start, landing=SPEC_A.landing,
                     extra='net_clearance', extra_value=6.0)
    sol = SOLVER.solve(spec)
    assert not sol.feasible
    assert sol.reason == 'time_bound'


def test_speed_bound():
    tight = ServeSolver(v_max=10.0)
    spec = ServeSpec(start=SPEC_A.start, landing=SPEC_A.landing,
                     extra='time', extra_value=0.15)      # |v0| ≈ 13.8 m/s
    sol = tight.solve(spec)
    assert not sol.feasible
    assert sol.reason == 'speed_bound'


# ------------------------------------------------------------------- 重力注入

def test_gravity_injected():
    m = 0.10
    spec = ServeSpec(start=SPEC_A.start, landing=SPEC_A.landing,
                     extra='net_clearance', extra_value=m)
    sol98 = ServeSolver(gravity=9.8).solve(spec)
    sol981 = ServeSolver(gravity=9.81).solve(spec)
    assert sol98.T != sol981.T                       # 常数确实进了解
    for sol, g in ((sol98, 9.8), (sol981, 9.81)):
        # 各自口径下往返与余量仍然精确(注入什么就按什么算)
        assert np.allclose(_forward(spec.start, sol.v0, sol.T, g=g),
                           [-0.2, -0.9133, CONTACT_Z], atol=1e-12)
        assert _forward(spec.start, sol.v0, sol.t_net, g=g)[2] - NET_TOP \
            == pytest.approx(m, abs=1e-9)


# ---------------------------------------------------------------------- 性质

def test_clearance_monotone_in_T():
    clears = []
    for T in np.linspace(0.30, 1.50, 25):
        sol = SOLVER.solve(ServeSpec(start=SPEC_A.start, landing=SPEC_A.landing,
                                     extra='time', extra_value=float(T)))
        assert sol.feasible
        clears.append(sol.net_clearance)
    assert all(b > a for a, b in zip(clears, clears[1:]))


# ------------------------------------------------------------------ 到达查询

def test_plane_crossings_golden():
    sol = SOLVER.solve(SPEC_A)
    plane = 0.894                                     # user1 拍心面(SPEC §1.6)
    xs = SOLVER.plane_crossings(sol, plane)
    assert len(xs) == 2
    # 独立复算: 弹跳后竖直运动是二次方程(np.roots 走不同的求根路径)
    e, mu = SOLVER.bounce_restitution, SOLVER.tangential_retention
    vz1 = e * (G * 0.55 - V0_A[2])                    # e·|vz_land| > 0
    taus = sorted(np.roots([0.5 * G, -vz1, plane - CONTACT_Z]))
    taus = [t for t in taus if t > 0]
    assert len(taus) == 2
    vy_b = mu * V0_A[1]
    vx_b = mu * V0_A[0]
    for x, tau, asc in zip(xs, taus, (True, False)):
        assert x.t == pytest.approx(0.55 + float(tau), abs=1e-9)
        assert x.position[2] == pytest.approx(plane, abs=1e-12)
        assert x.position[1] == pytest.approx(-0.9133 + vy_b * float(tau),
                                              abs=1e-9)
        assert x.position[0] == pytest.approx(-0.2 + vx_b * float(tau),
                                              abs=1e-9)
        assert x.ascending is asc
        assert (x.velocity[2] > 0) == asc
    assert isinstance(xs[0], PlaneCrossing)


def test_plane_crossing_none_above_apex():
    sol = SOLVER.solve(SPEC_A)
    apex = CONTACT_Z + sol.bounce_vel[2] ** 2 / (2 * G)   # ≈ 1.176
    assert SOLVER.plane_crossings(sol, apex + 0.5) == []


def test_plane_crossings_requires_feasible():
    bad = SOLVER.solve(ServeSpec(start=np.array([0.0, 1.15, 0.90]),
                                 landing=np.array([0.0, -0.9133]),
                                 extra='time', extra_value=0.25))
    assert not bad.feasible
    with pytest.raises(ValueError):
        SOLVER.plane_crossings(bad, 0.894)


# ---------------------------------------------------------------------- 校验

def test_validation_errors():
    mk = lambda s, l, **kw: ServeSpec(start=np.array(s), landing=np.array(l), **kw)
    with pytest.raises(ValueError):                    # 出手在 −y 侧
        SOLVER.solve(mk([0, -1.0, 1.0], [0, -0.9]))
    with pytest.raises(ValueError):                    # 落点在 +y 侧
        SOLVER.solve(mk([0, 1.15, 1.0], [0, 0.5]))
    with pytest.raises(ValueError):                    # 落点 x 出台宽
        SOLVER.solve(mk([0, 1.15, 1.0], [1.0, -0.9]))
    with pytest.raises(ValueError):                    # 落点 y 出半台长
        SOLVER.solve(mk([0, 1.15, 1.0], [0, -1.5]))
    with pytest.raises(ValueError):                    # 未实现的 extra
        ServeSpec(start=np.array([0, 1.15, 1.0]),
                  landing=np.array([0, -0.9]), extra='launch_angle')
    with pytest.raises(ValueError):                    # T 非正
        SOLVER.solve(mk([0, 1.15, 1.0], [0, -0.9], extra='time',
                        extra_value=0.0))
    with pytest.raises(ValueError):                    # 形状
        ServeSpec(start=np.array([0, 1.15]), landing=np.array([0, -0.9]))


# --------------------------------------------------------------------- 采样器

def test_sampler_reproducible_and_feasible():
    ranges = ServeRanges()
    a = [ranges.sample(np.random.default_rng(0)) for _ in range(5)]
    b = [ranges.sample(np.random.default_rng(0)) for _ in range(5)]
    for sa, sb in zip(a, b):
        assert np.allclose(sa.start, sb.start, atol=0)
        assert np.allclose(sa.landing, sb.landing, atol=0)
        assert sa.extra_value == sb.extra_value
    # 默认区间(旧线分布)应全部可行 —— 旧线分布在闭式精确口径下没有藏雷
    for _ in range(20):
        spec, sol = sample_feasible(SOLVER, ranges, np.random.default_rng(1))
        assert sol.feasible
        assert spec.spin.tolist() == [0.0, 0.0, 0.0]   # 阶段一恒零
        assert sol.T == pytest.approx(0.55)            # 区间退化为常数
