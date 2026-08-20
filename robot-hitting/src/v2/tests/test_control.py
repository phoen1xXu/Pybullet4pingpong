# src/v2/tests/test_control.py
"""软限位速度过滤(控制层, src/v2/control.py): 同向推向限位→置零, 反向放行, 默认开。"""
import numpy as np
import pytest

from src.v2.control import SoftLimitVelocity

LIMITS = [(-1.0, 1.0), (-4.0, 4.0), (-3.58, 0.96)]   # 含 joint4 式不对称限位


def test_default_enabled():
    """默认开启(需求: 控制层开关, 默认 True)。"""
    assert SoftLimitVelocity(LIMITS).enabled is True


def test_far_from_limit_unfiltered():
    """远离限位: 任何方向速度保持不变。"""
    sl = SoftLimitVelocity(LIMITS, buffer_frac=0.1)
    v = np.array([0.5, -2.0, 3.0])                    # joint3 在 0 远处 +3 不拦
    pos = [0.0, 0.0, -1.0]
    out = sl.filter(v, pos)
    assert np.allclose(out, v)


def test_near_upper_same_dir_zeroed():
    """进上限缓冲带 + 同向(+) → 置零。"""
    sl = SoftLimitVelocity(LIMITS, buffer_frac=0.1)
    # joint0 上限 1.0, buf=0.2; q=0.95(≥0.8) + v=0.5 → 0
    out = sl.filter(np.array([0.5, 2.0, 3.0]), [0.95, 0.0, -1.0])
    assert out[0] == pytest.approx(0.0)
    assert out[1] == pytest.approx(2.0)   # 其余不受影响


def test_near_upper_away_dir_kept():
    """进上限缓冲带但反向(-, 远离) → 保留, 可从限位拉回。"""
    sl = SoftLimitVelocity(LIMITS, buffer_frac=0.1)
    out = sl.filter(np.array([-0.5, 2.0, 3.0]), [0.95, 0.0, -1.0])
    assert out[0] == pytest.approx(-0.5)


def test_near_lower_same_dir_zeroed():
    """进下限缓冲带 + 同向(-) → 置零。"""
    sl = SoftLimitVelocity(LIMITS, buffer_frac=0.1)
    # joint2 下限 -3.58, buf=0.454; q=-3.5(≤-3.126) + v=-1.0 → 0
    out = sl.filter(np.array([0.5, 2.0, -1.0]), [0.0, 0.0, -3.5])
    assert out[2] == pytest.approx(0.0)
    assert out[0] == pytest.approx(0.5)


def test_edge_below_buffer_unfiltered():
    """刚进缓冲带外临界: 未进 → 不拦。"""
    sl = SoftLimitVelocity(LIMITS, buffer_frac=0.1)
    # joint0 buf=0.2, 上限1.0; q=0.79(<0.8) 未进 + 0.5 → 保留
    out = sl.filter(np.array([0.5, 0.0, 0.0]), [0.79, 0.0, -1.0])
    assert out[0] == pytest.approx(0.5)


def test_disabled_passes_all():
    """关闭时(控制层 enabled=False)全部放行。"""
    sl = SoftLimitVelocity(LIMITS, buffer_frac=0.1, enabled=False)
    out = sl.filter(np.array([0.5, 2.0, 3.0]), [0.95, 0.0, -3.5])
    assert np.allclose(out, [0.5, 2.0, 3.0])
