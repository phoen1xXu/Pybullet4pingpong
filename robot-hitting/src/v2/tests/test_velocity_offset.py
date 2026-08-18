# src/v2/tests/test_velocity_offset.py
"""episode 分布档 velocity_offset 测试(SPEC §7/§12, 论文 §16.1 Fig.15):
与基线 vy 脱节(disjoint)、起点 z 随动抬升、作为消融输入零重采全有效。"""
import numpy as np

from src.v2.ball import (DISTRIBUTIONS, VELOCITY_OFFSET, VELOCITY_OFFSET_Z_RAISE,
                         sample_serve)
from src.v2.env import GoogleV1Env


def test_tier_is_baseline_with_vy_shift_and_z_raise():
    base, vo = DISTRIBUTIONS['baseline'], DISTRIBUTIONS['velocity_offset']
    assert vo['vel_y'][0] == base['vel_y'][0] + VELOCITY_OFFSET
    assert vo['vel_y'][1] == base['vel_y'][1] + VELOCITY_OFFSET
    assert vo['start_z'][0] == base['start_z'][0] + VELOCITY_OFFSET_Z_RAISE
    assert vo['start_z'][1] == base['start_z'][1] + VELOCITY_OFFSET_Z_RAISE
    # 其余四维与基线原样(该档只动 y 速度与随动 z)
    for k in ('vel_x', 'vel_z', 'start_x', 'start_y'):
        assert vo[k] == base[k], k


def test_vy_disjoint_from_baseline():
    """脱节语义: 平移后 vy 区间与基线完全不重叠(直方图 disjoint)。"""
    base, vo = DISTRIBUTIONS['baseline'], DISTRIBUTIONS['velocity_offset']
    assert vo['vel_y'][0] > base['vel_y'][1]


def test_sampling_reproducible_and_in_range():
    np.random.seed(3)
    s1, v1 = sample_serve(DISTRIBUTIONS['velocity_offset'])
    np.random.seed(3)
    s2, v2 = sample_serve(DISTRIBUTIONS['velocity_offset'])
    assert np.allclose(s1, s2) and np.allclose(v1, v2)
    lo, hi = DISTRIBUTIONS['velocity_offset']['vel_y']
    assert lo <= v1[1] <= hi
    lo, hi = DISTRIBUTIONS['velocity_offset']['start_z']
    assert lo <= s1[2] <= hi


def test_env_velocity_offset_episodes_all_valid():
    """分布档作为消融输入可用: 连续 12 个回合首事件全为本侧台(0 坏球, 兜底不可达)。"""
    e = GoogleV1Env(render=False, with_robot=False, dist='velocity_offset')
    try:
        for seed in range(12):
            e.reset(seed=seed)
            ev = None
            for _ in range(300):
                _, _, _, _, info = e.step(np.zeros(8))
                if info['events']:
                    ev = info['events'][0]
                    break
            assert ev == 'TABLE_ARM', f'seed={seed} 首事件 {ev}'
    finally:
        e.close()


def test_offset_serve_crosses_net_to_arm_side():
    """过网语义: 真实球过网落本侧台——首事件 TABLE_ARM 且事件序先触台后。"""
    e = GoogleV1Env(render=False, with_robot=False, dist='velocity_offset')
    try:
        e.reset(seed=5)
        seen = []
        for _ in range(400):
            _, _, done, _, info = e.step(np.zeros(8))
            seen += list(info['events'])
            if done:
                break
        assert seen[0] == 'TABLE_ARM'
        assert 'NET' not in seen                       # 过网路径不得再触网
    finally:
        e.close()