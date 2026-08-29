"""V5 快照池单元测试(V5_PLAN §6.1)。不加载真实权重(spawn 序列化与轮换逻辑)。

运行: archives 根下 `../../.venv311/Scripts/python.exe -m pytest src/tests/test_snapshot_pool.py -q`
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pytest

from src.policies.snapshot_pool import SnapshotPolicy, SnapshotPool


def _pol(name='x'):
    return SnapshotPolicy(f'{name}.zip', f'{name}.vn', vn_dim=10, name=name)


def test_snapshot_policy_serializes_paths_only():
    p = _pol('a')
    state = p.__getstate__()
    assert state['model_path'] == 'a.zip'
    assert state['vn_path'] == 'a.vn'
    assert '_model' not in state and '_vn' not in state


def test_pool_add_caps_depth_at_8():
    pool = SnapshotPool([_pol(str(i)) for i in range(8)])
    pool.add(_pol('9'))
    assert len(pool.policies) == 8
    assert [p.name for p in pool.policies] == \
           [str(i) for i in range(1, 8)] + ['9']


def test_pool_sample_respects_weights():
    a, b = _pol('a'), _pol('b')
    pool = SnapshotPool([a, b], weights=[1.0, 0.0])
    for _ in range(30):
        assert pool.sample_weight() is a
    pool = SnapshotPool([a, b], weights=[0.5, 0.5])
    seen = {pool.sample_weight() for _ in range(60)}
    assert seen == {a, b}


def test_opponent_policy_rotates_every_resample(tmp_path, monkeypatch):
    """对手闭包按 RESAMPLE_EVERY 轮换采样; 打桩 __call__ 避免真实加载。"""
    calls = []
    monkeypatch.setattr(SnapshotPolicy, '__call__',
                        lambda self, obs: (calls.append(self), 'act')[1])
    a, b = _pol('a'), _pol('b')
    pool = SnapshotPool([a, b], weights=[1.0, 0.0])
    pool.RESAMPLE_EVERY = 2
    opp = pool.to_opponent_policy()
    assert opp(None) == 'act' and calls == [a]      # 首次采样
    assert opp(None) == 'act' and calls == [a, a]   # 未到轮换点, 复用 a
    pool.weights = [0.0, 1.0]                       # 轮换点改权重
    assert opp(None) == 'act' and calls == [a, a, b]
    assert opp(None) == 'act' and calls == [a, a, b, b]


def test_pool_state_roundtrip():
    pool = SnapshotPool([_pol('a'), _pol('b')], weights=[0.7, 0.3])
    import pickle
    state = pool.__getstate__()
    p2 = SnapshotPool.__new__(SnapshotPool)
    p2.__setstate__(state)
    assert [p.name for p in p2.policies] == ['a', 'b']
    assert len(p2.weights) == 2 and abs(sum(p2.weights) - 1.0) < 1e-9


def test_empty_pool_rejected():
    with pytest.raises(ValueError):
        SnapshotPool([])