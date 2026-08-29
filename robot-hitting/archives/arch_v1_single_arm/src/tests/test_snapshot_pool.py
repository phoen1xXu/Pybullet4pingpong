"""V5 快照池单元测试(V5_PLAN §6.1)。不加载真实权重(spawn 序列化与轮换逻辑)。

运行: archives 根下 `../../.venv311/Scripts/python.exe -m pytest src/tests/test_snapshot_pool.py -q`
"""
import os
import pickle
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
    # 新成员权重必须 >0 且归一(曾以 0.0 入池, 归一化后永不被采到, 评审 §2.2)
    assert all(w > 0 for w in pool.weights)
    assert abs(sum(pool.weights) - 1.0) < 1e-9


def test_pool_sample_respects_weights():
    a, b = _pol('a'), _pol('b')
    pool = SnapshotPool([a, b], weights=[1.0, 0.0])
    for _ in range(30):
        assert pool.sample_weight() is a
    pool = SnapshotPool([a, b], weights=[0.5, 0.5])
    seen = {pool.sample_weight() for _ in range(60)}
    assert seen == {a, b}


def test_pool_callable_rotates_and_refreshes(tmp_path, monkeypatch):
    """池自身可调用(env 注入点): 轮换点重扫快照目录, 其余调用复用当前对手。

    评审 §2.1/§2.2 回归: 原 to_opponent_policy 内嵌套闭包 spawn 不可序列化;
    现池直接可调用, 轮换点经 refresh 自发现磁盘新快照。
    """
    calls = []
    monkeypatch.setattr(SnapshotPolicy, '__call__',
                        lambda self, obs: (calls.append(self), 'act')[1])
    a, b = _pol('a'), _pol('b')
    pool = SnapshotPool([a, b], weights=[1.0, 0.0])
    pool.RESAMPLE_EVERY = 2
    assert pool(None) == 'act' and calls == [a]      # 首次采样
    assert pool(None) == 'act' and calls == [a, a]   # 未到轮换点, 复用 a
    pool.weights = [0.0, 1.0]                        # 轮换点改权重
    assert pool(None) == 'act' and calls == [a, a, b]
    assert pool(None) == 'act' and calls == [a, a, b, b]


def test_pool_refresh_ingests_new_snapshots(tmp_path):
    """快照目录出现新 zip 后 refresh 并入池, 按路径去重且权重均匀(评审 §2.2)。"""
    base = _pol('4B')
    pool = SnapshotPool([base], snapshot_dir=str(tmp_path))
    (tmp_path / 'snap_100.zip').write_bytes(b'')
    (tmp_path / 'snap_100.vn.pkl').write_bytes(b'')
    pool.refresh()
    assert [p.name for p in pool.policies] == ['4B', 'snap_100.zip']
    assert len(pool.weights) == 2 and abs(sum(pool.weights) - 1.0) < 1e-9
    (tmp_path / 'snap_200.zip').write_bytes(b'')
    (tmp_path / 'snap_200.vn.pkl').write_bytes(b'')
    pool.refresh()
    assert [p.name for p in pool.policies] == \
           ['4B', 'snap_100.zip', 'snap_200.zip']
    pool.refresh()   # 幂等: 不去重复加入
    assert len(pool.policies) == 3
    # 无 .vn.pkl 的 zip 不入池(入池要求可加载统计)
    (tmp_path / 'snap_300.zip').write_bytes(b'')
    pool.refresh()
    assert len(pool.policies) == 3


def test_pool_state_roundtrip():
    pool = SnapshotPool([_pol('a'), _pol('b')], weights=[0.7, 0.3])
    state = pool.__getstate__()
    p2 = SnapshotPool.__new__(SnapshotPool)
    p2.__setstate__(state)
    assert [p.name for p in p2.policies] == ['a', 'b']
    assert len(p2.weights) == 2 and abs(sum(p2.weights) - 1.0) < 1e-9


def test_pool_pickle_roundtrip_keeps_snapshot_dir():
    """pickle 往返保留 snapshot_dir(worker 侧自发现新快照的通道, 评审 §2.2)。"""
    pool = SnapshotPool([_pol('a')], snapshot_dir='runs/x/snapshots')
    p2 = pickle.loads(pickle.dumps(pool))
    assert p2.snapshot_dir == 'runs/x/snapshots'
    assert [p.name for p in p2.policies] == ['a']
    assert p2._call_count == 0 and p2._current is None


def test_empty_pool_rejected():
    with pytest.raises(ValueError):
        SnapshotPool([])