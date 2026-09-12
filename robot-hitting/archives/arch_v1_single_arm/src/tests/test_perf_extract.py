"""V5 训练吞吐抽取器的单元测试(报告六机时数据的口径护栏)。

锁的是三处口径:
- 步数取标量事件的 `step` 字段(每次 dump 写入当时的 num_timesteps);
- env 步数 = 步数 / n_envs(SB3 每次 collect_rollouts 推进一个向量步并做一次梯度更新,
  故这是恒等关系), 不由 TB 记录条数得来——记录条数有零星缺口, 见 tb_records 的用途;
- 训练期墙钟取首个到末个 env step 的 wall_time 差, 不含进程启动与开训前的热启动评估。
纯逻辑, 不读真实事件文件(那属 I/O 到 TB 私有格式, 由抽取脚本自身冒烟覆盖)。
运行: archives 根下 `../../.venv311/Scripts/python.exe -m pytest src/tests/test_perf_extract.py -q`
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pytest

from tools.v5_p2_perf_extract import summarize


def _mkrun(tmp_path, n_envs):
    d = tmp_path / f'run_n{n_envs}'
    d.mkdir()
    with open(d / 'run_manifest.json', 'w', encoding='utf-8') as fh:
        json.dump({'n_envs': n_envs}, fh)
    return str(d)


def _scalars(n_gate, t0=1000.0, wall=100.0, steps=3000):
    """门幅 n_gate 条(每条带当时的 step), 覆盖 t0 到 t0+wall。"""
    def series(n):
        return [(t0 + wall * i / max(n - 1, 1),
                 int(steps * i / max(n - 1, 1)), 0.0) for i in range(n)]
    return {'gate/actor/w_norm': series(n_gate),
            'time/fps': [(t0 + wall, steps, 34.0)]}


def test_update_rate_is_algebraic_identity(tmp_path):
    """env 步/s 必须恒等于 steps/s ÷ n_envs; 三者由同一步数与同一墙钟导出。"""
    run = _mkrun(tmp_path, 4)
    r = summarize(run, _scalars(n_gate=689, wall=100.0, steps=3000))
    assert r['steps'] == 3000
    assert r['env_steps'] == 750          # 3000/4, 不是 TB 记录条数 689
    assert r['steps_per_s'] == pytest.approx(30.0)
    assert r['updates_per_s'] == pytest.approx(7.5)
    assert r['updates_per_s'] == pytest.approx(r['steps_per_s'] / r['n_envs'])


def test_record_count_does_not_enter_the_rate(tmp_path):
    """护栏: TB 记录条数有缺口, 不得被当作 env 步数用。

    实测 thrbase(n_envs=4, 3000 步)门幅记录 689 条而理论 env 步数 750; 若照条数
    算更新率会虚低 8%。此用例固定住"条数只作诊断、不入率"这一事实。
    """
    run = _mkrun(tmp_path, 4)
    sparse = summarize(run, _scalars(n_gate=689, wall=100.0, steps=3000))
    dense = summarize(run, _scalars(n_gate=750, wall=100.0, steps=3000))
    assert sparse['tb_records'] == 689 and dense['tb_records'] == 750
    assert sparse['env_steps'] == dense['env_steps'] == 750
    assert sparse['updates_per_s'] == dense['updates_per_s']


def test_n_envs_read_from_manifest(tmp_path):
    """n_envs 取自 run_manifest, 是 env 步数与更新率的分母, 不得写死。"""
    sc = _scalars(n_gate=500, wall=100.0, steps=3000)
    assert summarize(_mkrun(tmp_path, 6), sc)['env_steps'] == 500
    assert summarize(_mkrun(tmp_path, 8), sc)['env_steps'] == 375
