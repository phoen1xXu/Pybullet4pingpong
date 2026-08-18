"""训练骨架单测: run_manifest 与 outcome/rally logger 的统计语义。"""
import json
from types import SimpleNamespace

import numpy as np

from src.training import sb3_training as st


class FakeLogger:
    """最小 TB logger 替身: 只收集 (key, value)。"""

    def __init__(self):
        self.records = []

    def record(self, key, value):
        self.records.append((key, value))


def _attach_fake_model_logger(callback, step_locals=None):
    """SB3 的 BaseCallback.logger 是 self.model.logger, 挂假 model 即可。"""
    logger = FakeLogger()
    callback.model = SimpleNamespace(logger=logger)
    if step_locals is not None:
        callback.locals = dict(step_locals)
    return logger


def test_write_run_manifest_contains_lineage(tmp_path):
    m = st.write_run_manifest(
        str(tmp_path), run_name='slotest', resume_from='runs/parent/final_model.zip',
        total_timesteps=1000, n_envs=4,
        config={'serve_x_range': '(-0.5, 0.5)'},
    )
    with open(tmp_path / 'run_manifest.json', encoding='utf-8') as f:
        saved = json.load(f)
    assert saved['run_name'] == 'slotest'
    assert saved['resume_from'].endswith('parent/final_model.zip')
    assert saved['total_timesteps'] == 1000
    assert saved['config']['serve_x_range'] == '(-0.5, 0.5)'
    assert saved['git_sha'] is None or len(saved['git_sha']) > 0
    assert 'timestamp' in saved
    assert m['n_envs'] == 4


def test_outcome_logger_rates_via_step():
    cb = st.OutcomeLogger(window=100)
    logger = _attach_fake_model_logger(cb, {'infos': [
        {'outcome': 'hit_and_land_opponent', 'landing_dist_to_target': 0.1},
        {'outcome': 'hit_and_land_opponent', 'landing_dist_to_target': 0.2},
        {'outcome': 'hit_but_net'},
        {'outcome': 'missed'},
    ]})
    cb._on_step()
    cb._on_rollout_end()

    d = dict(logger.records)
    assert d['outcome/success_rate'] == 0.5
    assert d['outcome/hit_and_land_opponent'] == 0.5
    assert d['outcome/hit_but_net'] == 0.25
    assert d['outcome/missed'] == 0.25
    assert np.isclose(d['outcome/landing_dist_mean'], 0.15)


def test_rally_logger_records_rally_and_track():
    cb = st.RallyLogger(window=100)
    # 一次 3 拍回合(前两拍无 rally 字段) + 一次 1 拍回合
    logger = _attach_fake_model_logger(cb, {'infos': [
        {'outcome': 'hit_and_land_opponent', 'land_xy': [0.0, 0.5],
         'return_target_2d': [0.0, 0.5]},
        {'outcome': 'hit_and_land_opponent', 'land_xy': [0.0, 0.5],
         'return_target_2d': [0.0, 0.5]},
        {'outcome': 'hit_and_land_opponent', 'land_xy': [0.05, 0.5],
         'return_target_2d': [0.0, 0.5], 'rally_length': 3},
        {'outcome': 'hit_and_land_opponent', 'land_xy': [0.1, 1.0],
         'return_target_2d': [0.0, 1.0], 'rally_length': 1},
    ], 'dones': [False, False, True, True]})
    cb._on_step()
    cb._on_rollout_end()

    d = dict(logger.records)
    assert d['rally/avg'] == 2.0         # (3 + 1) / 2
    assert d['rally/max'] == 3
    assert d['land/track_err'] == np.mean([0.0, 0.0, 0.05, 0.1])  # 4 次偏差均值
    assert 'land/std_x' in d
    # 斜率/相关性需样本 >30 才记录(与 train_stage4 旧逻辑一致), 此处不触发