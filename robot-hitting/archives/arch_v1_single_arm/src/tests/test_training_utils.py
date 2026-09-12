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
    assert d['rally/mean'] == 2.0         # (3 + 1) / 2
    assert d['rally/max'] == 3
    assert 'rally/p90' in d
    assert d['outcome/success_rate'] == 1.0
    # 落点统计需样本 >20 才记录(沿旧逻辑), 4 样本不触发

def _sac_stub(learning_rate=1e-3):
    """真实 SAC + 便宜环境(Pendulum): 预热钩子必须对得上 SB3 的实际实现。

    这里刻意不用假模型 —— 要锁的两条回归都在 SB3 里: ① `SAC.train()` 每次入口都用
    lr_schedule 覆写**所有**优化器 param_group; ② `save()` 是 `self.__dict__.copy()`
    后整字典 cloudpickle。
    """
    import gymnasium as gym
    from stable_baselines3 import SAC
    from stable_baselines3.common.logger import Logger
    model = SAC('MlpPolicy', gym.make('Pendulum-v1'),
                learning_rate=learning_rate, seed=0)
    model.set_logger(Logger(None, []))   # 不落盘的静默 logger
    return model


def test_actor_warmup_freezes_only_actor():
    """预热期只冻 actor 与熵系数, critic 照常按原学习率训练。

    回归: 挂钩点必须在 `_update_learning_rate` 之后。若改成在回调里直接写
    param_group['lr'], 下一次 SAC.train() 会把它整片覆写回去 —— 冻结静默失效。
    """
    model = _sac_stub()
    try:
        cb = st.ActorWarmupCallback(freeze_steps=100, ramp_steps=200)
        cb.init_callback(model)
        opts = [model.actor.optimizer, model.critic.optimizer,
                model.ent_coef_optimizer]
        get = lambda: tuple(round(o.param_groups[0]['lr'], 8) for o in opts)

        model.num_timesteps = 50           # 冻结期
        model._update_learning_rate(opts)
        a, c, e = get()
        assert a == 0.0 and e == 0.0, f'预热期 actor/熵系数未冻结: {get()}'
        assert c == 1e-3, f'预热期 critic 被误冻: {get()}'

        model.num_timesteps = 200          # 放开期中点: 系数 0.5
        model._update_learning_rate(opts)
        a, c, e = get()
        assert a == 5e-4 and e == 5e-4 and c == 1e-3, get()

        model.num_timesteps = 400          # 放开完毕
        model._update_learning_rate(opts)
        assert get() == (1e-3, 1e-3, 1e-3), get()
    finally:
        model.get_env().close()


def test_actor_warmup_hook_keeps_model_saveable(tmp_path):
    """装了预热钩子的模型必须仍能存 checkpoint。

    回归: 早先版本把闭包挂在模型实例上, 而 SB3 的 `save()` 是
    `data = self.__dict__.copy()` 之后把整个字典交给 cloudpickle —— 闭包顺着
    callback → logger → 日志后端把线程锁拖进序列化, 存盘直接
    `TypeError: cannot pickle '_thread.lock' object`。钩子改为模块级函数、
    实例上只留两个 int 后不再有这个问题。
    """
    model = _sac_stub()
    try:
        cb = st.ActorWarmupCallback(freeze_steps=100, ramp_steps=200)
        cb.init_callback(model)
        model.save(tmp_path / 'ckpt')      # 不抛即通过
        assert (tmp_path / 'ckpt.zip').exists()
    finally:
        model.get_env().close()
