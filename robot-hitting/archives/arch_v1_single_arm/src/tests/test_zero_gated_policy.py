"""V5 零门控策略单元测试(V5_PLAN §6.2)。纯 torch, 不启动 pybullet。

覆盖: 门零时与 4B 逐点一致(真实 4B 权重对照)、门扰动后行为分离、state_dict
键完备(4B 键全部可搬运)、SAC save/load 往返(自定义 policy_class 反序列化路径)、
门幅监控指标(gate_norms 与 GateMagnitudeCallback 的键与起点值)。
运行: archives 根下 `../../.venv311/Scripts/python.exe -m pytest src/tests/test_zero_gated_policy.py -q`
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import pytest
import torch as th

from stable_baselines3 import SAC
from stable_baselines3.common.logger import configure
from tools.v5_p2_carry_over import carry_over, verify_pointwise
from src.obs_layout import OBS_DIM
from src.policies.zero_gated import GateMagnitudeCallback, gate_norms

MODEL_4B = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    'runs', 'sac_stage4b_spread', 'final_model.zip')


@pytest.fixture(scope='module')
def pair():
    """(4B 模型, 零门控搬运后的新模型)。仅 load, 不碰物理。"""
    if not os.path.exists(MODEL_4B):
        pytest.skip('4B 权重缺失(runs/sac_stage4b_spread)')
    model, _carried, _gate_max, _max_diff = carry_over()
    model4 = SAC.load(MODEL_4B)
    return model4, model


def test_gate_stays_zero_after_carry(pair):
    _model4, model = pair
    sd = model.policy.state_dict()
    for k in ('actor.gate.weight', 'actor.gate.bias',
              'critic.qf0.gate.weight', 'critic.qf0.gate.bias',
              'critic.qf1.gate.weight', 'critic.qf1.gate.bias',
              'critic_target.qf1.gate.weight', 'critic_target.qf1.gate.bias'):
        assert k in sd, k
        assert float(sd[k].abs().max()) == 0.0, k
    # 编码器是随机初始化(非零), 且键已挂载
    assert 'actor.gap_encoder.0.weight' in sd
    assert float(sd['actor.gap_encoder.0.weight'].abs().max()) > 0.0


def test_pointwise_identity_with_4b(pair):
    model4, model = pair
    max_diff = verify_pointwise(model4, model)
    assert max_diff < 1e-5, f'门零时与 4B 不一致: max_diff={max_diff}'


def test_state_dict_keys_superset_of_4b(pair):
    model4, model = pair
    sd4 = model4.policy.state_dict()
    sd = model.policy.state_dict()
    for k, v in sd4.items():
        assert k in sd, f'4B 键 {k} 缺失'
        assert tuple(sd[k].shape) == tuple(v.shape), k
    # 新增门控键必须存在
    assert any('gate' in k for k in sd)


def test_gate_perturbation_changes_output(pair):
    model4, model = pair
    x = th.rand(8, OBS_DIM)
    with th.no_grad():
        before = model.policy.actor(x, deterministic=True)
        model.policy.actor.gate.weight.add_(1.0)
        after = model.policy.actor(x, deterministic=True)
        old = model4.policy.actor(x[:, :10], deterministic=True)
        model.policy.actor.gate.weight.zero_()  # 复原, 不污染后续用例
    assert float((after - before).abs().max()) > 1e-3, '门扰动应改变输出'
    assert not th.allclose(before, after, atol=1e-6)
    # 门零时 before 与 4B 一致(与 test_pointwise 同一语义, 快速复核)
    assert th.allclose(before, old, atol=1e-5)


def test_save_load_roundtrip(tmp_path, pair):
    _model4, model = pair
    p = str(tmp_path / 'warm.zip')
    model.save(p)
    m2 = SAC.load(p)  # 自定义 policy_class 反序列化路径
    x = th.rand(16, OBS_DIM)
    with th.no_grad():
        a1 = model.policy.actor(x, deterministic=True)
        a2 = m2.policy.actor(x, deterministic=True)
    assert th.allclose(a1, a2, atol=1e-6)  # load 后权重逐位保持


def test_actor_architecture_shapes(pair):
    _model4, model = pair
    a = model.policy.actor
    assert a.latent_pi[0].in_features == 10
    assert a.latent_pi[0].out_features == 256
    assert a.gap_encoder[0].out_features == 128
    assert a.gate.weight.shape == (256, 128)
    c = model.policy.critic
    assert c.qf0[0].in_features == 19  # 4B 同构: obs10 + act9
    assert c.qf0.gap_encoder[0].out_features == 128


def test_gate_metrics_start_at_zero(pair):
    """搬运后门全零: 三条曲线起点必须都是 0, 这是消融读表的基线。"""
    _model4, model = pair
    norms = gate_norms(model.policy)
    assert set(norms) == {'actor', 'qf0', 'qf1'}
    for name, (w, b, rel) in norms.items():
        assert w == 0.0, name
        assert b == 0.0, name
        assert rel == 0.0, name


def test_gate_metrics_track_weight_change(pair):
    """门一动, 范数与相对幅值同步离开零点。"""
    _model4, model = pair
    g = model.policy.actor.gate
    try:
        with th.no_grad():
            g.weight.add_(0.01)
            g.bias.add_(0.02)
        w, b, rel = gate_norms(model.policy)['actor']
    finally:
        with th.no_grad():
            g.weight.zero_()
            g.bias.zero_()
    assert w > 0.0 and b > 0.0
    assert rel > 0.0
    # 复原后回到基线, 不污染其他用例
    assert gate_norms(model.policy)['actor'] == (0.0, 0.0, 0.0)


def test_gate_callback_records_all_nine_keys(tmp_path, pair):
    _model4, model = pair
    # carry_over 构造的模型没有 logger(SB3 仅在给 tensorboard_log 时建),
    # 训练路径由 learn() 建; 此处装一个 CSV logger 走同一条 record 通路。
    model.set_logger(configure(str(tmp_path), ['csv']))
    cb = GateMagnitudeCallback()
    cb.init_callback(model)
    assert cb._on_step() is True
    for net in ('actor', 'qf0', 'qf1'):
        for metric in ('w_norm', 'b_norm', 'w_rel'):
            assert f'gate/{net}/{metric}' in model.logger.name_to_value
    assert set(model.logger.name_to_value.values()) == {0.0}  # 门零起点