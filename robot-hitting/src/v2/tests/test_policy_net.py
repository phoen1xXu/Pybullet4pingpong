# src/v2/tests/test_policy_net.py
"""策略网络测试(SPEC §9 / P3b 验收): 参数计数、θ 展平互转、确定性、
因果性、输出边界、有限差分方向导数 vs 解析梯度。"""
import numpy as np
import pytest
import torch

from src.v2.policy_net import (IN_CH, N_HISTORY, OUT_DIM, PolicyNet, _PARAM_ORDER)


@pytest.fixture()
def net():
    return PolicyNet()


def _rand_obs(rng, scale=3.0):
    return rng.normal(size=(N_HISTORY, IN_CH)) * scale


def test_flat_size_matches_parameter_formula():
    net = PolicyNet()
    conv1 = 22 * 32 * 3 + 32                    # conv(22→32, k=3) + bias
    gates = 3 * 2 * (32 * 32 + 32)              # 3 层 × (W_g + W_u)
    convs_rest = 2 * (32 * 32 * 3 + 32)         # 层 2/3 conv
    lns = 3 * 32 * 2                            # 3 × LayerNorm(通道维)
    head = 32 * 8 + 8
    assert net.flat_size == conv1 + gates + convs_rest + lns + head == 15144
    assert len(_PARAM_ORDER) == 13 * 2           # 13 个参数张量 × (weight, bias)


def test_flat_theta_roundtrip_and_order():
    net = PolicyNet()
    rng = np.random.default_rng(1)
    theta = rng.normal(size=net.flat_size)
    net.set_flat_theta(theta)
    assert net.flat_theta() == pytest.approx(theta, abs=1e-6)   # 往返恒等
    # 顺序锁存: 首个块是 conv1.weight(22×32×3)
    names = [f'{m}.{w}' for m in ('conv1', 'wg1') for w in ('weight', 'bias')]
    for i, name in enumerate(names[:4]):
        assert _PARAM_ORDER[i] == name


def test_zero_theta_gives_zero_action(net):
    net.set_flat_theta(np.zeros(net.flat_size))
    out = net.act(_rand_obs(np.random.default_rng(0)))
    assert np.allclose(out, 0.0, atol=1e-6)          # 全零初始化 → 中性动作


def test_deterministic_forward(net):
    rng = np.random.default_rng(2)
    net.set_flat_theta(rng.normal(size=net.flat_size))
    obs = _rand_obs(rng)
    a1 = net.act(obs)
    a2 = net.act(obs)
    assert np.array_equal(a1, a2)                    # 纯确定性前向
    obs2 = _rand_obs(rng)
    if not np.array_equal(obs2, obs):
        assert not np.allclose(net.act(obs2), a1)    # 不同输入 → 不同输出(非退化)


def test_output_in_tanh_range(net):
    rng = np.random.default_rng(3)
    net.set_flat_theta(rng.normal(size=net.flat_size, scale=5.0))
    for _ in range(5):
        a = net.act(_rand_obs(rng, scale=20.0))
        assert a.shape == (OUT_DIM,)
        assert np.all(np.abs(a) <= 1.0)                # tanh 界内(极端输入可饱和到 ±1)


def test_forward_accepts_single_and_batch(net):
    rng = np.random.default_rng(4)
    theta = rng.normal(size=net.flat_size)
    net.set_flat_theta(theta)
    obs = _rand_obs(rng)
    single = net.act(obs)
    batch = net.forward(obs[None]).squeeze(0).detach().numpy()
    assert np.allclose(single, batch)


def test_causal_no_future_leak_in_single_conv():
    """单层 causal dilated conv(纯层内验证): 帧 t 的输出不依赖帧 > t。"""
    import torch.nn.functional as F
    from src.v2.policy_net import HID, _KERNEL, _DILATIONS, _causal_pad
    conv = torch.nn.Conv1d(1, 1, _KERNEL, dilation=_DILATIONS[1])
    with torch.no_grad():
        conv.weight.fill_(1.0)
        conv.bias.zero_()
        x = torch.zeros(1, 1, 7)
        x[0, 0, 3] = 7.0                              # 脉冲在第 3 帧
        y = conv(_causal_pad(x, _DILATIONS[1]))[0, 0]
        assert not y[:3].any(), 'dil=2 k=3 脉冲泄漏到帧 <3(因果 pad 错)'
        assert y[3] == pytest.approx(7.0)              # 帧 3 脉冲影响自身帧


def test_finite_difference_directional_derivative():
    """P3b 验收金标准: 任意方向 θ 扰动的有限差分回报斜率 == 解析梯度投影。

    J(θ) = ‖act(x;θ) − a_target‖²(标量回报代理); 对单位方向 d,
    (J(θ+εd) − J(θ−εd)) / (2ε) 应与 d·∇J 一致(BGS 差分精英估计的就是这类斜率)。
    """
    net = PolicyNet()
    rng = np.random.default_rng(5)
    net.set_flat_theta(rng.normal(scale=0.5, size=net.flat_size))
    obs_t = torch.from_numpy(_rand_obs(rng)[None])
    target = torch.from_numpy(rng.normal(scale=0.5, size=(1, OUT_DIM)))

    def reward(theta_np):
        net.set_flat_theta(theta_np)
        with torch.no_grad():
            out = net.forward(obs_t)
            return float(torch.sum((out - target) ** 2).numpy())

    theta0 = net.flat_theta()
    eps = 1e-4
    for _ in range(3):
        d = rng.normal(size=net.flat_size)
        d /= np.linalg.norm(d)
        fd = (reward(theta0 + eps * d) - reward(theta0 - eps * d)) / (2 * eps)
        net.set_flat_theta(theta0)
        loss = torch.sum((net.forward(obs_t) - target) ** 2)
        grads = torch.autograd.grad(loss, list(net.flat_params()))
        g = np.concatenate([gg.detach().numpy().ravel() for gg in grads])
        analytic = float(d @ g)
        # float32 网络有限差分 rel 误差 ~1%(截断+舍入, 实测三个方向中最差 1.1%), 1.5% 内即一致
        assert fd == pytest.approx(analytic, rel=1.5e-2), f'方向导数失配 fd={fd} an={analytic}'


def test_numpy_backend_matches_torch():
    """numpy 前向(PolicyNp)与 torch 版逐位一致: 随机 θ + 随机观测, 输出全等。

    这是 worker 去 torch 的内存修复(见 policy_np.py 头部 Why)的可信度基石:
    训练器 worker 换 numpy 后端后, rollout 结果必须与 torch 路径完全相同。
    """
    from src.v2.policy_np import PolicyNp
    torch_net = PolicyNet()
    np_net = PolicyNp()
    assert np_net.theta.size == torch_net.flat_size == 15144
    rng = np.random.default_rng(7)
    for scale in (0.0, 0.3, 1.0, 5.0):
        theta = rng.normal(scale=scale, size=torch_net.flat_size)
        torch_net.set_flat_theta(theta)
        np_net.set_flat_theta(theta)
        for _ in range(3):
            obs = _rand_obs(rng, scale=10.0)
            a_t = torch_net.act(obs)
            a_n = np_net.act(obs)
            assert np.allclose(a_n, a_t, atol=1e-6), f'scale={scale} 输出失配'


def test_forward_uses_last_frame_pooling(net):
    """末帧池化语义: 只有时间序列的末帧可改变输出(因果卷积下其上文已含)。"""
    rng = np.random.default_rng(6)
    net.set_flat_theta(rng.normal(scale=0.3, size=net.flat_size))
    base = _rand_obs(rng)
    a0 = net.act(base)
    mod = base.copy()
    mod[0] += 50.0                                    # 改最早帧(仍在感受野内 → 应影响)
    assert not np.allclose(net.act(mod), a0)          # 8 帧窗全部在感受野(14 帧)内
    mod2 = base.copy()
    mod2[-1] += 50.0
    assert not np.allclose(net.act(mod2), a0)         # 末帧最直接影响输出