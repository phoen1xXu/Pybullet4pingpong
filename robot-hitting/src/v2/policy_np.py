# src/v2/policy_np.py
"""PolicyNet 纯 numpy 前向(P3e 并行吞吐修复): worker 进程去掉 torch 依赖。

Why: bench_throughput 标定显示 24+ worker 因每进程 `import torch`(~1GB RSS)
内存崩溃(WinError 1455 / MemoryError), 16 worker 页文件抖动反而变慢。
而 worker 只做 rollout 前向(15k 参数小网络), torch 是纯负担 → numpy 化。

- 与 torch 版(PolicyNet)参数布局/顺序/数值行为逐位一致, θ 可直接互转;
- 仅实现前向(无 autograd) + 参数写入 + 确定性, 供 RolloutWorker 无 torch 环境使用;
- 数值细节与 policy_net.py 对齐: ELU(α=1.0)、LayerNorm(eps=1e-5, 通道维,
  affine 用 γ/β)、causal pad(left, k-1)×dilation、head 末帧、tanh。
"""
import numpy as np

# 与 policy_net.py 同源常量(单一真相源在 policy_net.py, 这里是镜像)
N_HISTORY = 8
IN_CH = 22
HID = 32
OUT_DIM = 8
_KERNEL = 3
_DILATIONS = (1, 2, 4)


def _elu(x):
    """ELU(α=1.0): x>0 → x, 否则 e^x − 1。"""
    return np.where(x > 0.0, x, np.exp(np.minimum(x, 0.0)) - 1.0)


def _layer_norm(x, gamma, beta, eps=1e-5):
    """通道维 LayerNorm:(C,) 均/方差的逐通道归一 + γ/β 仿射。x:(T,C)。"""
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * gamma + beta


class PolicyNp:
    """θ 扁平向量 → 前向(numpy)。θ 布局与 _PARAM_ORDER 完全一致。"""

    @property
    def flat_size(self):
        return _param_size()

    def __init__(self, flat_theta=None):
        self.theta = (np.zeros(_param_size(), dtype=np.float32)
                      if flat_theta is None
                      else np.asarray(flat_theta, dtype=np.float32))
        assert self.theta.size == _param_size(), f'{self.theta.size} != {_param_size()}'
        self._unpack()

    def set_flat_theta(self, theta):
        self.theta = np.asarray(theta, dtype=np.float32).copy()
        self._unpack()

    def _unpack(self):
        """按 _PARAM_ORDER 顺序拆参数张量(权重在前, bias 在后)。"""
        o, t = 0, self.theta
        self.params = []
        for name, shape in _TENSOR_SHAPES:
            n = int(np.prod(shape))
            self.params.append(t[o:o + n].reshape(shape))
            o += n
        assert o == t.size

    def act(self, obs):
        """(T,C) 帧窗 → (8,) 动作 ∈[-1,1]。输入 float32, 逐位对齐 torch 版。"""
        return self._forward(np.asarray(obs, dtype=np.float32))

    def _forward(self, x):
        """x:(T,C) → (8,)；各层结构镜像 policy_net.py forward。"""
        x = x.astype(np.float32)
        p = self.params
        idx = 0                                       # 每个 (weight, bias) 对取两次
        for _layer in range(3):
            conv_w, conv_b = p[idx], p[idx + 1]       # (Cout,Cin,k)
            idx += 2
            wg_w, wg_b = p[idx], p[idx + 1]
            idx += 2
            wu_w, wu_b = p[idx], p[idx + 1]
            idx += 2
            ln_g, ln_b = p[idx], p[idx + 1]
            idx += 2
            dil = _DILATIONS[_layer]
            h = _causal_conv1d(x, conv_w, conv_b, dil)
            h = _layer_norm(h, ln_g, ln_b)            # (T, HID) 通道维归一
            x = _gate(h, wg_w, wg_b, wu_w, wu_b)
        w, b = p[idx], p[idx + 1]                     # head
        out = x[-1] @ w.T + b
        return np.tanh(out)


def _causal_conv1d(x, weight, bias, dilation):
    """x:(T,Cin) → (T,Cout)。因果: 左侧 pad dilation·(k−1), 帧 t 只看 ≤t。"""
    cout, cin, k = weight.shape
    t = x.shape[0]
    pad = dilation * (k - 1)
    xp = np.zeros((t + pad, cin), dtype=np.float32)
    xp[pad:] = x
    out = np.empty((t, cout), dtype=np.float32)
    for i in range(cout):
        acc = np.zeros(t, dtype=np.float32)
        for j in range(k):
            acc += xp[dilation * j: dilation * j + t] @ weight[i, :, j]
        out[:, i] = acc + bias[i]
    return out


def _sigmoid(z):
    """sigmoid = 1/(1+e^{−z}), 与 torch 公式逐位一致。

    float32 下 e^{−z} 溢出 → inf → 1/(1+inf)=0, 与 torch 饱和行为相同;
    仅抑制 numpy 的溢出告警(数学结果不受影响)。
    """
    with np.errstate(over='ignore'):
        return 1.0 / (1.0 + np.exp(-z))


def _gate(h, wg_w, wg_b, wu_w, wu_b):
    """gate(h) = sigmoid(W_g h) ⊙ ELU(W_u h)(与 torch _gate 逐位一致)。"""
    g = _sigmoid(h @ wg_w.T + wg_b)
    u = _elu(h @ wu_w.T + wu_b)
    return g * u


# 13 个参数张量的形状(与 policy_net.py _PARAM_ORDER 同名序对应)
_TENSOR_SHAPES = (
    ('conv1.weight', (HID, IN_CH, _KERNEL)), ('conv1.bias', (HID,)),
    ('wg1.weight', (HID, HID)), ('wg1.bias', (HID,)),
    ('wu1.weight', (HID, HID)), ('wu1.bias', (HID,)),
    ('ln1.weight', (HID,)), ('ln1.bias', (HID,)),
    ('conv2.weight', (HID, HID, _KERNEL)), ('conv2.bias', (HID,)),
    ('wg2.weight', (HID, HID)), ('wg2.bias', (HID,)),
    ('wu2.weight', (HID, HID)), ('wu2.bias', (HID,)),
    ('ln2.weight', (HID,)), ('ln2.bias', (HID,)),
    ('conv3.weight', (HID, HID, _KERNEL)), ('conv3.bias', (HID,)),
    ('wg3.weight', (HID, HID)), ('wg3.bias', (HID,)),
    ('wu3.weight', (HID, HID)), ('wu3.bias', (HID,)),
    ('ln3.weight', (HID,)), ('ln3.bias', (HID,)),
    ('head.weight', (OUT_DIM, HID)), ('head.bias', (OUT_DIM,)),
)


def _param_size():
    return int(sum(np.prod(s) for _, s in _TENSOR_SHAPES))
