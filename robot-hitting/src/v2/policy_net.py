# src/v2/policy_net.py
"""回球策略网络(SPEC §9 定稿) + BGS 参数展平互转(§8.1.1/P3b)。

结构(参数 ~15.1k, 公式 22×32×3×2 + 32×32×3×2×2 + 32×8 ≈ 14.7k 同量级;
SPEC 草稿期 "1.6k/~2k" 为笔误, 已按公式修正):
  x (T=8, C=22) → causal dilated conv1d×3(22→32→32→32, k=3, dil=1/2/4)
  → 每层 gate(sigmoid(W_g h) ⊙ ELU(W_u h)) + LayerNorm(通道维)
  → 取末帧 → Linear(32→8) → tanh(归一化关节速度 → §6.2 映射)
- 因果: 每层左侧 padding=dilation·(k-1), 帧 t 输出不看未来帧;
- θ 互转: 显式参数名序展平/写回(BGS 直接扰动全参数向量, 见 bgs.py);
- 归一化: 输入帧归一化属 BGS 训练器侧(§8.1.6), 本模块只做网络前向。
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_HISTORY = 8
IN_CH = 22            # ball_pos3 + ball_vel3 + joint_pos8 + joint_vel8
HID = 32
OUT_DIM = 8
_KERNEL = 3
_DILATIONS = (1, 2, 4)


def _causal_pad(x, dilation):
    """(B,C,T) 左侧 pad dilation·(k-1) → 帧 t 输出仅用输入 ≤t(未来零泄漏)。"""
    return F.pad(x, (dilation * (_KERNEL - 1), 0))

# 参数写入顺序(单一真相源: 与 forward 中的模块使用顺序一致)
_PARAM_ORDER = [f'{n}.{w}' for n in ('conv1', 'wg1', 'wu1', 'ln1',
                                     'conv2', 'wg2', 'wu2', 'ln2',
                                     'conv3', 'wg3', 'wu3', 'ln3',
                                     'head')
                for w in ('weight', 'bias')]


def _gate(h, wg, bg, wu, bu):
    """gate(h) = sigmoid(W_g h) ⊙ ELU(W_u h)(GRU 式门控, SPEC §9 选项 A)。"""
    return torch.sigmoid(torch.nn.functional.linear(h, wg, bg)) \
        * torch.nn.functional.elu(torch.nn.functional.linear(h, wu, bu))


class PolicyNet(nn.Module):
    def __init__(self, n_history=N_HISTORY):
        super().__init__()
        self.n_history = n_history
        self.conv1 = nn.Conv1d(IN_CH, HID, _KERNEL, dilation=_DILATIONS[0])
        self.wg1, self.wu1 = self._gate_pair()
        self.ln1 = nn.LayerNorm(HID)
        self.conv2 = nn.Conv1d(HID, HID, _KERNEL, dilation=_DILATIONS[1])
        self.wg2, self.wu2 = self._gate_pair()
        self.ln2 = nn.LayerNorm(HID)
        self.conv3 = nn.Conv1d(HID, HID, _KERNEL, dilation=_DILATIONS[2])
        self.wg3, self.wu3 = self._gate_pair()
        self.ln3 = nn.LayerNorm(HID)
        self.head = nn.Linear(HID, OUT_DIM)
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)              # θ=0 → 零动作(训练起点中性)

    @staticmethod
    def _gate_pair():
        return nn.Linear(HID, HID), nn.Linear(HID, HID)

    # ---------- 前向 ----------
    def forward(self, x):
        """x: (B, T, C) 或 (T, C); 返回 (B, 8) tanh 归一化动作。"""
        single = x.ndim == 2
        x = torch.as_tensor(x, dtype=torch.float32)
        if single:
            x = x[None]
        assert x.shape[1:] == (self.n_history, IN_CH), x.shape
        x = x.transpose(1, 2)                       # (B, C, T)
        for conv, wg, wu, ln in ((self.conv1, self.wg1, self.wu1, self.ln1),
                                 (self.conv2, self.wg2, self.wu2, self.ln2),
                                 (self.conv3, self.wg3, self.wu3, self.ln3)):
            h = conv(_causal_pad(x, conv.dilation[0]))
            # LayerNorm 通道维: (B,C,T) → (B,T,C) 归一后直通 gate(线性作用于通道维)
            h = ln(h.transpose(1, 2))
            x = _gate(h, wg.weight, wg.bias, wu.weight, wu.bias).transpose(1, 2)
        out = self.head(x[:, :, -1])                # 取末帧(因果卷积后帧 t 只用 ≤t 输入)
        return torch.tanh(out)

    def act(self, obs):
        """(T, C) 帧窗 → (8,) numpy 动作 ∈ [-1, 1](与 env 8 维速度指令对齐)。"""
        with torch.no_grad():
            return self.forward(obs).squeeze(0).numpy()

    # ---------- BGS 参数展平互转 ----------
    @property
    def flat_size(self):
        return sum(int(np.prod(p.shape)) for p in self.flat_params())

    def flat_params(self):
        d = dict(self.named_parameters())
        return [d[name] for name in _PARAM_ORDER]

    def flat_theta(self):
        return np.concatenate([p.detach().numpy().ravel() for p in self.flat_params()])

    def set_flat_theta(self, theta):
        """按 _PARAM_ORDER 写回(θ 来源: BGS 扰动后的全参数向量)。"""
        theta = np.asarray(theta, dtype=np.float32)
        assert theta.size == self.flat_size, f'{theta.size} != {self.flat_size}'
        offset = 0
        for p in self.flat_params():
            n = int(np.prod(p.shape))
            p.data.copy_(torch.from_numpy(theta[offset:offset + n]).reshape(p.shape))
            offset += n