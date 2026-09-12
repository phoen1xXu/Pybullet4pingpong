# src/policies/zero_gated.py
"""V5 零门控策略类(V5_PLAN §6.2): 来球 10D 走 4B 原主干, 历史/对手 23D 走新编码器,
零初始化门加性汇入, 门零时新策略与 4B 输出逐位一致。

SB3 约束(已读 2.3.2 源码确认):
- SACPolicy._build 调无参 make_actor() / make_critic(None), critic_target 由
  make_critic(None) 构造后 load_state_dict(critic);
- SAC.load 反序列化 policy_class 后按构造参数重建, 门参数必须保留在
  policy_kwargs 与构造函数签名中, 否则 load 时 state_dict 键错硬失败;
- ContinuousCritic.q_networks 由 create_mlp(features_dim+action_dim, 1, ...) 产出,
  键名 qfN.{0,1,2,3,4}; Actor.latent_pi 键名 latent_pi.{0,1,2,3}。
"""
from typing import Any, Dict, List, Optional, Tuple, Type, Union

import torch as th
from gymnasium import spaces
from torch import nn

from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.policies import ContinuousCritic
from stable_baselines3.common.preprocessing import get_action_dim
from stable_baselines3.common.torch_layers import (
    BaseFeaturesExtractor, FlattenExtractor, create_mlp,
)
from stable_baselines3.common.type_aliases import PyTorchObs, Schedule
from stable_baselines3.sac.policies import Actor, LOG_STD_MAX, LOG_STD_MIN, SACPolicy

# 观测分块(与 CompetitiveRallyEnv 33D 布局一致)
BALL_DIM = 10            # 来球块, 语义与 4B 完全一致
GAP_DIM = 23             # 历史 20 + 对手 3
GAP_NET_ARCH = [128]     # 编码器单层起步(V5_PLAN §8)


class GatedMLP(nn.Sequential):
    """残差门 MLP: 前 5 层与 SB3 create_mlp 输出同构(SB3 键名 0..4, 可直拷 4B 权重),
    门贡献加在第二隐藏层之后、输出头之前; 门零时输出与主干单独前向逐位一致。

    输入 = concat([obs, actions]), 布局为 [ball(10) | gap(23) | act(9)]:
    主干吃两端(ball+act, 与 4B 的 19D 同语义), 门编码器吃中间 gap 块。
    """

    def __init__(self, in_dim: int, gap_dim: int, hidden: int,
                 activation_fn: Type[nn.Module] = nn.ReLU, out_dim: int = 1,
                 gap_net_arch: Optional[List[int]] = None,
                 ball_dim: int = BALL_DIM):
        super().__init__(
            nn.Linear(in_dim, hidden), activation_fn(),
            nn.Linear(hidden, hidden), activation_fn(),
            nn.Linear(hidden, out_dim),
        )
        self.ball_dim = ball_dim
        self.gap_dim = gap_dim
        self.gap_encoder = nn.Sequential(*create_mlp(
            gap_dim, -1, gap_net_arch or GAP_NET_ARCH, activation_fn))
        self.gate = nn.Linear(gap_net_arch[-1] if gap_net_arch else GAP_NET_ARCH[-1], hidden)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, x: th.Tensor) -> th.Tensor:
        base = th.cat([x[:, :self.ball_dim],
                       x[:, self.ball_dim + self.gap_dim:]], dim=1)
        gap = x[:, self.ball_dim:self.ball_dim + self.gap_dim]
        h = self[3](self[2](self[1](self[0](base))))
        h = h + self.gate(self.gap_encoder(gap))
        return self[4](h)


class ZeroGatedActor(Actor):
    """Act 动作者: 来球块走 4B 原 latent_pi(键名不变, 权重直拷), 新增块走编码器+零门。"""

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Box,
        net_arch: List[int],
        features_extractor: nn.Module,
        features_dim: int,
        activation_fn: Type[nn.Module] = nn.ReLU,
        use_sde: bool = False,
        log_std_init: float = -3,
        full_std: bool = True,
        use_expln: bool = False,
        clip_mean: float = 2.0,
        normalize_images: bool = True,
        ball_dim: int = BALL_DIM,
        gap_net_arch: List[int] = GAP_NET_ARCH,
    ):
        super().__init__(
            observation_space, action_space, net_arch, features_extractor, features_dim,
            activation_fn, use_sde, log_std_init, full_std, use_expln, clip_mean,
            normalize_images,
        )
        # 覆盖主干为来球块网络(latent_pi.{0,2} 键名与 4B 一致), 并接入门控编码器
        self.ball_dim = ball_dim
        self.gap_net_arch = gap_net_arch
        self.latent_pi = nn.Sequential(*create_mlp(
            ball_dim, -1, net_arch, activation_fn))
        self.gap_encoder = nn.Sequential(*create_mlp(
            features_dim - ball_dim, -1, gap_net_arch, activation_fn))
        self.gate = nn.Linear(gap_net_arch[-1], net_arch[-1])
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def _get_constructor_parameters(self) -> Dict[str, Union[bool, int, float, List[int], nn.Module, Type[nn.Module]]]:
        data = super()._get_constructor_parameters()
        data.update(dict(ball_dim=self.ball_dim, gap_net_arch=self.gap_net_arch))
        return data

    def get_action_dist_params(self, obs: PyTorchObs) -> Tuple[th.Tensor, th.Tensor, Dict[str, th.Tensor]]:
        features = self.extract_features(obs, self.features_extractor)
        ball, gap = th.split(features, [self.ball_dim, features.shape[1] - self.ball_dim], dim=1)
        latent_pi = self.latent_pi(ball) + self.gate(self.gap_encoder(gap))
        mean_actions = self.mu(latent_pi)
        if self.use_sde:
            return mean_actions, self.log_std, dict(latent_sde=latent_pi)
        log_std = th.clamp(self.log_std(latent_pi), LOG_STD_MIN, LOG_STD_MAX)
        return mean_actions, log_std, {}


class ZeroGatedCritic(ContinuousCritic):
    """Q 网络: [obs10, act9] 走 4B 原结构(qfN.{0,2,4} 键名不变), 新增块走编码器+零门。"""

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Box,
        net_arch: List[int],
        features_extractor: BaseFeaturesExtractor,
        features_dim: int,
        activation_fn: Type[nn.Module] = nn.ReLU,
        normalize_images: bool = True,
        n_critics: int = 2,
        share_features_extractor: bool = True,
        ball_dim: int = BALL_DIM,
        gap_net_arch: List[int] = GAP_NET_ARCH,
    ):
        super().__init__(
            observation_space, action_space, net_arch, features_extractor, features_dim,
            activation_fn, normalize_images, n_critics, share_features_extractor,
        )
        self.ball_dim = ball_dim
        self.gap_net_arch = gap_net_arch
        # 替换 q_networks 为门控版(qfN.{0..4} 键与 4B 同构)
        for idx in range(n_critics):
            q_net = GatedMLP(in_dim=ball_dim + get_action_dim(action_space),
                             gap_dim=features_dim - ball_dim,
                             hidden=net_arch[-1], activation_fn=activation_fn,
                             gap_net_arch=gap_net_arch, ball_dim=ball_dim)
            self.q_networks[idx] = q_net
            self.add_module(f'qf{idx}', q_net)

    def _get_constructor_parameters(self) -> Dict[str, Any]:
        data = super()._get_constructor_parameters()
        data.update(dict(ball_dim=self.ball_dim, gap_net_arch=self.gap_net_arch))
        return data


class ZeroGatedSACPolicy(SACPolicy):
    """零门控 SAC 策略: 组装路径全部沿用 SACPolicy._build, 仅换带门组件。"""

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Box,
        lr_schedule: Schedule,
        net_arch: Optional[Union[List[int], Dict[str, List[int]]]] = None,
        activation_fn: Type[nn.Module] = nn.ReLU,
        use_sde: bool = False,
        log_std_init: float = -3,
        use_expln: bool = False,
        clip_mean: float = 2.0,
        features_extractor_class: Type[BaseFeaturesExtractor] = FlattenExtractor,
        features_extractor_kwargs: Optional[Dict[str, Any]] = None,
        normalize_images: bool = True,
        optimizer_class: Type[th.optim.Optimizer] = th.optim.Adam,
        optimizer_kwargs: Optional[Dict[str, Any]] = None,
        n_critics: int = 2,
        share_features_extractor: bool = False,
        ball_dim: int = BALL_DIM,
        gap_net_arch: List[int] = GAP_NET_ARCH,
    ):
        self.ball_dim = ball_dim
        self.gap_net_arch = gap_net_arch
        super().__init__(
            observation_space, action_space, lr_schedule, net_arch, activation_fn,
            use_sde, log_std_init, use_expln, clip_mean, features_extractor_class,
            features_extractor_kwargs, normalize_images, optimizer_class,
            optimizer_kwargs, n_critics, share_features_extractor,
        )

    def make_actor(self, features_extractor: Optional[BaseFeaturesExtractor] = None) -> Actor:
        actor_kwargs = self._update_features_extractor(self.actor_kwargs, features_extractor)
        actor_kwargs.update(dict(ball_dim=self.ball_dim, gap_net_arch=self.gap_net_arch))
        return ZeroGatedActor(**actor_kwargs).to(self.device)

    def make_critic(self, features_extractor: Optional[BaseFeaturesExtractor] = None) -> ContinuousCritic:
        critic_kwargs = self._update_features_extractor(self.critic_kwargs, features_extractor)
        critic_kwargs.update(dict(ball_dim=self.ball_dim, gap_net_arch=self.gap_net_arch))
        return ZeroGatedCritic(**critic_kwargs).to(self.device)

    def _get_constructor_parameters(self) -> Dict[str, Any]:
        data = super()._get_constructor_parameters()
        data.update(dict(ball_dim=self.ball_dim, gap_net_arch=self.gap_net_arch))
        return data


# 三个在线门控网: (网络, 门参数路径, 门所汇入的主干层路径)。
# 判读口径(此处是单一真相源, 供消融读表):
#   w_norm 从 0 起步 —— 长期贴零说明新增路径从未启用, 此时"记忆无用"的结论
#   是优化失败而非科学结论; w_rel = w_norm / 主干层范数, 给出与继承主干同尺度的
#   相对幅值, 训练起点为 0 且无上界。
_GATED_LAYERS = {
    'actor': ('actor.gate', 'actor.latent_pi.2'),
    'qf0': ('critic.qf0.gate', 'critic.qf0.2'),
    'qf1': ('critic.qf1.gate', 'critic.qf1.2'),
}


def gate_norms(policy) -> Dict[str, Tuple[float, float, float]]:
    """三个在线门的 (权重范数, 偏置范数, 相对主干层范数)。

    路径不存在时直接 KeyError —— 结构变了要响, 不能静默少记几条曲线。
    不含 critic_target: 它是 critic 的 polyak 副本, 同向但滞后, 记录无增量信息。
    """
    sd = policy.state_dict()
    out = {}
    for name, (gate_path, base_path) in _GATED_LAYERS.items():
        w = float(sd[f'{gate_path}.weight'].detach().norm())
        b = float(sd[f'{gate_path}.bias'].detach().norm())
        base = float(sd[f'{base_path}.weight'].detach().norm())
        out[name] = (w, b, w / base if base > 0.0 else float('nan'))
    return out


class GateMagnitudeCallback(BaseCallback):
    """把三个门控网的幅值写进 TensorBoard, 每个 env step 一条。

    不间隔记录: SB3 的 logger 每次 dump 后清空 name_to_value, 隔步记的键会在
    两次 dump 之间缺席, 曲线上留缺口。门参数量级小(每网约 36k), 三个范数的
    开销相对物理仿真可忽略。
    """

    def _on_step(self) -> bool:
        for name, (w, b, rel) in gate_norms(self.model.policy).items():
            self.logger.record(f'gate/{name}/w_norm', w)
            self.logger.record(f'gate/{name}/b_norm', b)
            self.logger.record(f'gate/{name}/w_rel', rel)
        return True