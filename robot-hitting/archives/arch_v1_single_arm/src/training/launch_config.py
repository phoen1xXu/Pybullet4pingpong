"""训练/评估配置注入(替代 9 处对 BallisticBallLauncher/HittingEnvV4 类属性的 monkey-patch)。

设计要点(REFACTOR_PLAN §3.5):
- 各字段为 None 时使用 env/launcher 的类属性默认值(单一真相源仍是类默认)。
- 构造器把非 None 字段降级为实例属性/构造参数,不在类上产生全局副作用,
  同一进程可容下多套分布。
- 动态逐 tier 切换发球区间(如 eval_generalization)用 `env.launcher.serve_x_range = ...`
  实例赋值,不做类属性 patch。
"""
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class LaunchConfig:
    """一场运行所需的发球/回球目标/奖励常数。None = 用默认值。"""

    # 发球落点采样区间(注入 BallisticBallLauncher 实例)
    serve_x_range: Optional[Tuple[float, float]] = None
    serve_y_range: Optional[Tuple[float, float]] = None
    sampling_mode: Optional[str] = None          # 'continuous' | 'discrete'

    # 回球目标采样区间(仅 HittingEnvV4SelfPlay 使用)
    return_target_x_range: Optional[Tuple[float, float]] = None
    return_target_y_range: Optional[Tuple[float, float]] = None

    # 落点精度整形常数(仅 HittingEnvV4SelfPlay 使用)
    r_landing_precision_decay: Optional[float] = None
    r_landing_precision_scale: Optional[float] = None