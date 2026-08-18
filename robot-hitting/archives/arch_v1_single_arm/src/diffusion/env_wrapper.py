# src/diffusion/env_wrapper.py
"""Goal-conditioned wrapper for HittingEnvV3.

HittingEnvV3 通过 reset(options={'return_target_2d': [x, y]}) 指定本回合的
回球目标,并把 target 注入 obs 末 3 维。本 wrapper 只做两件事:

1. 把 options 里的 `return_target_2d` 透传给 base env(未提供时用默认目标)。
   回球目标统一语义见 REFACTOR_PLAN §3.2 命名契约。

2. 在 reset/step 返回的 info 里补上 desired_goal_2d / achieved_goal_2d,
   便于 HER / diffusion goal relabel 等下游使用。

注意: 历史版本通过遮蔽不存在的类属性 OPPONENT_TARGET_2D 注入目标,
该属性在 HittingEnvV3 中从不存在(裸构造即 AttributeError),
已废止并改为走 reset options 通道。
"""
from __future__ import annotations

import numpy as np
import gymnasium as gym


class GoalHittingEnv(gym.Wrapper):
    """Thin goal-conditioned wrapper over HittingEnvV3."""

    DEFAULT_OPTIONS_KEY = 'return_target_2d'

    def __init__(self, env, default_return_target_2d=None):
        super().__init__(env)

        base = env.unwrapped
        # 默认目标：优先使用调用者传入，其次读 base env 当前回球目标
        if default_return_target_2d is None:
            default_return_target_2d = base.return_target_2d
        self.default_return_target_2d = np.asarray(
            default_return_target_2d, dtype=np.float32).reshape(2)

        # base env 的 obs/action space 直接沿用（obs 已经含 target 在最后 3 维）
        self.observation_space = env.observation_space
        self.action_space = env.action_space

        self._current_return_target_2d = self.default_return_target_2d.copy()

    # ------------------------------------------------------------------ reset
    def reset(self, *, seed=None, options=None):
        options = dict(options) if options else {}
        target = options.pop(self.DEFAULT_OPTIONS_KEY, None)

        if target is None:
            self._current_return_target_2d = self.default_return_target_2d.copy()
        else:
            self._current_return_target_2d = np.asarray(
                target, dtype=np.float32).reshape(2)

        # 把回球目标 + 剩余 options 透传给 base env(v3 原生支持该 options 键)
        options[self.DEFAULT_OPTIONS_KEY] = self._current_return_target_2d
        obs, info = self.env.reset(seed=seed, options=options)

        info = dict(info)
        info['desired_goal_2d'] = self._current_return_target_2d.copy()
        info['achieved_goal_2d'] = np.array([np.nan, np.nan], dtype=np.float32)
        return obs, info

    # ------------------------------------------------------------------- step
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        info = dict(info)
        info['desired_goal_2d'] = self._current_return_target_2d.copy()
        info['achieved_goal_2d'] = self._extract_achieved_goal(info)
        return obs, reward, terminated, truncated, info

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _extract_achieved_goal(info):
        """从 base env 返回的 info 里提取球的落点 xy。

        HittingEnvV3._calculate_reward 只在 outcome == 'hit_and_land_opponent'
        时写入 landing_pos。其他 outcome (miss / net / out / land_self) 都拿不到
        真实落点，这里返回 NaN 让下游自行处理。
        """
        landing = info.get('landing_pos')
        if landing is None:
            return np.array([np.nan, np.nan], dtype=np.float32)
        arr = np.asarray(landing, dtype=np.float32).ravel()
        if arr.size < 2:
            return np.array([np.nan, np.nan], dtype=np.float32)
        return arr[:2].copy()

    # ---------------------------------------------------------- introspection
    @property
    def return_target_2d(self) -> np.ndarray:
        """当前 episode 的回球目标(只读拷贝)。"""
        return self._current_return_target_2d.copy()

    @property
    def table_height(self) -> float:
        return float(self.env.unwrapped.TABLE_HEIGHT)