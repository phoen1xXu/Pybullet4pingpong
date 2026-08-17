# src/diffusion/env_wrapper.py
"""Goal-conditioned wrapper for HittingEnvV3.

HittingEnvV3 本身已经把 target 塞进 obs 最后 3 维，reward 里也已使用
OPPONENT_TARGET_2D。本 wrapper 只做两件事:

1. 允许通过 reset(options={'target_2d': [x, y]}) 覆盖默认落点目标。
   实现方式: 在 base env 上设置同名 instance 属性，直接遮蔽类属性
   OPPONENT_TARGET_2D，这样 _generate_observation 和 _calculate_reward
   都会自动使用新目标，无需改动 base env。

2. 在 reset/step 返回的 info 里补上 desired_goal_2d / achieved_goal_2d,
   便于 HER / diffusion goal relabel 等下游使用。
"""
from __future__ import annotations

import numpy as np
import gymnasium as gym


class GoalHittingEnv(gym.Wrapper):
    """Thin goal-conditioned wrapper over HittingEnvV3."""

    def __init__(self, env, default_target_2d=None):
        super().__init__(env)

        base = env.unwrapped
        # 默认目标：优先使用调用者传入，其次沿用 base env 类里的 OPPONENT_TARGET_2D
        if default_target_2d is None:
            default_target_2d = np.asarray(base.OPPONENT_TARGET_2D, dtype=np.float32)
        self.default_target_2d = np.asarray(default_target_2d, dtype=np.float32).reshape(2)

        # base env 的 obs/action space 直接沿用（obs 已经含 target 在最后 3 维）
        self.observation_space = env.observation_space
        self.action_space = env.action_space

        self._current_target_2d = self.default_target_2d.copy()

    # ------------------------------------------------------------------ reset
    def reset(self, *, seed=None, options=None):
        options = dict(options) if options else {}
        target = options.pop('target_2d', None)

        if target is None:
            self._current_target_2d = self.default_target_2d.copy()
        else:
            self._current_target_2d = np.asarray(target, dtype=np.float32).reshape(2)

        # 关键: 用 instance 属性遮蔽类属性 OPPONENT_TARGET_2D
        # base env 内部所有 self.OPPONENT_TARGET_2D 的引用都会命中新值
        base = self.env.unwrapped
        base.OPPONENT_TARGET_2D = self._current_target_2d.astype(np.float32)

        # 把剩余 options 透传（如果 base env 不接受 options，就传 None）
        obs, info = self.env.reset(seed=seed, options=options or None)

        info = dict(info)
        info['desired_goal_2d'] = self._current_target_2d.copy()
        info['achieved_goal_2d'] = np.array([np.nan, np.nan], dtype=np.float32)
        return obs, info

    # ------------------------------------------------------------------- step
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        info = dict(info)
        info['desired_goal_2d'] = self._current_target_2d.copy()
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
    def current_target_2d(self) -> np.ndarray:
        """当前 episode 的 target（只读拷贝）。"""
        return self._current_target_2d.copy()

    @property
    def table_height(self) -> float:
        return float(self.env.unwrapped.TABLE_HEIGHT)
