# src/hitting_env_v3.py
"""历史模块路径垫片(REFACTOR_PLAN §3.4 血缘硬约束)。

保证历史 pickle/脚本引用的 `src.hitting_env_v3.HittingEnvV3` 路径可解析;
真实实现已迁移至 `src/envs/single_arm_hitting_env.py`。
"""
from src.envs.single_arm_hitting_env import SingleArmHittingEnv as HittingEnvV3  # noqa: F401