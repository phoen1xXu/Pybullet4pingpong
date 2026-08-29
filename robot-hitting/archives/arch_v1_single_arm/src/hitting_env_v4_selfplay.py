# src/hitting_env_v4_selfplay.py
"""历史模块路径垫片(REFACTOR_PLAN §3.4 血缘硬约束)。

保证历史 pickle/脚本引用的 `src.hitting_env_v4_selfplay.HittingEnvV4SelfPlay`
路径可解析; 真实实现已迁移至 `src/envs/dual_arm_rally_env.py`。
"""
from src.envs.dual_arm_rally_env import DualArmRallyEnv as HittingEnvV4SelfPlay  # noqa: F401