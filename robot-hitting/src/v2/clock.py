# src/v2/clock.py — 仿真/决策时钟单一真相源(env/rewards/gym_env/replay 共用)
"""策略 tick 频率(决策节拍)与物理子步, 一处定义处处生效。

2026-08-20 决议: ENV_HZ 20 → 40(提升控制频率, 贴近论文 20-100Hz 探索区间的
中高位; 超时语义 2.0s 不变 → MAX_EPISODE_STEPS 由 40 同步为 80)。
观测 8 帧历史窗口随之从 400ms 缩为 200ms(200ms 内球飞行 ~1.4m, 因果 CNN
速度外推仍充分; 若后续不够再考虑加倍 N_HISTORY)。
"""
ENV_HZ = 40                                   # 策略决策频率
PHYSICS_DT = 1.0 / 1000.0                     # 物理子步
SUBSTEPS = int(1.0 / ENV_HZ / PHYSICS_DT)     # 25
MAX_EPISODE_STEPS = int(2.0 * ENV_HZ)         # 80 = 2.0s(REF §3.1 超时语义)
DT_STEP = 1.0 / ENV_HZ                        # env.step 间 25ms