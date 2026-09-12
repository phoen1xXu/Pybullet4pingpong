# src/obs_layout.py
"""V5 观测布局的单一真相源(无 pybullet 依赖, 供 env / 策略 / 工具共用)。

分块顺序 —— **追加式**: 新增块一律排在尾部, 前缀逐位不变。这样旧维度的
权重(4B = 前 10 维来球块)与旧快照(前 33 维)都能继续靠前缀切片当对手使用。

    [0:10]   来球 10D          语义与 4B 完全一致
    [10:30]  历史 20D          4 拍 × [击球方标记, 击球点 xy, 落点 xy]
    [30:33]  对手 3D           [上拍起手残差, 回合长度归一, 是否本方发球]
    [33:51]  预测轨迹采样 18D  6 时刻 × 局部坐标 xyz
    [51]     预测有效期 1D     轨迹覆盖时长(截到 HORIZON_MAX)
    [52:54]  偏离残差 2D       [上次挥拍 d_min / 容差, 是否被判 far]

轨迹采样点用局部坐标(与动作 action[0:3] 的击球点同系), 策略可直接把样本
抄进动作。采样间隔 0.1s 的依据: 弦-弧偏差 ≈ g·Δt²/8 ≈ 1.2cm, 远小于容差;
且最早可执行接触时刻是 (SWING_DURATION/2 + APPROACH_MIN_TIME)/dt = 65 步
= 0.271s, 故前两个采样点只提供来向与形状信息。
"""
import numpy as np

# 与 HittingEnvBase.SIM_TIME_STEP 一致(test_obs_layout 断言两者相等)
SIM_TIME_STEP = 1.0 / 240.0

# --- 既有块: 前 33 维, 追加式布局下必须逐位保持 ---
BALL_DIM = 10
HISTORY_WINDOW = 4
HIST_PER = 5
HISTORY_DIM = HISTORY_WINDOW * HIST_PER
OPPONENT_DIM = 3
LEGACY_DIM = BALL_DIM + HISTORY_DIM + OPPONENT_DIM

# --- 新增块 ---
TRAJ_SAMPLE_TIMES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
TRAJ_SAMPLES = len(TRAJ_SAMPLE_TIMES)
TRAJ_DIM = TRAJ_SAMPLES * 3
HORIZON_DIM = 1
RESIDUAL_DIM = 2

OBS_DIM = LEGACY_DIM + TRAJ_DIM + HORIZON_DIM + RESIDUAL_DIM
GAP_DIM = OBS_DIM - BALL_DIM

# --- 新块的界(局部坐标) ---
# x 取 ±5.0: 实测侧向出界球能扫到 4.14, 更深会把这部分信息 clip 掉;
# y 实测 [-2.40, 0.89]; z 下界取 -1.2 对齐轨迹终止条件(z < -1.0 停止外推),
# 上界 2.5 对实测 1.65 留足余量。
TRAJ_LO = (-5.0, -3.0, -1.2)
TRAJ_HI = (5.0, 3.0, 2.5)
HORIZON_MAX = 0.6
RESIDUAL_RATIO_CLIP = 2.0


def traj_indices(dt=SIM_TIME_STEP):
    """采样时刻 → 预测轨迹索引(= 距观测时刻的物理步数)。"""
    return tuple(int(round(t / dt)) for t in TRAJ_SAMPLE_TIMES)


def traj_block_bounds():
    """轨迹采样块的展平界 (low, high), 各 TRAJ_DIM 维。"""
    lo = np.tile(np.array(TRAJ_LO, dtype=np.float32), TRAJ_SAMPLES)
    hi = np.tile(np.array(TRAJ_HI, dtype=np.float32), TRAJ_SAMPLES)
    return lo, hi
