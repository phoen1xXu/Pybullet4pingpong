# src/v2/ball.py
"""球模型与发球分布(论文 Table VII/VIII 数值, 见 docs/reference_deepmind_pingpong_rss2023.md §16)。

数值与 tools/ 下的校准脚本一致; P1 落地时统一迁移为 src/v2/configs/ball_baseline.yaml(单一真相源)。
坐标系: z 相对台面上表面; 台面高 0.76m 见 src/v2/env.py。
"""
import numpy as np

# --- 球物理常量(Table VIII Tuned 列 + REF §3.5)---
# ⚠ restitution 1.0 为 pybullet 组合补偿值(2026-08-18 实测: 接触 e=组合, 0.9 台→有效 0.59,
#   0.55 以下消零; 1.0×1.0→0.842 ≈ 论文 0.9 语义), 见 configs/physics_default.yaml 注。
G = 9.81
RHO, CD, RADIUS, MASS = 1.225, 0.47, 0.020, 0.0027
A_CROSS = np.pi * RADIUS ** 2
BALL_DYNAMICS = dict(         # Table VIII Tuned: changeDynamics 参数
    restitution=1.0, lateralFriction=0.1, rollingFriction=0.1,
    spinningFriction=0.1, linearDamping=0.0, angularDamping=0.0,
    mass=MASS)                # 运行时覆盖: 归档 URDF 球质量 3.31g 与论文 2.7g 不符
                              # (V1 遗留), 物理对标测试锁死此覆盖(test_physics_parity)

# --- 表高 ---
TABLE_TOP_Z = 0.76

# --- 采样形状 ---
# gauss: 截断高斯 σ=区间宽/GAUSS_SIGMA_DIV。2026-08-18 两次校准(基础档):
# 3.31g(URDF 遗留质量): div=7 → 0.50%; 2.7g 质量修正后重测: div=8 → 1.00%、
# div=10 → 0.00%(n=300) ≤1% 校准目标(SPEC §7 准则 2), 取 10 留统计裕度。
GAUSS_SIGMA_DIV = 10.0

# --- Table VII 球分布(六档全文)---
# 每档: 初速 xyz / 起点 xyz 的 [min, max]; 落点包络 xy 为校验/可视化用
# velocity_offset: 论文正文定义(§16.1/Fig.15)"仅把 y 速度整体平移、y 速度直方图与基线
# 脱节(disjoint)", 无表列数值 → 工程决议(2026-08-18): vy 平移 +0.8 m/s (变慢);
# 起点 z 同步抬升 0.05m —— 等效"抛球机改轮速时同机构调出射角"(vy 变慢 → 过网飞行
# 时间拉长 → z 下降更多, 不抬 z 则过网失败率 ~2.5% 且拒采按 vel_y 硬截断分布形态)。
# 实测(40 seed × n=40, test_velocity_offset.py): 首样本即过网、0 重采。
VELOCITY_OFFSET = 0.8
VELOCITY_OFFSET_Z_RAISE = 0.05
DISTRIBUTIONS = {
    'baseline': dict(
        vel_x=(-0.44, 0.44), vel_y=(-7.25, -6.47), vel_z=(-0.24, 0.46),
        start_x=(0.30, 0.41), start_y=(1.47, 1.94), start_z=(0.55, 0.61),
        land_x=(0.18, 0.42), land_y=(-0.73, -0.37)),
    'medium': dict(
        vel_x=(-0.55, 0.55), vel_y=(-7.45, -6.27), vel_z=(-0.42, 0.63),
        start_x=(0.28, 0.43), start_y=(1.35, 2.05), start_z=(0.54, 0.63),
        land_x=(0.12, 0.48), land_y=(-0.82, -0.28)),
    'wide': dict(
        vel_x=(-0.87, 0.87), vel_y=(-8.04, -5.68), vel_z=(-0.95, 1.16),
        start_x=(0.20, 0.51), start_y=(1.00, 2.40), start_z=(0.50, 0.67),
        land_x=(-0.26, 0.66), land_y=(-1.09, 0.0)),
    'tiny': dict(
        vel_x=(-0.05, 0.05), vel_y=(-6.90, -6.80), vel_z=(0.41, 0.42),
        start_x=(0.30, 0.31), start_y=(1.78, 1.79), start_z=(0.57, 0.58),
        land_x=(0.18, 0.42), land_y=(-0.73, -0.37)),
    'thrower2': dict(
        vel_x=(-0.90, 0.90), vel_y=(-9.40, -5.00), vel_z=(-1.20, 1.50),
        start_x=(0.15, 0.55), start_y=(1.01, 1.57), start_z=(0.25, 0.64),
        land_x=(0.18, 0.62), land_y=(-1.26, -0.33)),
}

# velocity_offset = baseline 派生: vy 平移 + 起点 z 抬升(其余四维原样)
_vo = dict(DISTRIBUTIONS['baseline'])
_lo, _hi = _vo['vel_y']
_vo['vel_y'] = (_lo + VELOCITY_OFFSET, _hi + VELOCITY_OFFSET)
_lo, _hi = _vo['start_z']
_vo['start_z'] = (_lo + VELOCITY_OFFSET_Z_RAISE, _hi + VELOCITY_OFFSET_Z_RAISE)
DISTRIBUTIONS['velocity_offset'] = _vo

# fixed_reachable: 极窄单点档(seed=40 可达单发球邻域; 初始位姿被动可触 ~25/60 seed),
# 供"固定单发球训练/课程第一步/失败模式可视化"用作几乎固定的来球(测试/工具用)。
DISTRIBUTIONS['fixed_reachable'] = dict(
    vel_x=(-0.02, 0.02), vel_y=(-7.02, -6.98), vel_z=(0.07, 0.09),
    start_x=(0.35, 0.36), start_y=(1.69, 1.71), start_z=(0.58, 0.59),
    land_x=(0.18, 0.42), land_y=(-0.73, -0.37))


def _sample(lo, hi, shape):
    """shape='uniform': 区间内均匀; 'gauss': 截断高斯(σ=区间宽/GAUSS_SIGMA_DIV)。"""
    if shape == 'uniform':
        return np.random.uniform(lo, hi)
    sigma = (hi - lo) / GAUSS_SIGMA_DIV
    while True:
        v = np.random.normal((lo + hi) / 2.0, sigma)
        if lo <= v <= hi:
            return v


def sample_serve(d, shape='gauss'):
    """返回 (起点3, 初速3); z 为相对台面高度。"""
    start = np.array([_sample(*d[f'start_{c}'], shape) for c in 'xyz'])
    vel = np.array([_sample(*d[f'vel_{c}'], shape) for c in 'xyz'])
    return start, vel


def step_aero(pb, ball_ids, cid=None):
    """每物理子步施加风阻 F = 0.5·ρ·Cd·A·|v|·v(REF §3.5, 默认无 Magnus)。"""
    kw = {'physicsClientId': cid} if cid is not None else {}
    for bid in ball_ids:
        pos, _ = pb.getBasePositionAndOrientation(bid, **kw)
        vel, _ = pb.getBaseVelocity(bid, **kw)
        speed = float(np.linalg.norm(vel))
        if speed > 1e-6:
            f = -(0.5 * RHO * CD * A_CROSS) * speed * np.array(vel)
            pb.applyExternalForce(bid, -1, f, pos, pb.WORLD_FRAME, **kw)