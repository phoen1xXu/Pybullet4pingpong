#src/physics_profiles.py
"""关节驱动 profile 体系: legacy(现行行为) / abb_fidelity_v1(ABB 规格钳制)。

背景: 主线已有训练权重, 驱动参数不可变动; 保真度改进走独立 profile,
默认 legacy 与改造前逐比特一致。清单见 docs/abb_controller_fidelity.md。
"""
from dataclasses import dataclass
from typing import Optional, Tuple, Union

# ABB IRB 1100-4/0.475 最大轴速(产品规格 3HAC064993 §1.8.4, 对应 URDF joint2..joint7)
ABB_AXIS_MAX_VEL_DEG_PER_S = (460.0, 380.0, 280.0, 560.0, 420.0, 750.0)
# 滑轨为自研部件(非 ABB), 钳速值取 URDF <limit velocity> 字段
RAIL_MAX_VEL = (2.0, 4.0)  # y_slide 2 m/s, x_slide 4 m/s
# 滑轨力上限: 无 ABB 参照, 保持 legacy 名义值
RAIL_MAX_FORCE = (5000.0, 5000.0)

# ABB 腕部最大允许扭矩(§1.5.4, 载荷所致): 轴4/5 = 5.0 N·m, 轴6 = 2.9 N·m。
# URDF 映射: joint5/joint6 ↔ ABB 轴4/5(5.0), joint7 ↔ 轴6(2.9)。
# ⚠ 落地形态 = P3-1 规划层加速度限制(电机饱和在 pybullet 位置/速度环下均不可
# 行, 见 docs/abb_controller_fidelity.md §3); 该常量是数据留档。
ABB_AXIS_MAX_FORCE_NM = (5000.0, 5000.0, 5000.0, 5.0, 5.0, 2.9)  # URDF joint2..joint7

# 规划层加速度上限: 由手册 TCP 最大加速度(§1.5.5: 受控运动 144 m/s², 0.475 型号)
# 经杠杆派生并取保守系数 2 —— α_j = 144/(2·r_j), r_j = q=0 姿态下关节 j 到拍心
# (joint2 0.644 / joint3 0.560 / joint4 0.531 / joint5 0.346 / joint6 0.213 /
#  joint7 0.166 m)。 系数 2 覆盖多轴同挥时 TCP 切向分量叠加(单轴映射在双轴
# 同挥实测超限 188 m/s², 见 docs/abb_controller_fidelity.md §P3-1); 滑轨为
# 直线运动, 与臂组合同样取保守值 72 m/s²。
ABB_AXIS_MAX_ACCEL_RAD_S2 = (111.5, 128.5, 135.5, 208.0, 337.5, 433.0)  # joint2..joint7
RAIL_MAX_ACCEL = (72.0, 72.0)  # y_slide / x_slide


def _deg_s_to_rad_s(deg):
    from math import pi
    return deg * pi / 180.0


@dataclass(frozen=True)
class JointDriveProfile:
    """8 关节(2 滑轨 + 6 臂)驱动参数, 顺序 = [y_slide, x_slide, arm1..arm6]。

    max_velocity=None 表示不传速度钳制(保持 pybullet 内建 100 rad/s 兜底的现行为)。
    max_accel=None 表示插值不加加速度限制(保留现线性插值语义)。
    joint_damping/joint_friction: 驱动侧注入的粘滞阻尼与库仑摩擦(URDF <dynamics>
    在 pybullet 3.2.7 不生效, 见 docs/abb_controller_fidelity.md §3.3); None=不注入。
    repeat_accuracy_tcp_m: 末端重复定位精度(手册 0.01 mm = 1e-5 m), 按 TCP 杠杆
    换算各轴目标噪声; None=不加噪声。
    corner_smooth_s: 路径平滑(加速度斜坡化)的换挡过渡时长, 秒。ABB 未公开 jerk
    参数, 取工程值; None=不平滑(原生梯形折角)。
    path_accuracy_tcp_m: 路径精度(ISO 9283 类, 手册 1.03 mm = 1.03e-3 m), 以
    一阶跟踪滞后模型注入: 目标沿运动反方向偏移 ±指令速度·τ, τ = 精度/(轴速×
    杠杆) 使全速下 TCP 偏差峰值为该值; None=不加滞后。
    """
    name: str
    kp: Tuple[float, ...]
    kd: Tuple[float, ...]
    max_force: Tuple[float, ...]
    max_velocity: Optional[Tuple[float, ...]] = None
    max_accel: Optional[Tuple[float, ...]] = None
    joint_damping: Optional[Tuple[float, ...]] = None
    joint_friction: Optional[Tuple[float, ...]] = None
    repeat_accuracy_tcp_m: Optional[float] = None
    corner_smooth_s: Optional[float] = None
    path_accuracy_tcp_m: Optional[float] = None


# 现行硬编码值(robot_controller.py set_joint_positions), 改造后仍原样生效
LEGACY_PROFILE = JointDriveProfile(
    name="legacy",
    kp=(0.05, 0.06) + (0.15,) * 6,
    kd=(1.20, 1.15) + (1.00,) * 6,
    max_force=(5000.0,) * 8,
    max_velocity=None,
)

# ABB 规格钳制轨: 逐轴最大速度 + 规划层加速度上限(由 TCP 144 m/s² 派生);
# 力矩钳制当前仅主轴名义值 —— 腕部 5/2.9 走 P3-1 规划层(P2-2 惯量标定后动力学
# 已物理化)。kp/kd 暂与 legacy 相同(后续标定可独立调)
ABB_FIDELITY_V1 = JointDriveProfile(
    name="abb_fidelity_v1",
    kp=LEGACY_PROFILE.kp,
    kd=LEGACY_PROFILE.kd,
    max_force=RAIL_MAX_FORCE
    + (5000.0, 5000.0, 5000.0, 5000.0, 5000.0, 5000.0),
    max_velocity=RAIL_MAX_VEL
    + tuple(_deg_s_to_rad_s(d) for d in ABB_AXIS_MAX_VEL_DEG_PER_S),
    max_accel=RAIL_MAX_ACCEL + ABB_AXIS_MAX_ACCEL_RAD_S2,
    joint_damping=(28.0, 12.0) + (5.0,) * 6,   # URDF <dynamics> 声明值(P1-3 注入)
    joint_friction=(18.0, 5.0) + (5.0,) * 6,   # 同上; 腕部轻惯量下过强风险见实验记录
    # 重复定位精度 0.01 mm(§1.8.4 前精度表); 拐角平滑时长取工程值 20 ms
    # (ABB 未公开 jerk 参数, 见 docs/abb_controller_fidelity.md §新增);
    # 路径精度 1.03 mm(ISO 9283 类)以跟踪滞后模型落地
    repeat_accuracy_tcp_m=1e-5,
    corner_smooth_s=0.02,
    path_accuracy_tcp_m=1.03e-3,
)

_PROFILES = {p.name: p for p in (LEGACY_PROFILE, ABB_FIDELITY_V1)}


def resolve_profile(profile: Union[str, JointDriveProfile]) -> JointDriveProfile:
    if isinstance(profile, JointDriveProfile):
        return profile
    try:
        return _PROFILES[profile]
    except KeyError:
        raise ValueError(
            f"未知驱动 profile: {profile!r}, 可用: {sorted(_PROFILES)}"
        ) from None