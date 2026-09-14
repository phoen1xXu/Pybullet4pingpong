"""发球求解器 —— 新基模环境的发球层(实施顺序 N2 的解算部分, SPEC_new_env.md §5)。

口径(阶段一, 2026-09-13 拍板): 训练环境不施加空气阻力与 Magnus 力, 球只受重力。
因此**闭式抛体解就是物理本身的精确描述** —— 本模块的解算误差只剩两个已知的
离散源: 240 Hz 接触检测晚一个物理步(4 m/s 时约 1.7 cm), 以及 PyBullet 接触模型
与"球心降到触台高度"理想判据之差(由 tools/probe_drop_bounce.py 实测标定)。
"声称与兑现脱钩"这类旧病在这里从机制上不存在: solve 的往返在浮点意义上精确
(测试 test_time_mode_roundtrip_exact 要求 atol=1e-12)。

分层契约(SPEC §5.6): 本模块只做**解算**。随机性全在采样器(ServeRanges),
施加(把 v0 与 spin 写进球状态)归环境, 裁决归物理事件 —— 预测器只进观测不进
裁判(SPEC §4.2)。

常数注入(设计红线): 物理与几何常数**全部**由构造参数注入, 不 import 任何旧
模块字面量。动机是实测过的漂移病灶: 旧基类环境重力 -9.81 与 -9.8 各有出处
(hitting_env_base.py:104 用 -9.8; scene_setup.py:436 / trajectory_calculator.py:31
/ hit_kinematics.py:74 用 9.81), 而 P1.5b 修的正是"仿真与预测器常数不一致"那类
洞。环境必须传自己实际 setGravity 的值, 两侧一致由测试管住。

冗余条件 = 第三坐标轴(SPEC §5.4/§5.8 的改名): 给定 (起点 3 + 落点 2) 后初速
欠定, 第 6 个旋钮是 extra 轴。阶段一三种取值全有闭式解且**唯一**(无分支歧义):

  extra           extra_value   解法
  --------------  ------------  ------------------------------------------------
  'time'          T (s)         v0 = (Δ + ½gT²ẑ)/T, Δ = 落点 − 起点(落点 z 固定
                                为触台高度 0.78 = 台面 + 球半径, SPEC §5.2)
  'net_clearance' m (m)         球心过网高度超出网顶的余量取 m。vy 无气动下恒定,
                                过网时刻占比 φ = y0/(y0−y_t) 与 T 无关 ⟹
                                z_net(T) = 弦高 + ½gT²φ(1−φ) 对 T 单调, 唯一反解
  'min_speed'     (未用)        最省力弹道: D=|Δ| 时 T*=√(2D/g),
                                |v0|=√(g(D+Δz)); 性质: 出手速度⊥落点速度
  'launch_angle'  —             留名未实现(课程价值"中", SPEC §5.4)

诚实契约: 物理上取不到就返回 feasible=False + reason(枚举见 REASON_*), 不静默
近似、不自动改 extra 轴的取值 —— (起点, 落点, extra) 的组合可能本就不合法
(SPEC §5.4 "不可达组合如实报告")。

弹跳模型(SPEC §5.5 的 S3 派生查询用): 首次触台后的速度按理想模型
  v⁺ = (μ·vx, μ·vy, −e·vz⁻)
传播。e/μ 默认取落球探针 2026-09-14 的实测中位数(0.907 / 0.734,
tools/probe_drop_bounce.py, 复刻 V1 动力学: 球 0.93/0.35/0.035 + 台 0.90/0.35/
0.035 + 阻尼全零) —— 与 config 字面量(0.90/0.76)有可测差异, 以实测为准。探针
另量得: vh≥2 时 μ 读数稳定在 5/7(球在接触内被摩擦带成纯滚动的理论保留比);
接触注册高度 0.782–0.786(比理想判据 0.78 高 2–6 mm, 接触 slop 所致, 落点请求
与兑现之差如实标注不折叠)。两条已知偏差要在使用处记着: ① spin≠0 时摩擦
耦合未建模(弹起 |ω| 实测可达 100 rad/s, 阶段一建议课程 spin 恒零);
② 高速档(h=1.0/vh=4)μ 可读到 0.90, 理想模型在那个角上开始失真。

阶段二兼容: 开气动后同一 API 内部换芯为 RK4 前向积分 + Newton 打靶
(v0 三维 + T 一维, 恰好四方程四未知数), ServeSpec 语义不动; spin 届时进入解算。
积分核复用 trajectory_calculator.calculate_trajectory_with_analysis_rk4, 发球与
预测同源不漂移(SPEC §5.3)。

落位: 本模块零环境依赖、常数全注入, N0 拍板代码落点(SPEC §6)后可整体搬走。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    'SUPPORTED_EXTRAS',
    'REASON_NET_BELOW_CHORD', 'REASON_NET_HIT',
    'REASON_TIME_BOUND', 'REASON_SPEED_BOUND',
    'ServeSpec', 'ServeSolution', 'PlaneCrossing',
    'ServeSolver', 'ServeRanges', 'sample_feasible',
]

SUPPORTED_EXTRAS = ('time', 'net_clearance', 'min_speed')

# 不可行 reason 枚举(风格对齐 IK 层 hit_kinematics 的 feasible=False + reason)
REASON_NET_BELOW_CHORD = 'net_below_chord'  # net_clearance: 请求的过网高度低于弦高
REASON_NET_HIT = 'net_hit'                  # 轨迹擦/撞网(余量 < 球半径)
REASON_TIME_BOUND = 'time_bound'            # T 越界(请求的或解出的)
REASON_SPEED_BOUND = 'speed_bound'          # |v0| 超上限


@dataclass(frozen=True)
class ServeSpec:
    """一次发球的完整指定(SPEC §5.6 的形状, 未改一字段)。"""

    start: np.ndarray                       # (3,) 出手点(世界系, +y 侧)
    landing: np.ndarray                     # (2,) 目标首落点 xy(−y 半台)
    spin: np.ndarray = field(default_factory=lambda: np.zeros(3))
    extra: str = 'time'                     # 'time' | 'net_clearance' | 'min_speed'
    extra_value: float = 0.55

    def __post_init__(self):
        for name, arr, shape in (('start', self.start, (3,)),
                                 ('landing', self.landing, (2,)),
                                 ('spin', self.spin, (3,))):
            a = np.asarray(arr, dtype=float)
            if a.shape != shape:
                raise ValueError(f'ServeSpec.{name} 形状应为 {shape}, 实为 {a.shape}')
            if not np.all(np.isfinite(a)):
                raise ValueError(f'ServeSpec.{name} 含非有限值')
            object.__setattr__(self, name, a)
        if self.extra not in SUPPORTED_EXTRAS:
            raise ValueError(
                f"extra={self.extra!r} 不在支持列表 {SUPPORTED_EXTRAS}"
                "('launch_angle' 留名未实现, 见模块 docstring)")
        if not math.isfinite(self.extra_value):
            raise ValueError('extra_value 非有限值')


@dataclass(frozen=True)
class PlaneCrossing:
    """球(弹跳后)穿过某个水平面的一个事件。"""

    t: float            # 出手起算的总时刻
    position: np.ndarray  # (3,)
    velocity: np.ndarray  # (3,) 穿越瞬时速度
    ascending: bool     # True = 上升沿穿过(弹起后上穿), False = 下降沿


@dataclass(frozen=True)
class ServeSolution:
    """solve 的产物: 可行时全字段有效; 不可行时 v0/T 为 nan, reason 给枚举。"""

    spec: ServeSpec
    v0: np.ndarray               # (3,) 出手速度
    T: float                     # 出手到触台的飞行时间
    t_net: float                 # 过 y=0 平面的时刻
    net_pos: np.ndarray          # (3,) 过网瞬心的位置
    net_clearance: float         # 球心过网高度 − 网顶(≥ 球半径才合法)
    apex_height: float           # 飞行段最高点
    landing_vel: np.ndarray      # (3,) 触台瞬时速度(弹跳前, 恒下降)
    bounce_vel: np.ndarray       # (3,) 理想弹跳模型给出的弹起速度(spin 未建模)
    feasible: bool
    reason: str | None           # None = 可行; 否则 REASON_* 之一


class ServeSolver:
    """闭式抛体求解器 + 弹跳传播查询。纯数学, 零随机零 IO。"""

    def __init__(self, *, gravity: float = 9.81,
                 table_length: float = 2.74, table_width: float = 1.525,
                 table_height: float = 0.76, net_height: float = 0.1525,
                 ball_radius: float = 0.020,
                 bounce_restitution: float = 0.907,
                 tangential_retention: float = 0.734,
                 t_bounds: tuple = (0.10, 2.00),
                 v_max: float = 15.0):
        # 数值默认: 几何/球取 src/config.py 的口径(注入式, 不 import);
        # bounce 两常数取 probe_drop_bounce.py 2026-09-14 实测中位数
        # (9.8 与 9.81 重力下读数几乎不变, 见 SPEC §5.2 的表)。
        self.gravity = float(gravity)
        self.table_length = float(table_length)
        self.table_width = float(table_width)
        self.table_height = float(table_height)
        self.ball_radius = float(ball_radius)
        self.bounce_restitution = float(bounce_restitution)
        self.tangential_retention = float(tangential_retention)
        self.t_bounds = (float(t_bounds[0]), float(t_bounds[1]))
        self.v_max = float(v_max)

        self.contact_z = table_height + ball_radius     # 触台球心高度(SPEC §5.2)
        self.net_top = table_height + net_height        # 网顶(球心系合法线 = +球半径)

    # ------------------------------------------------------------------ solve

    def solve(self, spec: ServeSpec) -> ServeSolution:
        self._validate(spec)

        p0 = spec.start
        pt = np.array([spec.landing[0], spec.landing[1], self.contact_z])
        dz = pt[2] - p0[2]
        g = self.gravity

        # 过网时刻占 T 之比: vy 无气动下恒定, 与 T 无关(SPEC §5.2 的解析性质)
        phi = p0[1] / (p0[1] - pt[1])
        chord = p0[2] + phi * dz      # 起点→落点直线(弦)在 y=0 处的高度

        # ---- 第三坐标轴定 T ----
        if spec.extra == 'time':
            T = float(spec.extra_value)
            if spec.extra_value <= 0.0:
                raise ValueError("extra='time' 需要 extra_value > 0")
        elif spec.extra == 'net_clearance':
            if spec.extra_value <= 0.0:
                raise ValueError("extra='net_clearance' 需要 extra_value > 0")
            h_star = self.net_top + spec.extra_value
            if h_star < chord:
                return self._infeasible(spec, REASON_NET_BELOW_CHORD,
                                        detail={'chord_z': chord,
                                                'requested_z': h_star})
            T = math.sqrt(2.0 * (h_star - chord) / (g * phi * (1.0 - phi)))
        else:                                    # 'min_speed'
            D = math.sqrt((pt[0] - p0[0]) ** 2 + (pt[1] - p0[1]) ** 2 + dz ** 2)
            T = math.sqrt(2.0 * D / g)

        if not (self.t_bounds[0] <= T <= self.t_bounds[1]):
            return self._infeasible(spec, REASON_TIME_BOUND,
                                    detail={'T': T, 'bounds': self.t_bounds})

        v0 = np.array([
            (pt[0] - p0[0]) / T,
            (pt[1] - p0[1]) / T,
            dz / T + 0.5 * g * T,
        ])
        if np.linalg.norm(v0) > self.v_max:
            return self._infeasible(spec, REASON_SPEED_BOUND,
                                    detail={'speed': float(np.linalg.norm(v0)),
                                            'v_max': self.v_max})

        # ---- 过网校验(单次即完备: vy 恒负 ⟹ y=0 恰穿一次; x 沿弦线性, 两端
        # 都在台宽内时穿越点必在网投影内 —— 穿到网外属"绕网", 物理裁决合法) ----
        t_net = phi * T
        z_net = p0[2] + v0[2] * t_net - 0.5 * g * t_net ** 2
        x_net = p0[0] + v0[0] * t_net
        clearance = z_net - self.net_top
        if abs(x_net) <= self.table_width / 2 + self.ball_radius:
            if clearance < self.ball_radius:
                return self._infeasible(spec, REASON_NET_HIT,
                                        detail={'clearance': clearance,
                                                'required': self.ball_radius})

        # ---- 派生量(observation / 课程 / §5.8 扫描三处共用, 调用方不重推) ----
        landing_vel = np.array([v0[0], v0[1], v0[2] - g * T])
        # 落点低于起点 ⟹ 抛物线在 T 处必然下降(凹函数端点低于起点则末端不升),
        # 故 vz_land < 0 恒成立, 弹起速度的 z 分量为正
        bounce_vel = np.array([
            self.tangential_retention * landing_vel[0],
            self.tangential_retention * landing_vel[1],
            -self.bounce_restitution * landing_vel[2],
        ])
        t_apex = v0[2] / g
        if 0.0 < t_apex < T:
            apex = p0[2] + v0[2] ** 2 / (2.0 * g)
        else:
            apex = max(p0[2], self.contact_z)

        return ServeSolution(
            spec=spec, v0=v0, T=T,
            t_net=t_net,
            net_pos=np.array([x_net, 0.0, z_net]),
            net_clearance=clearance,
            apex_height=apex,
            landing_vel=landing_vel,
            bounce_vel=bounce_vel,
            feasible=True, reason=None,
        )

    # --------------------------------------------------------------- arrival

    def plane_crossings(self, sol: ServeSolution, plane_z: float) -> list:
        """弹跳后球穿过水平面 z=plane_z 的全部事件(按时刻升序, 0/1/2 个)。

        模态 A/模态 A′ 的拍心面是固定水平面, 拦截只能发生在这两次穿越上
        (面之上球够不着、面之下拍不在), SPEC §5.5 的 S3 查询即此。
        plane_z 高于弹跳后顶点时无穿越, 返回空表 —— 是否算"该档不可接"由
        课程层判, 本函数只报事实。
        """
        if not sol.feasible:
            raise ValueError('plane_crossings 只接受可行解')
        g = self.gravity
        vz1 = sol.bounce_vel[2]
        # contact_z + vz1·τ − ½gτ² = plane_z  →  (g/2)τ² − vz1·τ + (plane_z−contact_z) = 0
        disc = vz1 ** 2 - 2.0 * g * (plane_z - self.contact_z)
        if disc < 0.0:
            return []
        sq = math.sqrt(disc)
        roots = sorted(τ for τ in ((vz1 - sq) / g, (vz1 + sq) / g) if τ > 1e-9)

        out = []
        for tau in roots:
            vel = np.array([sol.bounce_vel[0],
                            sol.bounce_vel[1],
                            vz1 - g * tau])
            out.append(PlaneCrossing(
                t=sol.T + tau,
                position=np.array([
                    sol.spec.landing[0] + sol.bounce_vel[0] * tau,
                    sol.spec.landing[1] + sol.bounce_vel[1] * tau,
                    plane_z,
                ]),
                velocity=vel,
                ascending=bool(vel[2] > 0.0),
            ))
        return out

    # ------------------------------------------------------------- internals

    def _validate(self, spec: ServeSpec):
        """调用方 bug(几何/方向非法)直接 ValueError; 物理不可行才走 feasible=False。"""
        if spec.start[1] <= 0.0:
            raise ValueError(f'方向约定: 出手点须在 +y 侧(得到 y={spec.start[1]:.3f})')
        if spec.landing[1] >= 0.0:
            raise ValueError(f'方向约定: 落点须在 −y 半台(得到 y={spec.landing[1]:.3f})')
        half_w, half_l = self.table_width / 2, self.table_length / 2
        if not (-half_w <= spec.landing[0] <= half_w):
            raise ValueError(f'落点 x={spec.landing[0]:.3f} 出台宽 ±{half_w:.4f}')
        if not (-half_l <= spec.landing[1]):
            raise ValueError(f'落点 y={spec.landing[1]:.3f} 出半台长 −{half_l:.2f}')

    @staticmethod
    def _infeasible(spec: ServeSpec, reason: str, detail: dict) -> ServeSolution:
        nan3 = np.full(3, np.nan)
        return ServeSolution(
            spec=spec, v0=nan3, T=float('nan'),
            t_net=float('nan'), net_pos=nan3, net_clearance=float('nan'),
            apex_height=float('nan'), landing_vel=nan3, bounce_vel=nan3,
            feasible=False, reason=reason,
        )
        # detail 不进返回值(ServeSolution 保持字段固定), 需要细节时看 reason
        # 对应的复算式; 每类 reason 的复算式都在上方 solve 里, 一眼可查。


# ------------------------------------------------------------------ 采样器

@dataclass
class ServeRanges:
    """课程区间(SPEC §5.6): 对每个旋钮给区间, 按档调度即改这里的区间。

    默认值 = 旧 BallisticBallLauncher 的分布(SERVING_AREA / TARGET_*_RANGE /
    TIME_OF_FLIGHT=0.55), 语义已换成 S2 首落点 + T=出手到触台, 数字可直接与
    旧线对照。spin 阶段一恒零(弹跳的摩擦耦合未建模, 见模块 docstring)。
    """

    start_x: tuple = (-0.4, 0.4)
    start_y: tuple = (1.0, 1.3)
    start_z: tuple = (0.9, 1.1)
    landing_x: tuple = (-5 / 12 * 1.525, 5 / 12 * 1.525)   # ±5/12 台宽(旧线区间)
    landing_y: tuple = (-1 / 3 * 2.74, -1 / 3 * 2.74)      # 旧线锁死在训练值
    extra: str = 'time'
    extra_value: tuple = (0.55, 0.55)

    def sample(self, rng) -> ServeSpec:
        return ServeSpec(
            start=np.array([rng.uniform(*self.start_x),
                            rng.uniform(*self.start_y),
                            rng.uniform(*self.start_z)]),
            landing=np.array([rng.uniform(*self.landing_x),
                              rng.uniform(*self.landing_y)]),
            spin=np.zeros(3),
            extra=self.extra,
            extra_value=rng.uniform(*self.extra_value),
        )


def sample_feasible(solver: ServeSolver, ranges: ServeRanges, rng,
                    max_tries: int = 200):
    """拒绝采样出一个可行 spec 及其解。

    注意: 拒绝采样改变有效分布(被拒区域的测度被重新摊给其余区域) —— 这正是
    想要的(课程只发合法球), 但换区间后各档的实际密度要重算, 不能拿名义区间
    当密度用(SPEC §5.8 的测度层归这里管)。
    """
    for _ in range(max_tries):
        spec = ranges.sample(rng)
        sol = solver.solve(spec)
        if sol.feasible:
            return spec, sol
    raise RuntimeError(f'{max_tries} 次采样内无可行发球, 检查 ServeRanges 区间')
