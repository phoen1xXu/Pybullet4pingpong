# src/hit_kinematics.py
"""击球运动学层: 把 9D 拍状态意图(击球点 + 拍面法向 + 挥速)忠实转成关节目标序列。

本层是"重建学习环境、重训基模"的第一块, 取代 `hitting_env_base._swing_once` 里
那套"三次独立内置 IK + 关节线性插值"。旧路径的六个缺陷: 无 IK 残差校验、动作盒
有死区、三次 IK 无分支一致性、挥速只是摆端点的参数而非速度、roll 无约束、无关节
速度/加速度限幅。本层按计划逐条收口, 步 1 先落地前三条与第五条的求解部分。

**规划坐标系 = Agent A 侧世界系。** A 侧局部坐标即世界坐标(`MirrorTransform` 对 A
恒等), B 侧是绕 Z 的 180° 旋转 —— 旋转不是反射, 故两侧关节角一一对应。因此本层只
建**一个** A 机位的私有 scratch 客户端, 调用方传 agent 局部系的目标即可, 同一份解
两侧通用, 对称性由构造保证(测试 5 锁)。

**两条已拍板的约定(2026-09-12 用户更正, 勿按老代码改回):**
- **拍面正向 = 黑胶皮朝外**。URDF 实测 `face_to_red_rubber_joint` origin z=+0.004、
  `face_to_black_rubber_joint` z=−0.004 ⇒ 红面是 face 局部 +z、黑面是 −z。本层按
  **局部 −z** 解姿态。注意老路径(`RobotController.calculate_orientation_from_normal`
  映 +z, `solve_ik` 与 `FidelitySwingController.tcp_link_index` 都取 `red_rubber_link`)
  仍是红面口径, 按决议**一行未改** ⇒ 门禁 A 的 271 拍指纹不受影响。
- **腕部奇异轴是 q[6] 不是 q[5]**。实测定死(只扫 joint6 时 6×6 雅可比最小奇异值在 0
  处归零, 只扫 joint5 时全程 0.083–0.114)。**刻意不复用** `FidelitySwingController.
  singularity_margin`, 它读 q[5] 差一位(老类与其测试按决议保持原样)。

步 1 范围(见计划 §7): 滑轨搜索 / roll 搜索 / 非奇异种子链 / 6 轴 DLS 逆解 / FK。
**步 2 起补上速度标定**: 接触瞬时的关节速度由 6×6 雅可比解出(拍心线速度 = 指令、
角速度 = 0), pre/post 端点改为**关节空间**的对称偏移 `q_hit ∓ d`, 其中
`d = |qd|·(T − |qd|/(2·amax))` 是"从静止加速到该速度再匀速、在窗口内恰好走过的距离",
该速度再作为端点速度喂进 `_plan_linear_raw`。

步 1 的"按轴能力收缩跨度"迭代环**已删除**。它当初的假设(窗口塞不下所以要缩跨度)是
错的: 实测八条轴的"末速地板" `(√2−1)·vmax/amax` 最大 0.030 s, 全部远小于窗口
17/240 ≈ 0.0708 s, 即**窗口从来不是速度的约束**; 真正的约束是 vmax 与关节位置裕度,
两者都是对速度的**线性**钳制, 一次闭式求解即可, 迭代环只是绕远路走到同一条解上。
故 `v_scale` 现在是货真价实的速度钳制比, `v_plan` 由 FK 逐行回读坐实。

也不含环境接线(步 3)、观测块(步 4b)、READY_POSE(步 5)。
"""
from dataclasses import dataclass
import math
import os

import numpy as np
import pybullet as p

from src.fidelity_controller import FidelitySwingController

_URDF = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', 'urdf',
    'combined_robot_paddle', 'urdf', 'combined_robot_paddle.urdf'))

# 8 可动关节名(顺序 = 全体可动关节顺序 = [y_slide, x_slide, joint2..joint7])
JT_NAMES = ['y_slide_joint', 'x_slide_joint', 'joint2', 'joint3', 'joint4',
            'joint5', 'joint6', 'joint7']
# 臂列在 8 维中的下标(滑轨占前 2)
ARM_COLS = (2, 3, 4, 5, 6, 7)

# 反向运动学失败的硬失败原因(env 据此走 fault 支路);
# 其余 reason 都是"照打但如实报告"。
FAULT_REASONS = ('ik_failed', 'time_infeasible')

_SCRATCH = None      # (cid, body, face, lo, hi, arm_base_y0) 惰性单例


def _scratch():
    """A 机位私有 scratch 客户端(标准机位, 基座 (0, BASE_Y, 0), 不旋转)。

    用独立客户端而非调用方的 body: 本层的 FK/IK 靠 resetJointState 摆位, 若直接
    在环境本体上做会把每拍的真实状态改掉。所有实例几何完全相同, 故全局共用一份。
    """
    global _SCRATCH
    if _SCRATCH is not None:
        return _SCRATCH
    cid = p.connect(p.DIRECT)
    p.setGravity(0, 0, -9.81, physicsClientId=cid)
    p.setTimeStep(1.0 / 240.0, physicsClientId=cid)
    body = p.loadURDF(_URDF, basePosition=[0, HitKinematicsLayer.BASE_Y, 0],
                      useFixedBase=True, physicsClientId=cid)
    nj = p.getNumJoints(body, physicsClientId=cid)
    name2j = {p.getJointInfo(body, i, physicsClientId=cid)[1].decode(): i
              for i in range(nj)}
    name2link = {p.getJointInfo(body, i, physicsClientId=cid)[12].decode(): i
                 for i in range(nj)}
    idx = np.array([name2j[nm] for nm in JT_NAMES], dtype=int)
    lo = np.array([p.getJointInfo(body, int(i), physicsClientId=cid)[8]
                   for i in idx])
    hi = np.array([p.getJointInfo(body, int(i), physicsClientId=cid)[9]
                   for i in idx])
    # 滑轨零位时【臂基座】的 y 偏移(实测)。不能取滑轨 link 自己的 y:
    # 轨架原点与臂基座差 0.225 m, 差这一项会让滑轨规则整条偏到行程另一端。
    _set_q(cid, body, idx, np.zeros(8))
    arm_base_y0 = float(p.getLinkState(
        body, int(idx[2]), computeForwardKinematics=1,
        physicsClientId=cid)[4][1]) - HitKinematicsLayer.BASE_Y
    _SCRATCH = (cid, body, int(name2link['face_link']), lo, hi, arm_base_y0)
    return _SCRATCH


def _set_q(cid, body, idx, q8):
    for k, j in enumerate(idx):
        p.resetJointState(body, int(j), float(q8[k]), 0.0, physicsClientId=cid)


# ----------------------------------------------------------------------
# 四元数小工具(世界系姿态误差用)
# ----------------------------------------------------------------------
def quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz])


def quat_conj(q):
    return np.array([-q[0], -q[1], -q[2], q[3]])


def quat_to_rotvec(d):
    v = np.asarray(d[:3])
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return np.zeros(3)
    return v / n * (2.0 * math.atan2(n, float(d[3])))


def quat_delta_rotvec(q_target, q_cur):
    """从 q_cur 转到 q_target 的**最短**旋转向量(世界系)。

    取 ΔR 使 R_target = ΔR·R_cur, 即差四元数 q_t ⊗ q_c*(顺序反了得到的是"反向"
    误差, 步 0 踩过: 反过来时 8 个随机点只有 2 个收敛)。

    再按点积对齐半球: q 与 −q 表示同一旋转, 但 `quat_to_rotvec` 分别给出 a·θ 与
    −a·(2π−θ)。取到后者时误差向量指向相反方向, DLS 那一步朝错的方向走。实测不处理
    时 `_ik_arm` 有 5.1%(71/1400)次迭代落在长弧上(最大 4.346 rad); 修正后可达率
    不变(88.0% → 88.0%), 但解算次数少约 2%、失败点残差略降。
    """
    d = quat_mul(q_target, quat_conj(q_cur))
    if d[3] < 0.0:
        d = -d
    return quat_to_rotvec(d)


def _quat_from_axis_angle(axis, angle):
    """轴-角 → 四元数(numpy float64, 不经过 pybullet 的 float32 助手)。"""
    a = np.asarray(axis, dtype=float)
    n = float(np.linalg.norm(a))
    if n < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0])
    s = math.sin(float(angle) / 2.0) / n
    return np.array([a[0] * s, a[1] * s, a[2] * s,
                     math.cos(float(angle) / 2.0)])


@dataclass(frozen=True)
class SwingPlan:
    """一次击球的完整运动学计划。所有位置/向量都在 agent 局部系。

    targets:             (N,8) 每物理步的关节目标, N = contact_step + HALF。
                         行 0..swing_start_index-1 = approach(q_current→q_pre),
                         行 swing_start_index..contact_index = swing(q_pre→q_hit),
                         行 contact_index+1.. = follow(q_hit→q_post)。
    swing_start_index:   env 从此索引起开碰撞监听(= contact_step - HALF)。
    contact_index:       拍子到达击球点那一行(= contact_step - 1)。
    slider_rule:         本次采用的滑轨档 (y_slide, x_slide)。
    hit_point_achieved:  实际达成的拍心(局部系), 与意图的差由 pos_residual_m 给出。
    normal_achieved:     实际达成的拍面法向(黑面)。
    v_cmd / v_plan:      指令拍速 / FK 逐行回读的实际接触拍速(接触行与前一行拍心差分)。
    v_scale:             速度钳制比 ∈[0,1]: 解析解出的接触关节速度被 vmax 与关节位置
                         裕度线性钳制的比例; 乘上 v_cmd 即实际能兑现的接触拍速。
    feasible:            False ⇒ reason 属 FAULT_REASONS, env 应走 fault 支路。
    reason:              'ok'|'projected'|'v_clipped'|'ik_failed'|'time_infeasible'。
    """
    targets: np.ndarray
    swing_start_index: int
    contact_index: int
    q_pre: np.ndarray
    q_hit: np.ndarray
    q_post: np.ndarray
    slider_rule: np.ndarray
    hit_point_achieved: np.ndarray
    normal_achieved: np.ndarray
    v_cmd: np.ndarray
    v_plan: np.ndarray
    v_scale: float
    pos_residual_m: float
    normal_err_rad: float
    joint_margin: float
    singularity_margin: float
    feasible: bool
    reason: str
    n_ik_calls: int


class HitKinematicsLayer(FidelitySwingController):
    """把 9D 拍状态意图转成关节目标序列。

    继承 `FidelitySwingController` 而不是包裹它, 唯一理由是它的私有基元
    `_plan_linear_raw(q0, q1, N, v_start, v_end)` —— 全仓库唯一支持"指定端点速度"的
    梯形插值原语。`plan_swing` 的语义是"到位停住"(端点速度默认 0), 拿它做击球会让
    接触瞬间拍速≈0。本体零改动(它的 37 条测试与 Q2 报告的留档数据不受影响)。
    """

    # === 时序(与旧路径一致, 本层绝不动时序) ===
    HALF_SWING_STEPS = 17              # SWING_DURATION/2 / SIM_TIME_STEP
    SIM_TIME_STEP = 1.0 / 240.0

    # === 空间 ===
    BASE_Y = -2.5                      # A 臂基座世界 y
    FWD_NOMINAL = 0.55                 # 滑轨规则里拍心与臂基座的水平前伸名义量(m)
    RAIL_OFFSETS = (0.0, 0.3, -0.3)    # 滑轨搜索档位(相对规则值)
    ROLL_GRID_DEG = (0, 90, 180, -90, 30, 60, 120, 150, -30, -60, -120, -150)
    ACTION_LOW = np.array([-1.0, -1.8, 0.85])     # 动作盒(仅 scan_envelope 用)
    ACTION_HIGH = np.array([1.0, -0.5, 1.50])

    # === 验收公差 ===
    POS_TOL_M = 3e-3
    NORMAL_TOL_RAD = math.radians(2.0)
    JOINT_MARGIN_MIN = 0.0             # 距关节限位的归一化最小距离
    SINGULARITY_MIN_RAD = math.radians(10.0)

    # === 求解器 ===
    DLS_ITERS = 25
    DLS_LAM = 1e-4
    DLS_MAX_STEP_RAD = 0.35            # 步长限幅, 防大误差下发散
    N_EXTRA_SEEDS = 8
    SEED_MARGIN_MIN_RAD = math.radians(30.0)
    SEED = 0

    # === 约定(见模块 docstring, 勿改回) ===
    NORMAL_LOCAL_AXIS = np.array([0.0, 0.0, -1.0])   # 黑胶皮 = face 局部 −z
    SINGULARITY_JOINT = 6                            # q[6], 不是 q[5]
    HANDLE_LOCAL_AXIS = np.array([0.0, 1.0, 0.0])

    def __init__(self, robot_id, physics_client_id, sim_time_step=1.0 / 240.0,
                 profile="abb_fidelity_v1", seed=None):
        super().__init__(robot_id, physics_client_id, sim_time_step, profile)
        self._cid, self._body, self._face, lo, hi, self.arm_base_y0 = _scratch()
        self._idx = None
        self.lo, self.hi = lo, hi
        self._lo6, self._hi6 = lo[list(ARM_COLS)], hi[list(ARM_COLS)]
        self._seed = self.SEED if seed is None else seed
        self._seed_bank = None         # 惰性: 首次求解时才撒
        self._last_q_hit = None        # 分支连续性: 上一拍的命中位姿作首选种子
        self._n_ik_calls = 0

    # ------------------------------------------------------------------
    # FK
    # ------------------------------------------------------------------
    def _q_index(self):
        if self._idx is None:
            nj = p.getNumJoints(self._body, physicsClientId=self._cid)
            name2j = {p.getJointInfo(self._body, i, physicsClientId=self._cid)[1]
                      .decode(): i for i in range(nj)}
            self._idx = np.array([name2j[nm] for nm in JT_NAMES], dtype=int)
        return self._idx

    def _fk(self, q8):
        """→ (拍心, 姿态四元数, 旋转矩阵)。三个一起给, 免去调用方反复转换。"""
        idx = self._q_index()
        _set_q(self._cid, self._body, idx, q8)
        st = p.getLinkState(self._body, self._face,
                            computeForwardKinematics=1, physicsClientId=self._cid)
        quat = np.array(st[5], dtype=float)
        rot = np.array(p.getMatrixFromQuaternion(quat)).reshape(3, 3)
        return np.array(st[4], dtype=float), quat, rot

    def fk_paddle_center(self, q8):
        return self._fk(q8)[0]

    def fk_paddle_axes(self, q8):
        """→ (拍心, 拍面法向(黑面), 握柄轴), 全在 agent 局部系。"""
        center, _quat, rot = self._fk(q8)
        return (center, rot @ self.NORMAL_LOCAL_AXIS,
                rot @ self.HANDLE_LOCAL_AXIS)

    def singularity_margin(self, q8):
        """腕部奇异裕度(rad): q[6] 偏离 0/±π 的最小角距。

        **不复用** `FidelitySwingController.singularity_margin` —— 那一版读 q[5],
        差一位(见模块 docstring 的实测判据)。
        """
        a = abs(float(q8[self.SINGULARITY_JOINT])) % math.pi
        return min(a, math.pi - a)

    def joint_margin(self, q8):
        """距关节限位的归一化最小距离 ∈[0,0.5]。只看 6 条臂轴。"""
        span = self._hi6 - self._lo6
        q6 = np.asarray(q8, dtype=float)[list(ARM_COLS)]
        return float(np.min(np.minimum(q6 - self._lo6, self._hi6 - q6) / span))

    def forward_velocity_6x6(self, q8):
        """拍心线速度(前 3 行)/角速度(后 3 行)对 6 条臂关节的雅可比。

        解析 J 与数值 J 的一致性达 3e-4(步 0 `--jac-check` 钉死; 数值法的 FD 步长
        不能取小 —— `getLinkState` 绝对精度约 1e-4 m, 步长小了会被舍入噪声淹没)。
        `calculateJacobian` 的列按全体可动关节给, 取臂列 [2:8]。
        """
        idx = self._q_index()
        _set_q(self._cid, self._body, idx, q8)
        lin, ang = p.calculateJacobian(
            self._body, self._face, [0.0, 0.0, 0.0],
            list(np.asarray(q8, dtype=float)), [0.0] * 8, [0.0] * 8,
            physicsClientId=self._cid)
        cols = list(ARM_COLS)
        return np.vstack([np.asarray(lin, dtype=float)[:, cols],
                          np.asarray(ang, dtype=float)[:, cols]])

    def contact_joint_velocity(self, q8, v_cmd):
        """接触瞬时所需的手臂关节速度: 拍心线速度 = v_cmd, 角速度 = 0。

        方阵问题 —— 位置 3 + 姿态 3 共 6 条约束, 臂正好 6 条轴。滑轨在挥拍段静止,
        速度为零, 不进方程。

        用 `lstsq` 而非 `solve`: 奇异门控查的是 joint6 裕度(一个代理指标), 不是 J 的
        条件数, 二者不等价。真退化时 `solve` 会静默给出巨值, `lstsq` 至少给最小范数解。
        """
        J = self.forward_velocity_6x6(q8)
        rhs = np.concatenate([np.asarray(v_cmd, dtype=float), np.zeros(3)])
        qd, *_ = np.linalg.lstsq(J, rhs, rcond=None)
        return qd

    # ------------------------------------------------------------------
    # 姿态构造与可达性
    # ------------------------------------------------------------------
    def normal_to_quat(self, n_target, roll=0.0):
        """构造世界姿态四元数: 拍面法向(局部 −z)指向 n_target, 再绕它转 roll。

        roll 是必须与位置/法向/裕度一起判的自由度, 见 `try_reach_with_roll`。

        全程走 numpy float64, **不**用 `p.getQuaternionFromAxisAngle` /
        `getQuaternionFromEuler` —— 那些助手把四元数压成 float32, 往返后法向保持
        只有 2.9e-8, 达不到测试 5 要求的 1e-9(实测踩到)。
        """
        t = np.asarray(n_target, dtype=float)
        t = t / (np.linalg.norm(t) + 1e-12)
        # 参考姿态: 把局部 −z 转到世界 +y(朝对手), 即绕世界 x 转 +90°
        ref = _quat_from_axis_angle([1.0, 0.0, 0.0], math.pi / 2.0)
        ref_n = np.array([0.0, 1.0, 0.0])
        dot = float(np.clip(np.dot(ref_n, t), -1.0, 1.0))
        if dot > 1.0 - 1e-12:
            base = ref
        elif dot < -1.0 + 1e-12:
            base = _quat_from_axis_angle([1.0, 0.0, 0.0], math.pi)
        else:
            axis = np.cross(ref_n, t)
            base = quat_mul(_quat_from_axis_angle(axis, math.acos(dot)), ref)
        if abs(roll) < 1e-12:
            return base
        return quat_mul(_quat_from_axis_angle(t, float(roll)), base)

    def rail_rule(self, p_target):
        """滑轨规则值: 把臂基座放到目标点后方 FWD_NOMINAL 处, 让臂前伸量恒定。"""
        x_slide = float(np.clip(p_target[0], self.lo[1], self.hi[1]))
        y_slide = float(np.clip(p_target[1] - self.FWD_NOMINAL - self.BASE_Y
                                - self.arm_base_y0, self.lo[0], self.hi[0]))
        return np.array([y_slide, x_slide])

    def rail_candidates(self, p_target):
        """规则值 + 三档偏移。实测只规则 55.6% → ±0.3 档 75.1%(roll=1, 门控 q[6]),
        ±0.6 零增益 —— 滑轨是主导变量, 故先扫滑轨、每档只用一个种子。"""
        base = self.rail_rule(p_target)
        out = []
        for off in self.RAIL_OFFSETS:
            rail = base.copy()
            rail[0] = float(np.clip(rail[0] + off, self.lo[0], self.hi[0]))
            out.append(rail)
        return out

    def make_seed_bank(self, n_extra=None, seed=None):
        """6 轴种子: 非奇异撒点(按腕部裕度降序) + 零位兜底。

        **顺序是关键**: 零位本身是奇异位形(q[6]=0), DLS 从那里出发逃不出奇异流形。
        早先把零位放首位, 441 个 IK 解全部落在奇异上。故零位只作最后兜底。
        """
        if self._seed_bank is not None and n_extra is None and seed is None:
            return self._seed_bank
        n_extra = self.N_EXTRA_SEEDS if n_extra is None else n_extra
        rng = np.random.default_rng(self._seed if seed is None else seed)
        cand, guard = [], 0
        while len(cand) < n_extra and guard < 200 * max(n_extra, 1):
            guard += 1
            q6 = self._lo6 + rng.uniform(0.05, 0.95, 6) * (self._hi6 - self._lo6)
            m = self.singularity_margin(np.concatenate([np.zeros(2), q6]))
            if m >= self.SEED_MARGIN_MIN_RAD:
                cand.append((m, q6))
        cand.sort(key=lambda t: -t[0])
        bank = [q for _, q in cand] + [np.zeros(6)]
        if n_extra == self.N_EXTRA_SEEDS and seed is None:
            self._seed_bank = bank
        return bank

    def _ik_arm(self, rail2, p_target, orn_target, seed6, iters=None):
        """滑轨钉死在 rail2, 只解 6 条臂轴。→ (q6, 位置残差, 法向残差, 迭代数)。"""
        iters = self.DLS_ITERS if iters is None else iters
        orn_target = np.asarray(orn_target, dtype=float)
        self._n_ik_calls += 1
        q6 = np.asarray(seed6, dtype=float).copy()
        best = None
        for it in range(iters):
            q8 = np.concatenate([rail2, q6])
            cur, quat_cur, _rot_cur = self._fk(q8)
            e_pos = np.asarray(p_target, dtype=float) - cur
            e_orn = quat_delta_rotvec(orn_target, quat_cur)
            r = float(np.linalg.norm(e_pos))
            ne = float(np.linalg.norm(e_orn))
            if best is None or r < best[0]:
                best = (r, q6.copy(), ne)
            if r < self.POS_TOL_M and ne < self.NORMAL_TOL_RAD:
                return q6, r, ne, it
            J = self.forward_velocity_6x6(q8)
            dq6 = J.T @ np.linalg.solve(J @ J.T + self.DLS_LAM * np.eye(6),
                                        np.concatenate([e_pos, e_orn]))
            step = float(np.max(np.abs(dq6)))
            if step > self.DLS_MAX_STEP_RAD:
                dq6 *= self.DLS_MAX_STEP_RAD / step
            q6 = np.clip(q6 + dq6, self._lo6, self._hi6)
        return best[1], best[0], best[2], iters

    def _sol_ok(self, q6, rail2, pos_res, normal_err, margin_min):
        q8 = np.concatenate([rail2, q6])
        return (pos_res <= self.POS_TOL_M
                and normal_err <= self.NORMAL_TOL_RAD
                and self.joint_margin(q8) >= self.JOINT_MARGIN_MIN
                and self.singularity_margin(q8) >= margin_min)

    def try_reach(self, p_target, orn_target, seeds, margin_min=None,
                  rails=None):
        """滑轨搜索 + 6 轴 DLS。→ (ok, (q6, rail2, 位置残差, 法向残差))。

        顺序是刻意的: 先每个滑轨档用**首选种子**扫一遍, 全败才动用备用种子 ——
        实测换滑轨档的收益远大于换种子(只规则 55.6% → ±0.3 档 75.1%), 这样能把
        可达点的平均解算次数压到 1 次左右。
        """
        margin_min = (self.SINGULARITY_MIN_RAD if margin_min is None
                      else margin_min)
        rails = self.rail_candidates(p_target) if rails is None else rails
        best = None
        for rail2 in rails:
            q6, r, ne, _ = self._ik_arm(rail2, p_target, orn_target, seeds[0])
            if best is None or r < best[2]:
                best = (q6, rail2, r, ne)
            if self._sol_ok(q6, rail2, r, ne, margin_min):
                return True, best
        for rail2 in rails:
            for sd in seeds[1:]:
                q6, r, ne, _ = self._ik_arm(rail2, p_target, orn_target, sd)
                if best is None or r < best[2]:
                    best = (q6, rail2, r, ne)
                if self._sol_ok(q6, rail2, r, ne, margin_min):
                    return True, best
        return False, best

    def try_reach_with_roll(self, p_target, normal, seeds, rail2=None,
                            roll_pref=0.0, margin_min=None, max_rolls=None):
        """在 roll 上搜一圈再落到 `try_reach`。→ (ok, cand, roll_rad)。

        **roll 是可达性的主导变量, 必须搜。** 实测(150 点 × 3 法向, 门控 q[6],
        滑轨 ±0.3): 不搜 roll 75.1% → 搜 12 档 88.0%。机制**不是**"躲腕奇异"
        —— 早先那条注释引的 joint5=0.000 是错索引; 用正确索引复测同一目标,
        roll=0 处 joint6 裕度 79°, 根本不在奇异上。真正的机理是: roll 决定机械臂
        用哪一组构型去够**同一个拍面朝向**, 有些 roll 位根本解不到该朝向。
        """
        order = [roll_pref] + [math.radians(d) for d in self.ROLL_GRID_DEG
                               if abs(math.radians(d) - roll_pref) > 1e-9]
        if max_rolls is not None:
            order = order[:max_rolls]
        rails = None if rail2 is None else [np.asarray(rail2, dtype=float)]
        fallback = None
        for rd in order:
            orn = self.normal_to_quat(normal, roll=rd)
            ok, cand = self.try_reach(p_target, orn, seeds,
                                      margin_min=margin_min, rails=rails)
            if ok:
                return True, cand, rd
            if fallback is None:
                fallback = (cand, rd)
        return False, fallback[0], fallback[1]

    # ------------------------------------------------------------------
    # 计划构造(步 1: 无速度标定, 见模块 docstring)
    # ------------------------------------------------------------------
    # 投影容差: IK 未达 POS_TOL 但残差仍在此以内时照打并记 'projected';
    # 超过则判 'ik_failed' 走 fault 支路。步 1 取的保守值, 步 4b 标定后可调。
    PROJECT_TOL_M = 0.05

    def _infeasible(self, reason, q_current, v_cmd):
        """硬失败: 返回空 targets —— 调用方忽略 feasible 会立刻炸, 而不是静默挥拍。"""
        z3 = np.zeros(3)
        q8 = np.asarray(q_current, dtype=float)
        return SwingPlan(
            targets=np.zeros((0, 8)), swing_start_index=0, contact_index=0,
            q_pre=q8.copy(), q_hit=q8.copy(), q_post=q8.copy(),
            slider_rule=np.zeros(2), hit_point_achieved=z3.copy(),
            normal_achieved=z3.copy(), v_cmd=np.asarray(v_cmd, dtype=float),
            v_plan=None, v_scale=1.0, pos_residual_m=float('nan'),
            normal_err_rad=float('nan'), joint_margin=float('nan'),
            singularity_margin=float('nan'), feasible=False, reason=reason,
            n_ik_calls=self._n_ik_calls)

    def plan_hit(self, hit_point, normal, swing_velocity, q_current,
                 contact_step):
        """把一次击球意图落成关节目标序列。

        输入与输出全在 **agent 局部系**; `contact_step` 由调用方算好, 本层绝不动时序。
        `swing_velocity` 经 6×6 雅可比解成接触瞬时的关节速度, 再按 vmax 与关节位置裕度
        线性钳制; 未被钳制时 `v_scale=1.0`, 否则接触拍速按同比例缩小, `v_plan` 回读坐实。
        """
        self._n_ik_calls = 0
        half = int(self.HALF_SWING_STEPS)
        contact_step = int(contact_step)
        approach_steps = contact_step - half
        n_total = contact_step + half

        hit_point = np.asarray(hit_point, dtype=float)
        v_cmd = np.asarray(swing_velocity, dtype=float)
        nrm = np.asarray(normal, dtype=float)
        nrm = nrm / (np.linalg.norm(nrm) + 1e-12)
        q8_now = np.asarray(q_current, dtype=float).copy()

        if approach_steps <= 0:
            return self._infeasible('time_infeasible', q8_now, v_cmd)

        T = half * self.sim_time_step

        # 命中位姿的种子链: 上一拍命中位姿(分支连续性)→ 当前臂位形 → 非奇异种子库
        seeds_hit = []
        if self._last_q_hit is not None:
            seeds_hit.append(self._last_q_hit)
        seeds_hit.append(q8_now[list(ARM_COLS)].copy())
        seeds_hit.extend(self.make_seed_bank())

        ok_hit, cand_hit, _roll_hit = self.try_reach_with_roll(
            hit_point, nrm, seeds_hit)
        q_hit6, rail_hit, r_hit, ne_hit = cand_hit
        q_hit8 = np.concatenate([rail_hit, q_hit6])

        reason = 'ok'
        if not ok_hit:
            reason = ('projected' if r_hit <= self.PROJECT_TOL_M
                      else 'ik_failed')
            if reason == 'ik_failed':
                return self._infeasible('ik_failed', q8_now, v_cmd)

        # 挥拍段必须在 HALF 步内走完 —— 接触时刻由调用方定死, 窗口不可延长。
        #
        # ① 接触瞬时的关节速度: 解 6×6 雅可比, 使拍心线速度 = 指令、角速度 = 0。
        # 角速度置零不是保守取舍而是动作语义 —— 9D 意图里没有旋转分量, 让拍子在接触
        # 瞬间自转会把意图外的旋转带进碰撞。
        qd_hit = self.contact_joint_velocity(q_hit8, v_cmd)

        # 端点速度的**可达上限**逐轴取小:
        #   vmax   —— 单轴速度上限;
        #   amax·T —— 从静止起步, 窗口内能加到的速度上限(超过它压根到不了);
        #   位置裕度 —— 见 ③, 满足端点速度所需的半程 d = V·(T − V/(2·amax)) 随 V 单调增,
        #              令 d = 单侧余量即可解出该轴的速度上限(下式的较小根)。
        # 这里**没有窗口项**: 实测八条轴的末速地板 (√2−1)·vmax/amax 最大 0.030 s, 远小于
        # 窗口 T ≈ 0.0708 s —— 窗口从来不是约束, vmax/amax 才是, 而它们对速度是线性的。
        # 这正是步 1 那个"按轴能力收缩跨度"的迭代环站不住的原因。
        amax6 = np.asarray(self.profile.max_accel, dtype=float)[list(ARM_COLS)]
        vmax6 = np.asarray(self.profile.max_velocity, dtype=float)[list(ARM_COLS)]
        margin6 = np.minimum(q_hit6 - self._lo6, self._hi6 - q_hit6)
        cap_margin = amax6 * (T - np.sqrt(
            np.maximum(T * T - 2.0 * margin6 / amax6, 0.0)))
        cap6 = np.minimum(np.minimum(vmax6, amax6 * T), cap_margin)
        need6 = np.abs(qd_hit)
        hot = need6 > 1e-12
        v_scale = 1.0 if not np.any(hot) else max(
            0.0, min(1.0, float(np.min(cap6[hot] / need6[hot]))))

        # ③ pre/post 走**关节空间**对称偏移, 不再对笛卡尔点重解 IK。偏移量**不是** qd·T/2:
        # 从静止加速到 V 再匀速, 窗口内走过的距离是 d = V·(T − V/(2·amax)) > V·T/2, 二者仅
        # 在 V = amax·T 的巧合下相等。喂小了 d, `_ab_profile` 会解出峰值低于 V 的剖面(面积
        # 不足时它的较小根 < V), **请求的端点速度被静默不兑现** —— 实测踩到: 指令 1.044 m/s
        # 只兑现 0.583 m/s 而 v_scale 仍报 1.0。用对 d 后接触行取到 V 本身。
        # 附带性质: Δq = q_hit − q_pre 与 qd 恒同号, 正好对上 `_plan_linear_raw` 按 dq
        # 方向解释 |v_end| 的口径。
        qd = v_scale * qd_hit
        d6 = qd * (T - np.abs(qd) / (2.0 * amax6))
        # `_plan_linear_raw` 按 8 轴索引端点速度, 故补足维度; 滑轨在挥拍段静止, 零是真值。
        qd8 = np.zeros(8)
        qd8[list(ARM_COLS)] = qd
        q_pre8, q_post8 = q_hit8.copy(), q_hit8.copy()
        q_pre8[list(ARM_COLS)] -= d6
        q_post8[list(ARM_COLS)] += d6

        # ④ 端点速度喂进剖面 —— 这正是本层继承 FidelitySwingController 的唯一理由
        # (见类 docstring)。swing 从静止加速到接触速度、follow 再减速回静止, 接缝处
        # 速度连续, 接触行取到的是峰值附近而不是尾零。
        swing = self._plan_linear_raw(q_pre8, q_hit8, half, v_end=qd8)
        follow = self._plan_linear_raw(q_hit8, q_post8, half, v_start=qd8)
        if swing.steps != half:
            return self._infeasible('time_infeasible', q8_now, v_cmd)

        # approach 段: 从当前位形走到 q_pre。窗口由调用方给的 contact_step 决定,
        # 走不完就是真来不及(与环境的 insufficient_time 同源), 不在这里补救。
        #
        # **已知缺口(步 3 未解)**: 接近段耗时里滑轨是大头 —— 滑轨轴速只有 2/4 m/s,
        # 从 ready 的 y_slide≈0.38 移到命中档 ≈0.82 光移动就 ~0.22 s, 而接近窗口由球
        # 飞行时间决定。滑轨档现在只按 IK 可达性选, 不看接近代价。解 = 把"接近时间"
        # 并进滑轨选择判据, 此处只如实判 time_infeasible。
        approach = self._plan_linear_raw(q8_now, q_pre8, approach_steps)
        if approach.steps != approach_steps:
            return self._infeasible('time_infeasible', q8_now, v_cmd)

        # follow 段: 接触已发生, 减速窗口不够只报告不判失败(计划 §二③),
        # 超长时截到 HALF —— 截断的只是收拍余量。
        follow_targets = follow.targets[:half]

        targets = np.vstack([approach.targets, swing.targets, follow_targets])
        if targets.shape != (n_total, 8):
            raise AssertionError(
                f'目标序列形状 {targets.shape} != 预期 {(n_total, 8)}')

        self._last_q_hit = q_hit6
        center, normal_ach, _handle = self.fk_paddle_axes(q_hit8)
        v_scale = float(v_scale)
        if v_scale < 1.0 - 1e-9 and reason == 'ok':
            reason = 'v_clipped'
        # FK 回读接触拍速: 取 targets 相邻两行的实际差分, 而不是拿 v_scale·v_cmd 交差。
        # 剖面一旦退化走线性兜底(`_plan_linear_raw` 里 prof is None 的分支), 端点速度
        # 不会被兑现 —— 只有回读才看得出来, 解析值会继续谎报。
        ci = contact_step - 1
        v_plan = (self.fk_paddle_axes(targets[ci])[0]
                  - self.fk_paddle_axes(targets[ci - 1])[0]) / self.sim_time_step
        return SwingPlan(
            targets=targets,
            swing_start_index=approach_steps,
            contact_index=contact_step - 1,
            q_pre=q_pre8, q_hit=q_hit8, q_post=q_post8,
            slider_rule=rail_hit.copy(),
            hit_point_achieved=center,
            normal_achieved=normal_ach,
            v_cmd=v_cmd, v_plan=v_plan, v_scale=v_scale,
            pos_residual_m=float(r_hit),
            normal_err_rad=float(ne_hit),
            joint_margin=self.joint_margin(q_hit8),
            singularity_margin=self.singularity_margin(q_hit8),
            feasible=True, reason=reason,
            n_ik_calls=self._n_ik_calls)

    # ------------------------------------------------------------------
    # 供探针复用的批量扫描(不另写一份实现)
    # ------------------------------------------------------------------
    def scan_envelope(self, points, normals, max_rolls=None):
        """→ (ok, pos_res, rail) 三个等长数组, 逐 (点 × 法向) 展开。

        探针的 `--envelope` 走这里, 保证"探针量到的可达率"与"层实际会怎么做"
        是同一份实现 —— 两处各写一遍必然漂移。
        """
        n_pt, n_nm = len(points), len(normals)
        ok = np.zeros((n_pt, n_nm), dtype=bool)
        res = np.full((n_pt, n_nm), np.nan)
        rail = np.zeros((n_pt, n_nm, 2))
        seeds = self.make_seed_bank()
        for i, pt in enumerate(points):
            for k, nm in enumerate(normals):
                got, cand, _roll = self.try_reach_with_roll(
                    np.asarray(pt, dtype=float),
                    np.asarray(nm, dtype=float), seeds, max_rolls=max_rolls)
                ok[i, k] = got
                res[i, k] = cand[2]
                rail[i, k] = cand[1]
        return ok, res, rail
