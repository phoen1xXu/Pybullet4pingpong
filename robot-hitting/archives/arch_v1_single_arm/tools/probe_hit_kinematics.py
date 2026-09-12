#!/usr/bin/env python
# tools/probe_hit_kinematics.py
"""击球运动学层标定探针(计划步 0)。只读测量, 不改任何训练产物。

两件事:
  --envelope  扫动作盒, 对比两条路径的可达性:
                旧: pybullet 内置 IK 按全身 8 轴解(现役 _swing_once 走的路)
                新: 滑轨按规则显式定 + 只对 6 轴臂做 DLS 逆解(拟采用的方案)
              给出可达率、按 y/z 分档的可达表、实测可达子盒。
              **这个读数决定动作盒要不要重画**(死区只剩角落 → 投影即可;
              仍是大片 → 重画盒子)。
              实测头条(2026-09-12 受控复测, 门控 q[6]): 动作盒按真实分布采样
              300 组(位置均匀 × 法向盒均匀), 全搜索可达 **94.3%**(283/300);
              失败点 100% 落在近网带 y > −0.85, 其中 65% 同时 z > 1.30。
              ⇒ **结论: 不重画动作盒**, 残余走 IK 层投影 + 残差上报。
              口径与复现: `tools/probe_gate_index_check.py` 第 4 节(本工具自身的
              `--envelope` 走的是"固定法向 × 点"的叉积口径, 数字不同不可混用)。

  --ready     扫关节空间找准备姿态候选(现役 READY_POSE 全零, 其拍面朝侧向,
              且 joint6 落在腕奇异上), 按六项指标筛。

  --jac-check 钉死 calculateJacobian 的语义(解析 J 对数值 J), 10 秒级。

用法:
  ../../.venv311/Scripts/python.exe tools/probe_hit_kinematics.py --envelope --n 2000
  ../../.venv311/Scripts/python.exe tools/probe_hit_kinematics.py --envelope --grid
  ../../.venv311/Scripts/python.exe tools/probe_hit_kinematics.py --ready
  ../../.venv311/Scripts/python.exe tools/probe_hit_kinematics.py --jac-check
"""
import argparse
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import pybullet as p

DT = 1.0 / 240.0
URDF = os.path.join(ROOT, 'urdf', 'combined_robot_paddle', 'urdf',
                    'combined_robot_paddle.urdf')
BASE_Y = -2.5                      # A 臂基座世界 y(镜像后 B 臂同构)
JT_NAMES = ['y_slide_joint', 'x_slide_joint', 'joint2', 'joint3', 'joint4',
            'joint5', 'joint6', 'joint7']
ARM = (2, 3, 4, 5, 6, 7)

# 现役动作盒(competitive_rally_env 继承基类的 hit 盒)
HIT_LO = np.array([-1.0, -1.8, 0.85])
HIT_HI = np.array([1.0, -0.5, 1.50])

POS_TOL = 3e-3                     # 位置残差门槛(m)
NORMAL_TOL = math.radians(2.0)
DLS_ITERS = 25
DLS_LAM = 1e-4
# getLinkState 的绝对精度约 1e-4 m, 步长取小了会被舍入噪声淹没: --jac-check
# 实测解析/数值 J 之差随 eps 从 1e-7 的 2.6 单调降到 1e-3 的 4.5e-4(0.045%),
# 再大转向截断误差。故 FD 步长定在 1e-3; 生产路径一律走解析 J。
FD_EPS = 1e-3

# 扫描用的代表法向: 正前 / 前上 30° / 前上 45°(动作盒 normal 分量的 y,z 恒正)
DEFAULT_NORMALS = [(0.0, 1.0, 0.0), (0.0, 0.866, 0.5), (0.0, 0.707, 0.707)]


# ----------------------------------------------------------------------
# 场景
# ----------------------------------------------------------------------
def setup():
    cid = p.connect(p.DIRECT)
    p.setGravity(0, 0, -9.81, physicsClientId=cid)
    p.setTimeStep(DT, physicsClientId=cid)
    body = p.loadURDF(URDF, basePosition=[0, BASE_Y, 0], useFixedBase=True,
                      physicsClientId=cid)
    n = p.getNumJoints(body, physicsClientId=cid)
    name2j = {p.getJointInfo(body, i, physicsClientId=cid)[1].decode(): i
              for i in range(n)}
    idx = np.array([name2j[nm] for nm in JT_NAMES], dtype=int)
    lo = np.array([p.getJointInfo(body, i, physicsClientId=cid)[8] for i in idx])
    hi = np.array([p.getJointInfo(body, i, physicsClientId=cid)[9] for i in idx])
    name2link = {p.getJointInfo(body, i, physicsClientId=cid)[12].decode(): i
                 for i in range(n)}
    face = name2link['face_link']
    red = name2link['red_rubber_link']
    # 滑轨零位时【臂基座】的 y 偏移(实测, 不硬编码轨架→臂基座的固定偏移)。
    # 注意不能取滑轨 link 自己的 y: 轨架原点与臂基座差 0.225 m, 差这一项会让
    # 滑轨规则整条偏到行程另一端。
    set_q(cid, body, idx, np.zeros(8))
    arm_base_y0 = np.array(p.getLinkState(body, int(idx[2]),
                                          computeForwardKinematics=1,
                                          physicsClientId=cid)[4])[1] - BASE_Y
    return cid, body, idx, lo, hi, face, arm_base_y0, red


def set_q(cid, body, idx, q8):
    for k, j in enumerate(idx):
        p.resetJointState(body, int(j), float(q8[k]), 0.0, physicsClientId=cid)


def fk_link(cid, body, idx, link, q8):
    """任意 link 的位姿(worldLinkFramePosition/Orientation, 即 link 帧)。"""
    set_q(cid, body, idx, q8)
    st = p.getLinkState(body, link, computeForwardKinematics=1,
                        physicsClientId=cid)
    return np.array(st[4]), np.array(st[5])


def fk_pose(cid, body, idx, face, q8):
    """拍面中心位姿(link 帧, 索引 4/5)。第三项是 CoM 帧, 供 --jac-check 对照。"""
    set_q(cid, body, idx, q8)
    st = p.getLinkState(body, face, computeForwardKinematics=1,
                        physicsClientId=cid)
    return np.array(st[4]), np.array(st[5]), np.array(st[0])


def red_rubber_orientation(target_normal):
    """现役生产口径的姿态构造(复刻 RobotController.calculate_orientation_from_normal)。

    这是 normal_to_quat 在 u_local = +z、参考姿态 Rx(-90°) 处的**带 roll 特例**。
    只约束法向, 绕法向的 roll 由固定世界参考轴决定 → 不受控自由度。
    仅用于在探针里忠实复刻旧路径, 新层不用它。
    """
    ref_n = np.array([0.0, 1.0, 0.0])
    ref_e = [-math.pi / 2, 0, 0]
    tn = np.asarray(target_normal, dtype=float)
    tn = tn / np.linalg.norm(tn)
    dot = float(np.clip(np.dot(ref_n, tn), -1.0, 1.0))
    if np.isclose(dot, 1.0):
        return np.array(p.getQuaternionFromEuler(ref_e))
    if np.isclose(dot, -1.0):
        axis, ang = [1, 0, 0], math.pi
    else:
        axis, ang = np.cross(ref_n, tn), math.acos(dot)
    dq = np.array(p.getQuaternionFromAxisAngle(list(axis), ang))
    rq = np.array(p.getQuaternionFromEuler(ref_e))
    return np.array(p.multiplyTransforms([0, 0, 0], list(dq),
                                         [0, 0, 0], list(rq))[1])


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

    2026-09-12 补: 原先直接 `quat_to_rotvec(q_t ⊗ q_c*)`, 没处理四元数双覆盖 ——
    q 与 −q 表示同一旋转, 但 rotvec 分别是 a·θ 与 −a·(2π−θ), 取到后者时误差向量
    方向相反, DLS 那一步朝错的方向走。实测 `ik_arm` 有 5.1%(71/1400)次迭代落在长弧
    上; `numeric_jac6` 更严重, 角部会伪造成 2π/eps ≈ 6.3e3 量级(实测 5.9e3, 而正确
    值约 2e-4), 只因 `--jac-check` 一直在近零位采样才没暴露。层侧同名函数已同步。
    """
    d = quat_mul(q_target, quat_conj(q_cur))
    if d[3] < 0.0:
        d = -d
    return quat_to_rotvec(d)


def rotvec_to_quat(v):
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0])
    ax = v / th
    return np.array([ax[0] * math.sin(th / 2), ax[1] * math.sin(th / 2),
                     ax[2] * math.sin(th / 2), math.cos(th / 2)])


# 准备姿态的目标带(局部系; 局部 = A 臂世界)。尺度参照: base_link 在 z=0.8205,
# 台面约 0.76, 零位拍心在 (0,-1.741,1.4375) 即基座前 0.53 m。带取机器人自身尺度,
# 不要把人类"胸口高度"直觉套上来 —— 那会强制手臂伸展, 而伸展构型在 joint4 上贴限。
READY_X_ABS = 0.20
READY_Y = (-2.20, -1.45)
READY_Z = (0.95, 1.80)
READY_FWD_DEG = 25.0
READY_SING_DEG = 25.0
READY_JM = 0.10
READY_CLEAR = 0.05


def _rot(q, v):
    """把 link 局部向量旋到世界系。"""
    R = np.array(p.getMatrixFromQuaternion(np.asarray(q, dtype=float).tolist())
                 ).reshape(3, 3)
    return R @ np.asarray(v, dtype=float)


def wrist_margin(q8):
    """腕部奇异裕度(rad): joint6(8 维里的索引 **6**)偏离 0/±π 的最小角距。

    索引必须是 6 不是 5 —— 实测定死(2026-09-12): 只扫 joint6 时 6×6 雅可比最小
    奇异值在 0 处归零(sigma_min=0.00000), 只扫 joint5 时全程 0.083–0.114 无异常。
    刻意**不复用** `FidelitySwingController.singularity_margin` —— 那一版读 q[5],
    差一位(其 docstring 自述 "URDF joint6 ↔ ABB 轴5" 与实现矛盾; 老类与它的测试
    按用户 2026-09-12 决议保持原样, 新层与探针一律用本函数)。
    """
    a = abs(float(q8[6])) % math.pi
    return min(a, math.pi - a)


def normal_to_quat(n_target, u_local=(0.0, 1.0, 0.0), roll=0.0):
    """构造世界姿态四元数: 使 link 局部轴 u_local 指向 n_target, 再绕 n 转 roll。

    这才是通用形式。旧的 calculate_orientation_from_normal 是它在
    u_local = +z 处的特例(参考欧拉角 Rx(-90°) 把 +z 映到参考法向 [0,1,0])。
    **局部轴必须与目标 link 匹配**: 该函数是给 red_rubber_link 写的, 而
    face_link 的局部法向轴是 ±y —— 用错约定等于要求拍子侧棱对着对手。
    """
    u = np.asarray(u_local, dtype=float)
    u = u / np.linalg.norm(u)
    n = np.asarray(n_target, dtype=float)
    n = n / np.linalg.norm(n)
    d = float(np.clip(np.dot(u, n), -1.0, 1.0))
    if np.isclose(d, 1.0):
        base = np.array([0.0, 0.0, 0.0, 1.0])
    else:
        if np.isclose(d, -1.0):
            axis = np.cross(u, [1.0, 0.0, 0.0])
            if np.linalg.norm(axis) < 1e-8:
                axis = np.cross(u, [0.0, 1.0, 0.0])
            ang = math.pi
        else:
            axis, ang = np.cross(u, n), math.acos(d)
        axis = axis / np.linalg.norm(axis)
        base = np.array(p.getQuaternionFromAxisAngle(list(axis), ang))
    if abs(roll) > 1e-12:
        base = quat_mul(np.array(p.getQuaternionFromAxisAngle(list(n), float(roll))),
                        base)
    return base


# ----------------------------------------------------------------------
# 滑轨规则: 把 8 轴对 5 约束的冗余显式吃掉 2 维
# ----------------------------------------------------------------------
def rail_rule(p_local, base_y0, fwd_nominal):
    """滑轨规则: 把臂基座放到目标点后方 fwd_nominal 处(沿 -y), 让臂前伸量恒定。

    base_y0 = 滑轨零位时臂基座的 y(相对 BASE_Y), 故
        base_y = BASE_Y + base_y0 + y_slide = p_y - fwd_nominal
    """
    x_slide = float(np.clip(p_local[0], -2.0, 2.0))
    y_slide = float(np.clip(p_local[1] - fwd_nominal - BASE_Y - base_y0, -1.0, 1.0))
    return np.array([y_slide, x_slide])


# ----------------------------------------------------------------------
# 6 轴臂 DLS 逆解(位置 + 完整姿态 = 6 维任务)
# ----------------------------------------------------------------------
def analytic_jac6(cid, body, idx, face, q8):
    """拍面中心的线/角雅可比 6x6(仅臂列)。与数值 J 的一致性由 --jac-check 锁。"""
    lin, ang = p.calculateJacobian(
        body, face, [0.0, 0.0, 0.0], list(np.asarray(q8, dtype=float)),
        [0.0] * 8, [0.0] * 8, physicsClientId=cid)
    J = np.vstack([np.asarray(lin, dtype=float)[:, list(ARM)],
                   np.asarray(ang, dtype=float)[:, list(ARM)]])
    return J


def numeric_jac6(cid, body, idx, face, q8):
    p_cur, orn_cur, _ = fk_pose(cid, body, idx, face, q8)
    J = np.zeros((6, 6))
    for k, aj in enumerate(ARM):
        qq = np.array(q8, dtype=float)
        qq[aj] += FD_EPS
        p2, orn2, _ = fk_pose(cid, body, idx, face, qq)
        J[:3, k] = (p2 - p_cur) / FD_EPS
        J[3:, k] = quat_delta_rotvec(orn2, orn_cur) / FD_EPS
    return J


def ik_arm(cid, body, idx, lo, hi, face, q_rail2, p_target, orn_target, seed6,
           iters=DLS_ITERS, use_analytic_jac=True):
    """滑轨固定在 q_rail2, 只解 6 轴臂。返回 (q6, pos_res, normal_err, n_iter)。"""
    q6 = np.asarray(seed6, dtype=float).copy()
    lo6 = lo[list(ARM)]
    hi6 = hi[list(ARM)]
    best = None
    for it in range(iters):
        q8 = np.concatenate([q_rail2, q6])
        p_cur, orn_cur, _ = fk_pose(cid, body, idx, face, q8)
        e_pos = np.asarray(p_target) - p_cur
        # 世界系姿态误差: 取 ΔR 使 R_target = ΔR·R_cur, 即 q_t ⊗ q_c*(走短弧)
        e_orn = quat_delta_rotvec(np.asarray(orn_target), orn_cur)
        e = np.concatenate([e_pos, e_orn])
        r = float(np.linalg.norm(e_pos))
        if best is None or r < best[0]:
            best = (r, q6.copy(), p_cur, orn_cur)
        if r < POS_TOL and np.linalg.norm(e_orn) < NORMAL_TOL:
            return q6, r, float(np.linalg.norm(e_orn)), it
        J = (analytic_jac6(cid, body, idx, face, q8) if use_analytic_jac
             else numeric_jac6(cid, body, idx, face, q8))
        dq6 = J.T @ np.linalg.solve(J @ J.T + DLS_LAM * np.eye(6), e)
        step = float(np.max(np.abs(dq6)))
        if step > 0.35:                      # 步长限幅, 防大误差下发散
            dq6 *= 0.35 / step
        q6 = np.clip(q6 + dq6, lo6, hi6)
    return best[1], best[0], np.linalg.norm(quat_to_rotvec(
        quat_mul(best[3], quat_conj(np.asarray(orn_target))))), iters


def make_seed_bank(lo, hi, n_extra, seed):
    """IK 种子库: 非奇异撒点(按腕部裕度降序) + 零位兜底。

    **顺序是关键**。早先把零位放首位, 结果 441 个 IK 解**全部**落在腕奇异上
    (wrist_margin=0°)—— 零位本身就是奇异位形(joint6=0), DLS 从那里出发逃不出
    奇异流形。故先给裕度最大的一批, 零位只在别的种子都不行时才当兜底。
    (早先此处写作 joint5≈0, 系旧错索引所读; 结论不变, 见 `wrist_margin` 的说明。)
    """
    rng = np.random.default_rng(seed)
    lo6, hi6 = lo[list(ARM)], hi[list(ARM)]
    cand = []
    guard = 0
    while len(cand) < n_extra and guard < 200 * max(n_extra, 1):
        guard += 1
        q = lo6 + rng.uniform(0.05, 0.95, 6) * (hi6 - lo6)
        m = wrist_margin(np.concatenate([np.zeros(2), q]))
        if m >= math.radians(30.0):
            cand.append((m, q))
    cand.sort(key=lambda t: -t[0])
    out = [q for _, q in cand]
    out.append(np.zeros(6))
    return out


# 滑轨搜索档位: 相对滑轨规则的偏移(m)。
# 实测(150 点 × 3 法向, 门控 = q[6] 正确索引, 见 `wrist_margin` 说明):
#   只试规则本身        roll=1 55.6%   roll=12 76.4%
#   规则 ± {0,.3}       roll=1 75.1%   roll=12 88.0%   ← 增益全部来自这里
#   再加 ±0.6           roll=1 76.7%   roll=12 88.0%   (roll=12 下零增益)
# 故滑轨是主导变量, 种子是次要变量 —— 先扫滑轨、每个位只用一个种子。
# 注: 此处早先引的"64.3% → 83.1%"是**错索引门控**下的另一套采样, 不可复用;
# 上表是 2026-09-12 单次受控复测(150 点 × 3 法向, 同种子同采样)。
# roll=1 列的读数在同日修掉姿态误差长弧问题后上移(旧: 53.8/73.6/75.3), roll=12
# 列逐位不变 —— 搜得越少, 白走的迭代越伤。
RAIL_OFFSETS = (0.0, 0.3, -0.3)


def _rail_candidates(p_local, base_y0, fwd_nominal, offsets=RAIL_OFFSETS):
    base = rail_rule(p_local, base_y0, fwd_nominal)
    xs = base[1]
    out = []
    for off in offsets:
        cand = np.array([float(np.clip(base[0] + off, -1.0, 1.0)), xs])
        if not any(np.allclose(cand, c) for c in out):
            out.append(cand)
    return out


def _ok_sol(q6, r, ne, margin_min):
    return (r <= POS_TOL and ne <= NORMAL_TOL
            and wrist_margin(np.concatenate([np.zeros(2), q6])) >= margin_min)


def try_reach(cid, body, idx, lo, hi, face, base_y0, p_target, orn_target,
              seeds, fwd_nominal, margin_min=None):
    """三级串联里的第 3 级: 滑轨搜索 + 6 轴 DLS。返回 (ok, 诊断字典)。

    顺序是刻意的: 先每个滑轨档用首选种子扫一遍, 全部失败才动用备用种子。
    实测换滑轨档的收益远大于换种子, 这样能把可达点的平均解算次数压到 1 次左右。
    验收除位置/法向残差外还含**腕部奇异裕度** —— 奇异位形下姿态自由度退化,
    关节速度会爆, 对"接触时刻拍速精确"是硬伤。
    """
    if margin_min is None:
        margin_min = math.radians(10.0)
    rails = _rail_candidates(p_target, base_y0, fwd_nominal)
    best = None
    n_try = 0
    for rail2 in rails:
        n_try += 1
        q6, r, ne, _ = ik_arm(cid, body, idx, lo, hi, face, rail2,
                              p_target, orn_target, seeds[0])
        if best is None or r < best[1]:
            best = (q6, r, ne, rail2)
        if _ok_sol(q6, r, ne, margin_min):
            return True, _diag(best, n_try)
    for rail2 in rails:
        for sd in seeds[1:]:
            n_try += 1
            q6, r, ne, _ = ik_arm(cid, body, idx, lo, hi, face, rail2,
                                  p_target, orn_target, sd)
            if best is None or r < best[1]:
                best = (q6, r, ne, rail2)
            if _ok_sol(q6, r, ne, margin_min):
                return True, _diag(best, n_try)
    return False, _diag(best, n_try)


def _diag(best, n_try):
    return {'rail': best[3], 'q6': best[0], 'pos_res': best[1],
            'normal_err': best[2], 'n_try': n_try}


# roll 搜索网格(度)。顺序 = 优先级: 先偏好值, 再最近的偏移。
# 实测(300 组动作盒采样, 含 10° 奇异判据): 不搜 roll 79.3%,
# 搜 {0,±90,180} 91.7%, 搜 12 档 94.7%。命中分布以 0 为主(238/300),
# 但正是那 20% 的尾部把可达率拖下来 —— roll 是可达性的决定性变量。
ROLL_GRID_DEG = (0, 90, 180, -90, 30, 60, 120, 150, -30, -60, -120, -150)


def try_reach_with_roll(cid, body, idx, lo, hi, face, base_y0, p_target,
                        normal, seeds, fwd_nominal, roll_pref=0.0,
                        roll_grid_deg=ROLL_GRID_DEG, margin_min=None,
                        max_rolls=None):
    """在 roll 上搜一圈再落到 try_reach。返回 (ok, diag, roll_rad)。

    为什么必须搜(收益是实测的, 但**早先写的机制是错的**): 早先这条注释说
    "最小旋转那个 roll 恰好落在腕奇异上", 引的读数是 joint5=0.000(裕度 0°)。
    joint5 **不是**奇异轴(见 `wrist_margin`), 用正确索引复测同一目标
    (0,-1.75,1.15) 正前法向:

        roll=  0   位置残差 1e-4   joint5 裕度  0.0°   joint6 裕度 79.0°
        roll= 30                   27.0°              86.2°
        roll= 60                   44.0°              80.8°
        roll= 90                   54.2°              66.4°
        roll=180                    0.0°              71.3°

    即 roll=0 处 joint6 裕度 79°, 根本不在奇异上; 真正被 roll 决定的是 joint5,
    而 joint5 的 0 值不是奇异。**roll 确实是可达性的重要变量, 但机制不是"躲奇异"** ——
    正确的说法是"roll 决定机械臂用哪一组构型去够同一个拍面朝向, 有些 roll 位
    根本解不到该朝向"。

    实测增益(150 点 × 3 法向, 门控 q[6], 滑轨 ±0.3): 不搜 roll 75.1% → 搜 12 档 88.0%。
    """
    order = [roll_pref] + [math.radians(d) for d in roll_grid_deg
                           if abs(math.radians(d) - roll_pref) > 1e-9]
    if max_rolls is not None:
        order = order[:max_rolls]
    fallback = None
    for rd in order:
        orn = normal_to_quat(normal, (0.0, 0.0, 1.0), roll=rd)
        ok, d = try_reach(cid, body, idx, lo, hi, face, base_y0, p_target,
                          orn, seeds, fwd_nominal, margin_min=margin_min)
        if ok:
            return True, d, rd
        if fallback is None:
            fallback = (d, rd)
    return False, fallback[0], fallback[1]


# ----------------------------------------------------------------------
# --envelope
# ----------------------------------------------------------------------
def sample_points(n, grid, rng):
    if grid:
        ys = np.arange(HIT_LO[1], HIT_HI[1] + 1e-9, 0.05)
        zs = np.arange(HIT_LO[2], HIT_HI[2] + 1e-9, 0.05)
        xs = np.arange(HIT_LO[0], HIT_HI[0] + 1e-9, 0.2)
        g = np.stack(np.meshgrid(xs, ys, zs, indexing='ij'), axis=-1)
        return g.reshape(-1, 3)
    return rng.uniform(HIT_LO, HIT_HI, size=(n, 3))


def run_envelope(cid, body, idx, lo, hi, face, red, base_y0, args):
    rng = np.random.default_rng(args.seed)
    pts = sample_points(args.n, args.grid, rng)
    normals = [np.array(nm, dtype=float) /
               np.linalg.norm(nm) for nm in args.normals]
    print(f'scan points = {len(pts)}  normals = {len(normals)}  '
          f'({"grid" if args.grid else "random"})')
    seeds = make_seed_bank(lo, hi, args.seeds, args.seed)
    print(f'IK 种子库 = {len(seeds)} 个(零位 + 确定性撒点, 避开腕奇异)')

    out = []
    t0 = time.perf_counter()
    for ni, nm in enumerate(normals):
        # --- 旧路径: 现役生产的忠实复刻 ---
        # 内置 IK 按全身 8 轴解, 目标 red_rubber_link, 姿态走红胶皮口径。
        orn_old = red_rubber_orientation(nm)
        res_old = np.zeros(len(pts))
        for k, pt in enumerate(pts):
            sol = p.calculateInverseKinematics(
                body, red, list(pt), targetOrientation=list(orn_old),
                lowerLimits=lo.tolist(), upperLimits=hi.tolist(),
                jointRanges=(hi - lo).tolist(), restPoses=[0.0] * 8,
                maxNumIterations=100, physicsClientId=cid)
            q8 = np.asarray(sol, dtype=float)[:8]
            pr, _ = fk_link(cid, body, idx, red, q8)
            res_old[k] = float(np.linalg.norm(pr - pt))
            if args.progress and k % max(1, len(pts) // 20) == 0:
                print(f'\r  [old] n={ni + 1}/{len(normals)} '
                      f'{k}/{len(pts)}', end='', flush=True)

        # --- 新路径: 滑轨搜索 + roll 搜索 + 6 轴 DLS, 目标 face_link(拍面中心) ---
        # 与旧路径不是同姿态的严格对比: 新路径允许在 roll 上搜(旧路径的 roll 由
        # 最小旋转定死)。这是有意的 —— roll 恰恰是旧口径损失可达性的地方。
        ok_new = np.zeros(len(pts), dtype=bool)
        res_new = np.zeros(len(pts))
        n_rail_clip = 0
        for k, pt in enumerate(pts):
            ok, diag, _roll = try_reach_with_roll(
                cid, body, idx, lo, hi, face, base_y0, pt, nm, seeds,
                args.fwd_nominal)
            ok_new[k] = ok
            res_new[k] = diag['pos_res']
            if not ok and abs(diag['rail'][0]) >= 0.999:
                n_rail_clip += 1
            if args.progress and k % max(1, len(pts) // 20) == 0:
                print(f'\r  [new] n={ni + 1}/{len(normals)} '
                      f'{k}/{len(pts)}', end='', flush=True)
        if args.progress:
            print('\r' + ' ' * 60 + '\r', end='', flush=True)

        out.append({'pts': pts, 'res_old': res_old, 'ok_new': ok_new,
                    'res_new': res_new, 'n_rail_clipped': n_rail_clip})
        old_ok = res_old <= POS_TOL
        print(f'normal={np.round(nm, 3)}  '
              f'old_ok={old_ok.mean() * 100:5.1f}%  '
              f'new_ok={ok_new.mean() * 100:5.1f}%  '
              f'old_res p50/p90={np.percentile(res_old, 50):.3f}/'
              f'{np.percentile(res_old, 90):.3f}m  '
              f'滑轨贴上限={n_rail_clip}')

    print(f'\nscan wall-clock = {time.perf_counter() - t0:.1f}s')

    # 分档表: 用第一个法向(正前)给出 y/z 两轴的可达剖面
    ok = out[0]['ok_new']
    pts = out[0]['pts']
    print('\n可达率按 y 分档(法向 0,1,0):')
    print('  ' + ' '.join(f'{v:>6.2f}' for v in
                          np.arange(HIT_LO[1], HIT_HI[1] + 1e-9, 0.13)))
    edges = np.arange(HIT_LO[1], HIT_HI[1] + 1e-9, 0.13)
    if len(edges) < 2:
        edges = np.linspace(HIT_LO[1], HIT_HI[1], 5)
    row = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (pts[:, 1] >= a) & (pts[:, 1] < b)
        row.append(ok[m].mean() if m.any() else float('nan'))
    print('  ' + ' '.join(f'{v:>6.2f}' for v in row))
    print('可达率按 z 分档(法向 0,1,0):')
    zedges = np.linspace(HIT_LO[2], HIT_HI[2], 7)
    row = []
    for a, b in zip(zedges[:-1], zedges[1:]):
        m = (pts[:, 2] >= a) & (pts[:, 2] < b)
        row.append(ok[m].mean() if m.any() else float('nan'))
    print('  ' + ' '.join(f'{v:>6.2f}' for v in row) +
          '   z 分档 ' + ' '.join(f'{v:.2f}' for v in zedges))

    if ok.any():
        rp = pts[ok]
        print(f'\n实测可达子盒(全体法向取交):')
        for ni in range(1, len(normals)):
            o2 = out[ni]['ok_new']
            if not o2.any():
                continue
            rp = np.vstack([rp, pts[o2]])
        lo_b = np.percentile(rp, 1, axis=0)
        hi_b = np.percentile(rp, 99, axis=0)
        print(f'  x [{lo_b[0]:+.3f},{hi_b[0]:+.3f}]  '
              f'y [{lo_b[1]:+.3f},{hi_b[1]:+.3f}]  '
              f'z [{lo_b[2]:+.3f},{hi_b[2]:+.3f}]   (1/99 分位)')

    os.makedirs(os.path.join(ROOT, 'data'), exist_ok=True)
    np.savez(os.path.join(ROOT, 'data', 'hit_kin_envelope.npz'),
             normals=np.array(normals),
             **{f'pts{i}': out[i]['pts'] for i in range(len(normals))},
             **{f'ok{i}': out[i]['ok_new'] for i in range(len(normals))},
             **{f'res_old{i}': out[i]['res_old'] for i in range(len(normals))})
    print(f'\n写出 data/hit_kin_envelope.npz')


# ----------------------------------------------------------------------
# --ready
# ----------------------------------------------------------------------
def run_ready(cid, body, idx, lo, hi, face, base_y0, args):
    from src.config import TABLE_GEOMETRY
    rng = np.random.default_rng(args.seed)
    lo6, hi6 = lo[list(ARM)], hi[list(ARM)]

    # 候选生成: 零位作参照 + 用 IK 解出的"拍面朝前的准备姿态"。
    # 纯随机撒关节去撞"位置在带内 且 拍面朝前"的六维联合约束命中率极低
    # (实测 4/8002), 所以改成: 给定想要的拍心位置与朝前法向, 直接反解。
    seeds = make_seed_bank(lo, hi, 6, args.seed)
    cands = [(np.zeros(6), np.zeros(2))]      # (q6, rail2): 评估时滑轨必须还原
    n_ik_ok = 0
    for y in np.arange(-2.20, -1.44, 0.08):
        for z in np.arange(0.98, 1.80, 0.08):
            for x in (-0.10, 0.0, 0.10):
                for tilt_deg in (0.0, 10.0, 20.0):
                    t = math.radians(tilt_deg)
                    nm = np.array([0.0, math.cos(t), math.sin(t)])
                    pt = np.array([x, y, z])
                    ok, d, _roll = try_reach_with_roll(
                        cid, body, idx, lo, hi, face, base_y0, pt, nm,
                        seeds, args.fwd_nominal)
                    if ok:
                        cands.append((d['q6'], d['rail']))
                        n_ik_ok += 1
    if args.ready_samples:      # 可选: 再掺一份随机撒点做兜底
        rand_span = hi6 - lo6
        cands.extend([(lo6 + rng.uniform(0.1, 0.9, 6) * rand_span, np.zeros(2))
                      for _ in range(args.ready_samples)])
    print(f'\n候选 {len(cands)} 个(其中 IK 解出 {n_ik_ok} 个)')

    span = hi6 - lo6
    rows = []
    for q6, rail2 in cands:
        q8 = np.concatenate([rail2, q6])
        pc, qw, _ = fk_pose(cid, body, idx, face, q8)
        # 拍面法向 = face_link 局部 +z(步 0 实测; 红胶皮贴在 +z 侧, 与生产
        # calculate_orientation_from_normal 的口径一致)。零位下它指向世界 +x。
        nrm = _rot(qw, [0.0, 0.0, 1.0])
        ang_fwd = math.degrees(math.acos(float(np.clip(nrm[1], -1, 1))))
        sing = wrist_margin(q8)
        # 关节裕度: 距上下限的归一化最小距离
        jm = float(np.min(np.minimum(q6 - lo6, hi6 - q6) / span))
        # 与球台/网的净空(拍心到台面矩形与网平面的最小距离)
        dx = max(abs(pc[0]) - TABLE_GEOMETRY.width / 2, 0.0)
        dy = max(abs(pc[1]) - TABLE_GEOMETRY.length / 2, 0.0)
        dz = pc[2] - TABLE_GEOMETRY.height
        clear_tab = math.sqrt(dx * dx + dy * dy + dz * dz) if (
            dx or dy or dz > 0) else abs(dz)
        rows.append({'q6': q6.copy(), 'pc': pc, 'nrm': nrm,
                     'ang_fwd': ang_fwd, 'sing_deg': math.degrees(sing),
                     'joint_margin': jm, 'clear_table': float(clear_tab),
                     'dist_base_xy': float(np.hypot(
                         pc[0], pc[1] - (BASE_Y + base_y0)))})

    print(f'\n候选 {len(rows)} 个。零位参照:')
    r0 = rows[0]
    print(f'  拍心={np.round(r0["pc"], 4)}  法向={np.round(r0["nrm"], 3)} '
          f'(朝前偏 {r0["ang_fwd"]:.1f}°)  奇异裕度={r0["sing_deg"]:.1f}°  '
          f'关节裕度={r0["joint_margin"]:.3f}  台面净空={r0["clear_table"]:.3f}m')

    # 筛: 位置带 + 法向朝前 + 奇异裕度 + 关节裕度
    def _why(r):
        bad = []
        if not (abs(r['pc'][0]) <= READY_X_ABS
                and READY_Y[0] <= r['pc'][1] <= READY_Y[1]
                and READY_Z[0] <= r['pc'][2] <= READY_Z[1]):
            bad.append('位置带')
        if r['ang_fwd'] > READY_FWD_DEG:
            bad.append('朝前角')
        if r['sing_deg'] < READY_SING_DEG:
            bad.append('奇异裕度')
        if r['joint_margin'] < READY_JM:
            bad.append('关节裕度')
        if r['clear_table'] < READY_CLEAR:
            bad.append('台面净空')
        return bad

    reason_counts = {}
    for r in rows:
        for b in _why(r):
            reason_counts[b] = reason_counts.get(b, 0) + 1
    sel = [r for r in rows if not _why(r)]
    print(f'\n过筛(x≤{READY_X_ABS}/y∈{READY_Y}/z∈{READY_Z}/朝前≤{READY_FWD_DEG}°/'
          f'奇异≥{READY_SING_DEG}°/关节裕度≥{READY_JM}/净空≥{READY_CLEAR}): '
          f'{len(sel)}/{len(rows)}')
    if reason_counts:
        print('  各滤条否决数(一个候选可中多条): ' +
              '  '.join(f'{k}={v}' for k, v in
                        sorted(reason_counts.items(), key=lambda kv: -kv[1])))
    # 无论是否过筛, 都把取舍面打出来 —— 阈值是人为的, 裕度分布才是事实
    pool = [r for r in rows if r['joint_margin'] > 0 and r['sing_deg'] >= 25.0]
    pool.sort(key=lambda r: -r['joint_margin'])
    print(f'\n按关节裕度排序前 6(仅要求非零裕度且奇异≥25°), '
          f'共 {len(pool)} 个候选可用:')
    for r in pool[:6]:
        print(f'  q6={np.round(r["q6"], 3)}  拍心={np.round(r["pc"], 3)} '
              f'朝前={r["ang_fwd"]:5.1f}° 奇异={r["sing_deg"]:5.1f}° '
              f'关节裕度={r["joint_margin"]:.3f} 净空={r["clear_table"]:.3f} '
              f'臂展={r["dist_base_xy"]:.3f}')
    if not pool:
        print('  (无)')
        return
    sel = pool if not sel else sel
    sel.sort(key=lambda r: abs(r['dist_base_xy'] - args.fwd_nominal))
    print('  按"拍心离基座水平距离最接近 fwd_nominal"排序, 前 5:')
    for r in sel[:5]:
        print(f'    q6={np.round(r["q6"], 3)}  拍心={np.round(r["pc"], 3)} '
              f'朝前={r["ang_fwd"]:5.1f}° 奇异={r["sing_deg"]:5.1f}° '
              f'关节裕度={r["joint_margin"]:.2f} 净空={r["clear_table"]:.3f} '
              f'臂展={r["dist_base_xy"]:.3f}')
    os.makedirs(os.path.join(ROOT, 'data'), exist_ok=True)
    np.savez(os.path.join(ROOT, 'data', 'hit_kin_ready.npz'),
             q6=np.array([r['q6'] for r in sel]),
             pc=np.array([r['pc'] for r in sel]),
             ang_fwd=np.array([r['ang_fwd'] for r in sel]),
             sing=np.array([r['sing_deg'] for r in sel]),
             jm=np.array([r['joint_margin'] for r in sel]))
    print('  写出 data/hit_kin_ready.npz')


# ----------------------------------------------------------------------
# --jac-check
# ----------------------------------------------------------------------
def run_jac_check(cid, body, idx, lo, hi, face, base_y0, args):
    rng = np.random.default_rng(0)
    print('解析 J(p.calculateJacobian) vs 数值 J:')
    worst = 0.0
    for _ in range(5):
        q8 = np.concatenate([np.zeros(2),
                             np.zeros(6) + rng.uniform(-0.5, 0.5, 6)])
        Ja = analytic_jac6(cid, body, idx, face, q8)
        Jn = numeric_jac6(cid, body, idx, face, q8)
        e = float(np.max(np.abs(Ja - Jn)))
        worst = max(worst, e)
        print(f'  max|Ja-Jn| = {e:.3e}  |Ja|max={np.abs(Ja).max():.2f} '
              f'|Jn|max={np.abs(Jn).max():.2f}')
    print(f'  最差 {worst:.3e} —— ' +
          ('一致, 可用解析 J' if worst < 1e-3 else
           '不一致! 退回数值 J 或核对 objPositions 的关节顺序'))
    p_cur, orn, pcom = fk_pose(cid, body, idx, face, np.zeros(8))
    print(f'\nface_link: link 帧={np.round(p_cur, 5)}  CoM 帧={np.round(pcom, 5)}  '
          f'差={np.linalg.norm(p_cur - pcom):.5f}m')
    print(f'  局部轴走向: +x={np.round(_rot(orn, [1, 0, 0]), 3)} '
          f'+y={np.round(_rot(orn, [0, 1, 0]), 3)} '
          f'+z={np.round(_rot(orn, [0, 0, 1]), 3)}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--envelope', action='store_true')
    ap.add_argument('--ready', action='store_true')
    ap.add_argument('--jac-check', action='store_true')
    ap.add_argument('--grid', action='store_true',
                    help='envelope 用全网格(默认随机采样)')
    ap.add_argument('--n', type=int, default=2000)
    ap.add_argument('--ready-samples', type=int, default=0,
                    help='--ready 额外掺入的随机撒点个数(默认 0: 走 IK 反解)')
    ap.add_argument('--seeds', type=int, default=8,
                    help='IK 多种子库大小(envelope 下每点失败才换种子)')
    ap.add_argument('--fwd-nominal', type=float, default=0.55,
                    help='滑轨规则里拍心与臂基座的水平前伸名义量(m)')
    ap.add_argument('--normals', type=lambda s: [float(x) for x in s.split(',')],
                    default=None, help='envelope 用单个法向, 如 0,0.866,0.5')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--progress', action='store_true')
    args = ap.parse_args()

    if not (args.envelope or args.ready or args.jac_check):
        ap.error('至少选一个: --envelope / --ready / --jac-check')
    if args.normals:
        v = args.normals
        args.normals = [v]
    else:
        args.normals = DEFAULT_NORMALS

    cid, body, idx, lo, hi, face, base_y0, red = setup()
    print(f'URDF = {os.path.relpath(URDF, ROOT)}')
    print(f'滑轨零位时臂基座 y 偏移(实测) = {base_y0:.4f} m')
    try:
        if args.jac_check:
            run_jac_check(cid, body, idx, lo, hi, face, base_y0, args)
        if args.envelope:
            run_envelope(cid, body, idx, lo, hi, face, red, base_y0, args)
        if args.ready:
            run_ready(cid, body, idx, lo, hi, face, base_y0, args)
    finally:
        p.disconnect(cid)


if __name__ == '__main__':
    main()
