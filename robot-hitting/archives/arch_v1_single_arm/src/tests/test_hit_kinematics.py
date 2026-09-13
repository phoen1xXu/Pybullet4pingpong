"""击球运动学层回归测试(计划步 1)。

覆盖计划 §8 测试清单里的 1 / 2 / 3 / 4 / 5:
  1 shapes_and_frames      目标序列形状/坐标系/关节限位; 三关键位姿 FK 达标
  2 contact_velocity       (步 2) v_plan 兑现 v_scale·v_cmd; 挥拍段加速撞向球
  3 velocity_clip          (步 2) 过快指令报 v_clipped 且等比降速; pre/post 不越限位
  4 branch_continuity      分支连续(无肘翻转)、全程轴速不超限、奇异裕度达标
  5 roll_determinism       同输入逐位可复现; roll 不改变法向; 镜像与 B 侧互镜像
另加两条独立校验(不在计划清单里, 见文件末段):
  jac_vs_fd                解析 J 与纯 FK 差分 J 在**实际解算落点**上逐元素一致
  quat_short_arc           姿态误差走短弧(q 与 −q 同旋, 不取短弧会让那一步反向)

沿用 test_fidelity_controller 的小世界模式(自建 DIRECT 客户端, 不依赖任何 env)。

运行: archives 根下 `../../.venv311/Scripts/python.exe -m pytest src/tests/test_hit_kinematics.py -q`
"""
import math
import os
import sys

import numpy as np
import pybullet as p
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.hit_kinematics import (ARM_COLS, JT_NAMES, HitKinematicsLayer,  # noqa: E402
                                quat_delta_rotvec)

URDF = os.path.join(ROOT, 'urdf', 'combined_robot_paddle', 'urdf',
                    'combined_robot_paddle.urdf')
BASE_Y = -2.5

# 用户 2026-09-12 在滑条上试出的姿态(user1), 兼作接近段的起点
Q_START = np.array([0.3789, 0.0211, 0.0000, 0.8830, -0.0670, 0.0000,
                    0.5186, 1.5432])
# user2(决议 10 的另一个准备姿态) —— 门控回归用的区段只在它上面暴露
Q_USER2 = np.array([0.5474, 0.0000, -1.2253, 1.3856, -0.4014, 0.0000,
                    -0.6967, 0.0000])
# 一个动作盒内的典型击球意图(局部系)
HIT = np.array([0.0, -1.20, 1.05])
NORMAL = np.array([0.0, 1.0, 0.2]) / np.linalg.norm([0.0, 1.0, 0.2])
V_SLOW = np.array([0.0, 1.0, 0.3])       # 轴能力内, v_scale 应为 1
CONTACT_STEP = 80

# 差分 J 校验扫的三个法向(同探针 DEFAULT_NORMALS)
NORMALS3 = [np.array(v, float) / np.linalg.norm(v) for v in
            [(0.0, 1.0, 0.0), (0.0, 0.866, 0.5), (0.0, 0.707, 0.707)]]
FD_EPS = 1e-3          # 与探针 --jac-check 同值(FD 步长取小会被舍入噪声淹没)


def _load_world(with_b=False):
    cid = p.connect(p.DIRECT)
    p.setGravity(0, 0, -9.81, physicsClientId=cid)
    p.setTimeStep(1.0 / 240.0, physicsClientId=cid)
    body = p.loadURDF(URDF, basePosition=[0, BASE_Y, 0], useFixedBase=True,
                      physicsClientId=cid)
    b_body = None
    if with_b:
        orn = p.getQuaternionFromEuler([0, 0, math.pi])
        b_body = p.loadURDF(URDF, basePosition=[0, -BASE_Y, 0],
                            baseOrientation=orn, useFixedBase=True,
                            physicsClientId=cid)
    return cid, body, b_body


def _layer(cid, body):
    return HitKinematicsLayer(body, cid)


def _plan(layer, v=V_SLOW, hit=HIT, normal=NORMAL, contact=CONTACT_STEP):
    return layer.plan_hit(hit, normal, v, Q_START, contact)


# ----------------------------------------------------------------------
# 1) 形状 / 坐标系 / 限位
# ----------------------------------------------------------------------
def test_plan_shapes_and_frames():
    cid, body, _ = _load_world()
    try:
        kin = _layer(cid, body)
        half = kin.HALF_SWING_STEPS
        pl = _plan(kin)
        assert pl.feasible, f"典型意图应可行, 得 {pl.reason}"
        assert pl.targets.shape == (CONTACT_STEP + half, 8), \
            f"目标序列形状 {pl.targets.shape}"
        assert pl.swing_start_index == CONTACT_STEP - half
        assert pl.contact_index == CONTACT_STEP - 1

        # 全列在关节限位内(留浮点余量)
        lo, hi = kin.lo - 1e-9, kin.hi + 1e-9
        assert np.all(pl.targets >= lo) and np.all(pl.targets <= hi), \
            "目标序列越出关节限位"

        # 三关键位姿的 FK 必须落在验收公差内
        for name, q8 in (('q_pre', pl.q_pre), ('q_hit', pl.q_hit),
                         ('q_post', pl.q_post)):
            center, normal_ach, _ = kin.fk_paddle_axes(q8)
            assert kin.singularity_margin(q8) >= kin.SINGULARITY_MIN_RAD, \
                f"{name} 落在腕奇异区"
            assert np.all(np.isfinite(center)) and np.all(np.isfinite(normal_ach))
        # 命中位姿: 位置与法向双达标
        assert pl.pos_residual_m <= kin.POS_TOL_M, \
            f"命中位置残差 {pl.pos_residual_m:.5f} m 超公差"
        assert pl.normal_err_rad <= kin.NORMAL_TOL_RAD, \
            f"命中法向误差 {math.degrees(pl.normal_err_rad):.3f}° 超公差"
        assert np.linalg.norm(pl.normal_achieved - NORMAL) < kin.NORMAL_TOL_RAD
        assert np.linalg.norm(pl.hit_point_achieved - HIT) <= kin.POS_TOL_M

        # 滑轨在挥拍段与收拍段静止(只允许接近段移动)
        rail = pl.targets[:, :2]
        sw0 = pl.swing_start_index
        assert np.allclose(rail[sw0:], rail[sw0]), "滑轨在挥拍/收拍段发生了移动"
        assert np.allclose(rail[sw0], pl.slider_rule)
    finally:
        p.disconnect(physicsClientId=cid)


# ----------------------------------------------------------------------
# 4) 分支连续 / 轴速 / 奇异裕度
# ----------------------------------------------------------------------
def test_branch_continuity():
    cid, body, _ = _load_world()
    try:
        kin = _layer(cid, body)
        dt = kin.sim_time_step
        vmax = np.asarray(kin.profile.max_velocity, dtype=float)
        for v in (V_SLOW, np.array([0.0, 3.0, 1.0])):
            pl = _plan(kin, v=v)
            assert pl.feasible, f"v={v} 应可行, 得 {pl.reason}"

            # 全程逐轴速度不超限(容差 2%)
            dq = np.abs(np.diff(pl.targets, axis=0)) / dt
            assert np.all(dq <= vmax * 1.02), \
                (f"v={v} 轴速越限: 峰值/上限 = "
                 f"{np.round(dq.max(axis=0) / vmax, 3)}")

            # 分支连续: pre/post 相对 hit 的位移必须在一段挥拍时间内做得完,
            # 肘翻转会让这条断言炸(翻转是 2π 量级的跳变)。
            arm_v = vmax[list(ARM_COLS)]
            budget = kin.HALF_SWING_STEPS * dt * arm_v * 1.05
            for name, q in (('q_pre', pl.q_pre), ('q_post', pl.q_post)):
                d = np.abs(q[list(ARM_COLS)] - pl.q_hit[list(ARM_COLS)])
                assert np.all(d <= budget), (
                    f"{name} 相对 q_hit 的位移 {np.round(d, 3)} 超出单段预算 "
                    f"{np.round(budget, 3)} —— 疑似肘翻转")
            assert pl.singularity_margin >= kin.SINGULARITY_MIN_RAD
    finally:
        p.disconnect(physicsClientId=cid)


# ----------------------------------------------------------------------
# 5) roll 的确定性 / 法向保持 / 镜像对称
# ----------------------------------------------------------------------
def test_roll_determinism_and_normal_preserved():
    cid, body, _ = _load_world()
    try:
        kin = _layer(cid, body)
        for deg in (0.0, 30.0, 90.0, 180.0, -120.0):
            orn = kin.normal_to_quat(NORMAL, roll=math.radians(deg))
            # 绕法向自转不得改变法向本身
            n_ach = np.array(p.getMatrixFromQuaternion(
                orn)).reshape(3, 3) @ kin.NORMAL_LOCAL_AXIS
            assert np.linalg.norm(n_ach - NORMAL) < 1e-9, \
                f"roll={deg}° 后法向偏移 {np.linalg.norm(n_ach - NORMAL):.2e}"
        # 同输入逐位可复现
        a, b = _plan(kin), _plan(kin)
        assert np.array_equal(a.targets, b.targets)
        assert a.slider_rule.tolist() == b.slider_rule.tolist()
    finally:
        p.disconnect(physicsClientId=cid)


def test_mirror_symmetry():
    """A/B 两侧: 同一组关节角在 B 上的 FK 拍心/法向 = A 的镜像。

    这是"只需一个标准机位、两侧共用同一份规划"的构造保证 —— B 机位绕 Z 转 180°
    是**旋转不是反射**, 故关节角一一对应。
    """
    cid, body_a, body_b = _load_world(with_b=True)
    try:
        kin = _layer(cid, body_a)
        pl = _plan(kin)
        ca, na, _ = kin.fk_paddle_axes(pl.q_hit)

        nj = p.getNumJoints(body_b, physicsClientId=cid)
        name2j = {p.getJointInfo(body_b, i, physicsClientId=cid)[1].decode(): i
                  for i in range(nj)}
        name2link = {p.getJointInfo(body_b, i, physicsClientId=cid)[12].decode(): i
                     for i in range(nj)}
        idx_b = [name2j[nm] for nm in JT_NAMES]
        for k, j in enumerate(idx_b):
            p.resetJointState(body_b, int(j), float(pl.q_hit[k]), 0.0,
                              physicsClientId=cid)
        st = p.getLinkState(body_b, name2link['face_link'],
                            computeForwardKinematics=1, physicsClientId=cid)
        cb = np.array(st[4])
        rot_b = np.array(p.getMatrixFromQuaternion(st[5])).reshape(3, 3)
        nb = rot_b @ kin.NORMAL_LOCAL_AXIS

        mirror = lambda v: np.array([-v[0], -v[1], v[2]])   # noqa: E731
        assert np.linalg.norm(cb - mirror(ca)) < 1e-6, \
            f"B 拍心 {np.round(cb, 6)} 不等于 A 的镜像 {np.round(mirror(ca), 6)}"
        assert np.linalg.norm(nb - mirror(na)) < 1e-6, \
            f"B 法向 {np.round(nb, 6)} 不等于 A 的镜像 {np.round(mirror(na), 6)}"
    finally:
        p.disconnect(physicsClientId=cid)


# ----------------------------------------------------------------------
# 约定回归: 黑面正向 + q[6] 奇异索引(2026-09-12 用户更正)
# ----------------------------------------------------------------------
def test_black_face_is_positive_and_singularity_joint_is_six():
    cid, body, _ = _load_world()
    try:
        kin = _layer(cid, body)
        # 零位下黑面朝世界 +x 的负向(红面朝 +x) —— 老代码按 +z 读会得到相反符号
        _, n_zero, _ = kin.fk_paddle_axes(np.zeros(8))
        assert n_zero[0] < -0.99, f"零位黑面法向 {np.round(n_zero, 3)} 应为 −x"
        # 奇异轴是 joint6: 置 q[6]=0 时裕度归零, 置 q[5]=0 时不动
        q = np.full(8, 0.4)
        q[6] = 0.0
        assert kin.singularity_margin(q) == pytest.approx(0.0, abs=1e-12)
        q = np.full(8, 0.4)
        q[6] = 0.4
        assert kin.singularity_margin(q) == pytest.approx(0.4, abs=1e-12)
    finally:
        p.disconnect(physicsClientId=cid)


# ----------------------------------------------------------------------
# 独立校验 1: 解析雅可比 vs 有限差分雅可比
# ----------------------------------------------------------------------
def _fd_jac6(kin, q8):
    """臂列的有限差分雅可比 —— 只看 getLinkState 的 FK, 与 p.calculateJacobian 无关。

    正因为独立, 它才算外部参照: 列序挑错、参考点取错、平移与旋转的单位搞混,
    都会在这里显出偏差。
    """
    p_cur, orn_cur, _ = kin._fk(q8)
    J = np.zeros((6, 6))
    for k, aj in enumerate(ARM_COLS):
        qq = np.array(q8, dtype=float)
        qq[aj] += FD_EPS
        p2, orn2, _ = kin._fk(qq)
        J[:3, k] = (p2 - p_cur) / FD_EPS
        J[3:, k] = quat_delta_rotvec(orn2, orn_cur) / FD_EPS
    return J


def test_analytic_jacobian_matches_finite_difference_at_solve_configs():
    """在层**实际解算落点**上比解析 J 与差分 J。

    探针 `--jac-check` 只在近零位随机位形上比过(那是 3e-4 的由来); 而 J 真正被
    DLS 用的是这些解算落点 —— 跨动作盒、三种法向、各档 roll。两者都测才算覆盖。
    """
    cid, body, _ = _load_world()
    try:
        kin = _layer(cid, body)
        seeds = kin.make_seed_bank()
        rng = np.random.default_rng(7)
        n_ok, worst = 0, 0.0
        for nm in NORMALS3:
            for _ in range(5):
                pt = rng.uniform(kin.ACTION_LOW, kin.ACTION_HIGH)
                ok, cand, _roll = kin.try_reach_with_roll(pt, nm, seeds)
                if not ok:
                    continue
                Ja = kin.forward_velocity_6x6(np.concatenate([cand[1], cand[0]]))
                Jn = _fd_jac6(kin, np.concatenate([cand[1], cand[0]]))
                worst = max(worst, float(np.max(np.abs(Ja - Jn))))
                n_ok += 1
        assert n_ok >= 10, f"可比样本只有 {n_ok} 个, 校验不成立"
        assert worst < 1e-3, (
            f"解析 J 与差分 J 最差逐元素偏差 {worst:.3e} —— 列序/参考点/单位有误")
    finally:
        p.disconnect(physicsClientId=cid)


# ----------------------------------------------------------------------
# 独立校验 2: 姿态误差取短弧(差分 J 的角部与 _ik_arm 共用同一条判据)
# ----------------------------------------------------------------------
# ----------------------------------------------------------------------
# 步 2: 速度标定 —— 接触瞬时拍速必须兑现 v_scale·v_cmd
# ----------------------------------------------------------------------
def test_contact_velocity_matches_command_or_clip():
    """`v_plan` 必须等于 `v_scale·v_cmd`。这是步 2 的核心验收。

    旧实现在指令 1.044 m/s 时只兑现 0.194 m/s, 而 `v_scale` 报 1.0 —— 声称与实测
    脱钩, 且当时没有任何断言看得见它。两个方向都锁: 未钳制时要贴住指令, 钳制时要
    按同一比例等比缩小。
    """
    cid, body, _ = _load_world()
    try:
        kin = _layer(cid, body)
        for v in (V_SLOW, np.array([0.0, 3.0, 1.0]), np.array([0.0, 6.0, 2.0])):
            pl = _plan(kin, v=v)
            assert pl.feasible, f"v={v} 应可行, 得 {pl.reason}"
            cmd = float(np.linalg.norm(v))
            claim = float(pl.v_scale) * cmd
            got = float(np.linalg.norm(pl.v_plan))
            assert abs(got - claim) <= 0.02 * claim + 1e-6, (
                f"v={v}: 声称 {claim:.4f} m/s, 实测 {got:.4f} m/s "
                f"(v_scale={pl.v_scale:.4f}, reason={pl.reason}) —— "
                "端点速度没被剖面兑现")
            if pl.v_scale >= 1.0 - 1e-9:
                assert abs(got - cmd) <= 1e-3, \
                    f"未钳制却未兑现指令: {got:.4f} vs {cmd:.4f}"
    finally:
        p.disconnect(physicsClientId=cid)


def test_swing_accelerates_into_contact_and_prepost_in_limits():
    """挥拍段速度单调不减(加速撞向球), 且 pre/post 不越关节限位。

    旧实现把 swing 规划成"到站停住", 剖面先升后降、接触行落在减速尾端 —— 单调性是
    那个缺陷的直接反面, 比只看单个数值更难被意外绕过。
    """
    cid, body, _ = _load_world()
    try:
        kin = _layer(cid, body)
        pl = _plan(kin, v=np.array([0.0, 3.0, 1.0]))
        assert pl.feasible, pl.reason

        cen = np.array([kin.fk_paddle_axes(q)[0] for q in pl.targets])
        dt = kin.sim_time_step
        sw0, ci = pl.swing_start_index, pl.contact_index
        # 段内相邻位移(用步内位移而非差分速度, 避免跨段混入 follow 的减速)
        step = np.linalg.norm(np.diff(cen[sw0:ci + 1], axis=0), axis=1) / dt
        assert step[-1] == step.max(), \
            f"接触行不是段内最快: 末步 {step[-1]:.4f} vs 峰值 {step.max():.4f}"
        assert np.all(np.diff(step) > -1e-6), \
            f"挥拍段速度非单调不减: {np.round(step, 4)}"

        lo, hi = kin.lo - 1e-9, kin.hi + 1e-9
        for name, q8 in (('q_pre', pl.q_pre), ('q_post', pl.q_post)):
            assert np.all(q8 >= lo) and np.all(q8 <= hi), \
                f"{name} 越出关节限位"

        # 过快指令: 必须报 v_clipped 且 v_scale 落在 (0,1)
        fast = _plan(kin, v=np.array([0.0, 9.0, 4.0]))
        assert fast.feasible and fast.reason == 'v_clipped', \
            f"过快指令应报 v_clipped, 得 {fast.reason}"
        assert 0.0 < fast.v_scale < 1.0, f"v_scale={fast.v_scale}"
    finally:
        p.disconnect(physicsClientId=cid)


def test_quat_delta_takes_short_arc():
    """同一旋转的两种四元数表示必须给出同一个误差向量, 且长度不超过 π。

    不做半球对齐时 rotvec 会变成 −a·(2π−θ): 幅值超过 π 且方向相反, DLS 那一步朝错
    的方向走。修前实测 `_ik_arm` 有 5.1%(71/1400)次迭代落在这上面。
    """
    rng = np.random.default_rng(0)
    for _ in range(200):
        qa = rng.normal(size=4)
        qa /= np.linalg.norm(qa)
        qb = rng.normal(size=4)
        qb /= np.linalg.norm(qb)
        r_pos = quat_delta_rotvec(qa, qb)
        r_neg = quat_delta_rotvec(-qa, qb)
        assert np.allclose(r_pos, r_neg, atol=1e-12), \
            "q 与 −q 是同一旋转, 却得到不同误差"
        assert np.linalg.norm(r_pos) <= math.pi + 1e-12, \
            f"误差向量 {np.linalg.norm(r_pos):.4f} rad 超过 π —— 走了长弧"
        # 姿态相同(含取反表示)时误差必须为零
        assert np.linalg.norm(quat_delta_rotvec(qb, qb)) < 1e-12
        assert np.linalg.norm(quat_delta_rotvec(qb, -qb)) < 1e-12
    # 已知角: 绕 z 转 0.3 rad 的两种表示
    half = 0.15
    q30 = np.array([0.0, 0.0, math.sin(half), math.cos(half)])
    assert np.allclose(quat_delta_rotvec(q30, np.array([0.0, 0.0, 0.0, 1.0])),
                       [0.0, 0.0, 0.3])


# ----------------------------------------------------------------------
# 独立校验 3: 返回值契约 —— `ok=True` 时返回的构型必须**真的过门控**
# ----------------------------------------------------------------------
def test_accepted_candidate_satisfies_gates():
    """`ok=True` 时返回的构型必须真的过门控, 不能是残差最小的那个被拒候选。

    2026-09-13 实测踩到: user2 的 ready 姿态、滑轨钉死、朝向锁死, 目标 = 拍心_ready
    + (0,0,0.32) 时 `try_reach` 报 ok, 而返回构型的 q[6] 裕度只有 **4.55°**, 远低于
    10° 门控。

    根因是两套判据指向不同的候选: `_sol_ok` 只看**当前**候选, 而 `best` 按**残差最小**
    在历次之间更新; 中途出现一个残差更低但没过门控的候选时, `best` 就停在那上面, 而
    函数返回的是 `best`。调用方(`plan_hit` 经 `try_reach_with_roll`)于是拿到一个落在
    奇异区、或姿态误差超容限的构型, 却以为它是合格解。

    这里同时锁两条: 门控(奇异裕度)与验收公差(位置 3 mm / 法向 2°)。
    """
    cid, body, _ = _load_world()
    try:
        kin = _layer(cid, body)
        c0, quat0, _rot = kin._fk(Q_USER2)
        rail0 = np.array([Q_USER2[0], Q_USER2[1]])
        seeds = kin.make_seed_bank()
        n_ok, worst_deg = 0, math.inf
        for dz in np.arange(-0.20, 0.45, 0.01):
            ok, cand = kin.try_reach(c0 + np.array([0.0, 0.0, dz]), quat0,
                                     seeds, rails=[rail0])
            if not ok:
                continue
            q6, rail2, r, ne = cand
            q8 = np.concatenate([rail2, q6])
            sm = kin.singularity_margin(q8)
            worst_deg = min(worst_deg, math.degrees(sm))
            assert sm >= kin.SINGULARITY_MIN_RAD - 1e-12, (
                f'Δz={dz:+.2f}: ok=True 但返回构型的奇异裕度只有 '
                f'{math.degrees(sm):.2f}° (门控 '
                f'{math.degrees(kin.SINGULARITY_MIN_RAD):.1f}°)')
            assert r <= kin.POS_TOL_M, \
                f'Δz={dz:+.2f}: 返回构型位置残差 {r * 1000:.3f} mm 超公差'
            assert ne <= kin.NORMAL_TOL_RAD, (
                f'Δz={dz:+.2f}: 返回构型法向误差 '
                f'{math.degrees(ne):.2f}° 超公差')
            n_ok += 1
        assert n_ok > 0, '该区段应至少有一个可达档, 否则本校验不成立'
    finally:
        p.disconnect(physicsClientId=cid)
