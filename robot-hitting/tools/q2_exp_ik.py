"""Q2 报告 §5.3 逆解控制实验(数据): 笛卡尔直线/圆弧轨迹 + 边界退化。

管线(与报告 §4.3 一致): 笛卡尔目标(拍面=face_link 中心, 位置)→ IK 求解
(自实现 6-DOF DLS, 种子=上一解, 迭代上限 25 / 残差门槛 1e-4)→ 关节角序列
(10Hz 路点, 五次多项式插值到 240Hz)→ 位置控制层(手动 PD+ID 前馈, 增益取 pos_matrix)。
滑轨保持 INIT(原生 PD)。场景=仅机器人。
输出: data/q2/ik_{line,arc,edge}.npz(含 ik_solve_ms 单次逆解耗时) + 指标打印。
"""
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import pybullet as p
URDF = os.path.join(ROOT, 'src/v2/assets/combined_robot_paddle/urdf/combined_robot_paddle.urdf')
OUT = os.path.join(ROOT, 'data', 'q2')
DT = 1.0 / 1000.0
WP_HZ = 10.0                      # IK 路点解算率
INIT = np.array([0.389, -0.295, -1.225, 1.092, -0.139, 0.211, -0.877, -0.220])
JT_NAMES = ['y_slide_joint', 'x_slide_joint', 'joint2', 'joint3', 'joint4',
            'joint5', 'joint6', 'joint7']
ARM = [2, 3, 4, 5, 6, 7]


def setup():
    cid = p.connect(p.DIRECT)
    p.setGravity(0, 0, -9.81, physicsClientId=cid)
    p.setTimeStep(DT, physicsClientId=cid)
    body = p.loadURDF(URDF, basePosition=[0, -2.5, 0], useFixedBase=True,
                      physicsClientId=cid)
    names = {p.getJointInfo(body, i, physicsClientId=cid)[1].decode(): i
             for i in range(p.getNumJoints(body, physicsClientId=cid))}
    idx = np.array([names[n] for n in JT_NAMES])
    lo = np.array([p.getJointInfo(body, i, physicsClientId=cid)[8] for i in idx])
    hi = np.array([p.getJointInfo(body, i, physicsClientId=cid)[9] for i in idx])
    eff = np.array([p.getJointInfo(body, i, physicsClientId=cid)[10] for i in idx],
                   dtype=float)
    lm = {p.getJointInfo(body, i, physicsClientId=cid)[12].decode().lower(): i
          for i in range(p.getNumJoints(body, physicsClientId=cid))}
    ee = lm['face_link']
    p.setJointMotorControlArray(body, idx.tolist(), p.VELOCITY_CONTROL,
                                targetVelocities=[0.0] * 8, forces=[0.0] * 8,
                                physicsClientId=cid)
    # 整定增益(pos_matrix: (name, mode, ku, Kp, Kd, ovs, ts) 7 列)
    m = np.load(os.path.join(OUT, 'pos_matrix.npz'), allow_pickle=True)
    tab = list(m['names'])
    kp = np.array([tab[i][3] for i in range(8)])
    kd = np.array([tab[i][4] for i in range(8)])
    return cid, body, idx, lo, hi, eff, ee, kp, kd


def to_init(cid, body, idx):
    for i, j in enumerate(idx):
        p.resetJointState(body, int(j), float(INIT[i]), 0.0, physicsClientId=cid)


def qv(cid, body, idx):
    st = p.getJointStates(body, idx.tolist(), physicsClientId=cid)
    return np.array([s[0] for s in st]), np.array([s[1] for s in st])


def fk(cid, body, ee):
    return np.array(p.getLinkState(body, ee, physicsClientId=cid)[0])


def id_tau(cid, body, q, v):
    return np.asarray(p.calculateInverseDynamics(
        body, q.tolist(), v.tolist(), [0.0] * len(q), physicsClientId=cid), dtype=float)


def fifth(u):
    return 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5


def solve_ik(cid, body, idx, ee, target, seed_q6):
    """6 自由度臂 DLS 数值 IK(滑轨固定于 INIT)—— 与报告 §3.5 公式一致。

    pybullet 内置 calculateInverseKinematics 按全身 8 DOF(含滑轨)求解, 与
    "滑轨固定、仅臂跟踪"的管线语义不符, 故自实现。J 为数值雅可比(6×3 分量)。
    λ=0.01 阻尼最小二乘; 迭代 25 次或残差 <1e-4。
    """
    q6 = np.asarray(seed_q6, dtype=float).copy()

    def fk_at(q6):
        for i, j in enumerate(idx):
            pos = INIT[i] if i in (0, 1) else q6[i - 2]
            p.resetJointState(body, int(j), float(pos), 0.0, physicsClientId=cid)
        return np.array(p.getLinkState(body, ee, physicsClientId=cid)[0])

    for _ in range(25):
        p_cur = fk_at(q6)
        e = target - p_cur
        if np.linalg.norm(e) < 1e-4:
            break
        J = np.zeros((3, 6))
        for k in range(6):
            q6[k] += 1e-4
            J[:, k] = (fk_at(q6) - p_cur) / 1e-4
            q6[k] -= 1e-4
        q6 = q6 + (J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(3)) @ e)
    return q6, p_cur


def run_ik(cid, body, idx, lo, hi, eff, ee, kp, kd, path, dur, builtin=False):
    """路径跟踪: 路点 10Hz IK 求解(种子连续), 段间五次插值, 位置层执行。

    位置层与 §5.1 臂实验相同: 外环 PD 速度指令 + 重力补偿(vc 马达 + ID 力矩叠加),
    dt=1ms; 滑轨原生 PD 保持 INIT。
    """
    arm_idx = np.array(ARM)
    n = int(dur / DT)
    wp_t, wp_q, wp_p = [], [], []
    solve_ms = []                      # 每次路点逆解的 wall-clock 耗时(ms)
    rec = {'t': np.arange(n) * DT, 'q': np.zeros((n, 8)), 'qd': np.zeros((n, 8)),
           'p': np.zeros((n, 3)), 'pt': np.zeros((n, 3))}
    to_init(cid, body, idx)
    seed = INIT[arm_idx].copy()          # 6 长(臂), 滑轨固定 INIT
    for k in range(n):
        t = k * DT
        # 路点边界: 求解当前目标(含轨迹终点之后的保持段), 从上一解出发
        if k % int(1.0 / WP_HZ / DT) == 0:
            pt = path(min(t, dur))
            t_sol = time.perf_counter()
            if builtin:
                sol = p.calculateInverseKinematics(
                    body, ee, pt.tolist(),
                    lowerLimits=lo.tolist(), upperLimits=hi.tolist(),
                    jointRanges=(hi - lo).tolist(), restPoses=INIT.tolist(),
                    maxNumIterations=100, physicsClientId=cid)
                sol6 = np.asarray(sol, dtype=float)[:8][ARM]
            else:
                sol6, _ = solve_ik(cid, body, idx, ee, pt, seed)
            solve_ms.append((time.perf_counter() - t_sol) * 1e3)
            seed = sol6.copy()
            wp_t.append(t); wp_q.append(sol6); wp_p.append(pt)
        # 段内五次插值(上一路点 → 当前路点)
        if len(wp_t) >= 2:
            u = (t - wp_t[-2]) / (wp_t[-1] - wp_t[-2] + 1e-12)
            qd6 = wp_q[-2] + (wp_q[-1] - wp_q[-2]) * fifth(np.clip(u, 0, 1))
        else:
            qd6 = seed.copy()
        qd = INIT.copy()
        qd[arm_idx] = qd6
        q, v = qv(cid, body, idx)
        # 臂: 外环 PD → vc 马达 + ID 力矩叠加(与 §5.1 相同)
        qdar = qd6
        v_cmd = kp[arm_idx] * (qdar - q[arm_idx]) + kd[arm_idx] * (0.0 - v[arm_idx])
        p.setJointMotorControlArray(body, idx[arm_idx].tolist(), p.VELOCITY_CONTROL,
                                    targetVelocities=np.clip(v_cmd, -1e9, 1e9).tolist(),
                                    forces=eff[arm_idx].tolist(), physicsClientId=cid)
        tau = np.asarray(p.calculateInverseDynamics(
            body, q.tolist(), v.tolist(), [0.0] * 8, physicsClientId=cid), dtype=float)
        tau = np.clip(tau[arm_idx], -eff[arm_idx], eff[arm_idx])
        p.setJointMotorControlArray(body, idx[arm_idx].tolist(), p.TORQUE_CONTROL,
                                    forces=tau.tolist(), physicsClientId=cid)
        # 滑轨: 原生 PD 保持 INIT
        p.setJointMotorControlArray(body, idx[[0, 1]].tolist(), p.POSITION_CONTROL,
                                    targetPositions=qd[[0, 1]].tolist(),
                                    positionGains=kp[[0, 1]].tolist(),
                                    velocityGains=kd[[0, 1]].tolist(),
                                    forces=eff[[0, 1]].tolist(), physicsClientId=cid)
        p.stepSimulation(physicsClientId=cid)
        rec['q'][k], _ = qv(cid, body, idx)
        rec['qd'][k] = qd
        rec['p'][k] = fk(cid, body, ee)
        rec['pt'][k] = path(min(t, dur))
    rec['wp_t'] = np.array(wp_t); rec['wp_q'] = np.array(wp_q); rec['wp_p'] = np.array(wp_p)
    rec['ik_solve_ms'] = np.array(solve_ms)
    return rec


def solve_timing(rec, name):
    sm = rec['ik_solve_ms']
    print(f'ik solve ms ({name}): mean {sm.mean():.2f} max {sm.max():.2f} n={len(sm)}')
    print(np.round(sm, 2))


def metrics(rec, t0, t1, name):
    m0, m1 = int(t0 / DT), int(t1 / DT)
    e = rec['p'][m0:m1] - rec['pt'][m0:m1]
    rms = np.sqrt(np.mean(e ** 2, axis=0)); mx = np.max(np.abs(e), axis=0)
    print(f'{name}: XYZ rms={np.round(rms, 4)} max={np.round(mx, 4)} m')
    return rms, mx


def main():
    cid, body, idx, lo, hi, eff, ee, kp, kd = setup()
    to_init(cid, body, idx)
    P0 = fk(cid, body, ee)
    print(f'P0 (face center at INIT) = {np.round(P0, 4)}')

    # ---- 可达方向选择: 扫描 ±x/±y/±z, 取最先可达的作为直线/边界方向 ----
    def reachability(dirs, d_try=0.22):
        seed = INIT[ARM].copy()
        out, res = [], []
        for dl in dirs:
            target = P0 + d_try * dl
            sol6, p_cur = solve_ik(cid, body, idx, ee, target, seed)
            r = float(np.linalg.norm(target - p_cur))
            out.append(r < 0.01)
            res.append(r)
        return out, np.array(res)

    dirs = [np.array(d, dtype=float) for d in
            [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]]
    ok, residuals = reachability(dirs)
    print('reachability @0.22m residuals(m):', np.round(residuals, 5))
    np.savez(os.path.join(OUT, 'ik_reach.npz'), dirs=np.array(dirs),
             residuals=residuals, d_try=0.22)
    if not any(ok):
        raise RuntimeError('无可达直线方向')
    dvec = dirs[ok.index(True)]

    # ---- 直线: 首选可达方向 0.25 m, 2.0 s 五次轨迹 + 0.5 s 保持 ----
    d = 0.25
    def path_line(t):
        u = np.clip(t / 2.0, 0, 1)
        return P0 + d * fifth(u) * dvec
    rec = run_ik(cid, body, idx, lo, hi, eff, ee, kp, kd, path_line, 2.5)
    metrics(rec, 0.5, 2.2, f'straight-line track (dir {dvec})')
    solve_timing(rec, 'line')
    np.savez(os.path.join(OUT, 'ik_line.npz'), t=rec['t'], q=rec['q'], qd=rec['qd'],
             p=rec['p'], pt=rec['pt'], p0=P0, dvec=dvec, wp_t=rec['wp_t'], wp_q=rec['wp_q'],
             ik_solve_ms=rec['ik_solve_ms'])

    # ---- 内置 IK 对照: 全身 8 DOF 求解, 滑轨仍锁定 → 误差=被忽略的滑轨分量 ----
    rec_b = run_ik(cid, body, idx, lo, hi, eff, ee, kp, kd, path_line, 2.5,
                   builtin=True)
    metrics(rec_b, 0.5, 2.2, 'builtin-ik straight-line track')
    solve_timing(rec_b, 'builtin-line')
    np.savez(os.path.join(OUT, 'ik_builtin.npz'), t=rec_b['t'], q=rec_b['q'],
             qd=rec_b['qd'], p=rec_b['p'], pt=rec_b['pt'], p0=P0, dvec=dvec,
             ik_solve_ms=rec_b['ik_solve_ms'])

    # ---- 圆弧: y-z 平面 60°, r=0.15, 2.0 s + 0.5 s 保持 ----
    r = 0.15
    C = P0 + np.array([0.0, 0.0, -r])
    th0 = np.pi / 2
    def path_arc(t):
        u = np.clip(t / 2.0, 0, 1)
        th = th0 + (np.pi / 3.0) * fifth(u)
        return C + r * np.array([0.0, np.cos(th), np.sin(th)])
    rec = run_ik(cid, body, idx, lo, hi, eff, ee, kp, kd, path_arc, 2.5)
    metrics(rec, 0.5, 2.2, 'arc track')
    solve_timing(rec, 'arc')
    np.savez(os.path.join(OUT, 'ik_arc.npz'), t=rec['t'], q=rec['q'], qd=rec['qd'],
             p=rec['p'], pt=rec['pt'], p0=P0, wp_t=rec['wp_t'], wp_q=rec['wp_q'],
             ik_solve_ms=rec['ik_solve_ms'])

    # ---- 边界退化: 沿首选可达方向加长(先扫可达域, 取 d_max+0.1 用不可达尾段) ----
    best_d = 0.0
    seed = INIT[ARM].copy()
    for dd in np.linspace(0.2, 0.9, 20):
        target = P0 + dd * dvec
        sol6, p_cur = solve_ik(cid, body, idx, ee, target, seed)
        seed = sol6.copy()
        if np.linalg.norm(target - p_cur) < 0.01:
            best_d = dd
    to_init(cid, body, idx)
    print(f'reachable along {dvec} up to d={best_d:.3f} m')
    d_edge = best_d + 0.10
    def path_edge(t):
        u = np.clip(t / 2.0, 0, 1)
        return P0 + d_edge * fifth(u) * dvec
    rec = run_ik(cid, body, idx, lo, hi, eff, ee, kp, kd, path_edge, 2.5)
    m0, m1 = int(0.5 / DT), int(2.2 / DT)
    e = rec['p'][m0:m1] - rec['pt'][m0:m1]
    errmag = np.linalg.norm(e, axis=1)
    tcross = rec['t'][m0 + int(np.argmax(errmag > 0.01))] if np.any(errmag > 0.01) else None
    print(f'edge track: max err={np.max(errmag):.4f} m; first>1cm at t={tcross}')
    solve_timing(rec, 'edge')
    np.savez(os.path.join(OUT, 'ik_edge.npz'), t=rec['t'], q=rec['q'], qd=rec['qd'],
             p=rec['p'], pt=rec['pt'], p0=P0, d_edge=d_edge, best_d=best_d,
             wp_t=rec['wp_t'], wp_q=rec['wp_q'], ik_solve_ms=rec['ik_solve_ms'])
    print('DONE ik experiments')


if __name__ == '__main__':
    main()
