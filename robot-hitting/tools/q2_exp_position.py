"""Q2 报告 §5.1 位置控制实验: 滑轨 Q1 流程整定 + 臂外环整定/阶跃/正弦/保持。

控制器结构(由 q2_diag_* 决定性实验确定):
- 滑轨: 原生 POSITION_CONTROL(Q1 协议; 重力 ⊥ 轴, 无前馈需求)。
- 臂: 位置外环 PD → 速度指令 → GravityCompensatedServo(vc 马达 + ID 力矩叠加,
  src/v2/control.py 真实实现)—— 实测"纯 TORQUE 手动 PD / force=0 禁用马达"下
  pybullet 力矩不生效(v 发散至 ±100), 位置环必须复用 §5.2 的重力补偿伺服。
  → 位置控制 = 速度伺服的外环; 重力前馈内建于伺服。

dt=1ms(V2 环境口径), DIRECT 无 GUI, 场景=仅机器人。输出 data/q2/pos_*.npz + 指标。
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import pybullet as p

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URDF = os.path.join(ROOT, 'src/v2/assets/combined_robot_paddle/urdf/combined_robot_paddle.urdf')
OUT = os.path.join(ROOT, 'data', 'q2')
os.makedirs(OUT, exist_ok=True)

DT = 1.0 / 1000.0        # 实验步长=V2 环境口径(1ms)。实测 1/240s 下组合模型马达
                         # 语义异常(v 报 ±100/能量注入), 故全部实验对齐 1ms。
INIT = np.array([0.389, -0.295, -1.225, 1.092, -0.139, 0.211, -0.877, -0.220])
JT_NAMES = ['y_slide_joint', 'x_slide_joint', 'joint2', 'joint3', 'joint4',
            'joint5', 'joint6', 'joint7']
ARM = np.array([2, 3, 4, 5, 6, 7])
SLIDE = np.array([0, 1])
STEP = 0.3
SLIDE_KP, SLIDE_KD = 0.19, 0.06         # Q1 整定量级增益(1/240s 整定, 联合模型沿用)
HOLD_KP, HOLD_KD = 30.0, 0.0           # 臂保持增益(整定表 Kd 均为 0, 取同构稳定档)
GRID_KP = np.array([4.0, 8.0, 15.0, 30.0])   # 臂外环整定扫描
GRID_KD_F = np.array([0.0, 0.1, 0.25])       # Kd = f·Kp


def load_env():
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
    return cid, body, idx, lo, hi, eff


def reset_to_init(cid, body, idx):
    for i, j in enumerate(idx):
        p.resetJointState(body, int(j), float(INIT[i]), 0.0, physicsClientId=cid)


def get_qv(cid, body, idx):
    st = p.getJointStates(body, idx.tolist(), physicsClientId=cid)
    return np.array([s[0] for s in st]), np.array([s[1] for s in st])


def id_tau(cid, body, q, v):
    return np.asarray(p.calculateInverseDynamics(
        body, q.tolist(), v.tolist(), [0.0] * len(q), physicsClientId=cid), dtype=float)


def make_driver(cid, body, idx, eff, off_j=None):
    """返回 step(q, v, qd, vd, kp, kd) 控制器闭包(dt=1ms)。

    臂=外环 PD 速度指令 + 重力补偿(每子步 vc 马达 + TORQUE 叠加 ID 力矩,
    与 src/v2/control.py GravityCompensatedServo 同款; off_j 关节补偿力矩置零=
    无前馈对照); 滑轨=原生 POSITION_CONTROL。
    """
    arm_idx = idx[ARM].tolist()
    def step(q, v, qd, vd, kp, kd):
        v_cmd = kp[ARM] * (qd[ARM] - q[ARM]) + kd[ARM] * (vd[ARM] - v[ARM])
        p.setJointMotorControlArray(body, arm_idx, p.VELOCITY_CONTROL,
                                    targetVelocities=np.clip(v_cmd, -1e9, 1e9).tolist(),
                                    forces=eff[ARM].tolist(), physicsClientId=cid)
        tau = id_tau(cid, body, q, v).copy()
        if off_j is not None:
            tau[off_j] = 0.0
        tau = np.clip(tau[ARM], -eff[ARM], eff[ARM])
        p.setJointMotorControlArray(body, arm_idx, p.TORQUE_CONTROL,
                                    forces=tau.tolist(), physicsClientId=cid)
        p.setJointMotorControlArray(body, idx[SLIDE].tolist(), p.POSITION_CONTROL,
                                    targetPositions=qd[SLIDE].tolist(),
                                    positionGains=kp[SLIDE].tolist(),
                                    velocityGains=kd[SLIDE].tolist(),
                                    forces=eff[SLIDE].tolist(), physicsClientId=cid)
    return step


def run(cid, body, idx, step, qd_fn, kp, kd, dur, vd_fn=None, dt=DT):
    n = int(round(dur / dt))
    rc = {'q': np.zeros((n, 8)), 'v': np.zeros((n, 8)), 't': np.arange(n) * dt,
          'qd': np.zeros((n, 8))}
    for k in range(n):
        t = k * dt
        qdt = qd_fn(t)
        vdt = vd_fn(t) if vd_fn is not None else np.zeros(8)
        q, v = get_qv(cid, body, idx)
        step(q, v, qdt, vdt, kp, kd)
        p.stepSimulation(physicsClientId=cid)
        rc['q'][k], rc['v'][k] = get_qv(cid, body, idx)
        rc['qd'][k] = qdt
    return rc


def hold_gains(j, kp_j=HOLD_KP, kd_j=HOLD_KD, base=None):
    """目标关节 j 用 (kp_j, kd_j); 其余臂=base(默认 HOLD 增益标量, 整定后应传整定表),
    滑轨=SLIDE 增益。"""
    if base is None:
        base_kp = np.full(8, HOLD_KP)
        base_kd = np.full(8, HOLD_KD)
    else:
        base_kp, base_kd = base
    kp = np.array([SLIDE_KP if i in SLIDE else base_kp[i] for i in range(8)], dtype=float)
    kd = np.array([SLIDE_KD if i in SLIDE else base_kd[i] for i in range(8)], dtype=float)
    kp[j], kd[j] = kp_j, kd_j
    return kp, kd


def tuned_base(ku_tab):
    """整定表 → 每关节 (Kp, Kd) 向量(滑轨为 Q1 增益)。"""
    kp = np.array([ku_tab[i][3] for i in range(8)])
    kd = np.array([ku_tab[i][4] for i in range(8)])
    return kp, kd


def settle_metrics(rc, j, dt, step=STEP):
    q, t = rc['q'][:, j], rc['t']
    q_ss = float(np.mean(q[-int(0.4 / dt):]))
    ovs = (np.max(q) - q_ss) / step * 100.0
    outside = np.where(np.abs(q - q_ss) >= 0.02 * step)[0]
    t_settle = 0.0 if len(outside) == 0 else float(t[outside[-1]] + dt)
    e_ss = q_ss - (q[0] + step)
    return ovs, t_settle, e_ss


def tune_arm_outer(cid, body, idx, eff, j, grid_rows=None):
    """臂外环增益扫描: 伺服内环固定, 外环 Kp×Kd 网格, 按(调节时间+超调罚)选优。

    grid_rows 非 None 时留档全网格行 (joint, Kp, Kd, ovs%, ts) → pos_matrix_full.npz。
    """
    qd = INIT.copy(); qd[j] += STEP
    step = make_driver(cid, body, idx, eff)
    best = None
    for Kp in GRID_KP:
        for f in GRID_KD_F:
            kpv, kdv = hold_gains(j, kp_j=Kp, kd_j=f * Kp)
            reset_to_init(cid, body, idx)
            rc = run(cid, body, idx, step, lambda t: qd, kpv, kdv, 4.0, dt=DT)
            ovs, t_settle, _ = settle_metrics(rc, j, DT)
            if grid_rows is not None:
                grid_rows.append((JT_NAMES[j], float(Kp), float(f * Kp),
                                  float(ovs), float(t_settle)))
            score = t_settle + 2.0 * max(0.0, ovs - 5.0)
            if best is None or score < best[0]:
                best = (score, Kp, f * Kp, ovs, t_settle)
    return best[1], best[2], best[3], best[4]


def main():
    global cid, body, idx
    cid, body, idx, lo, hi, eff = load_env()
    print(f'joints={list(idx)}  effort={list(eff)}')

    # ---- 静态平衡力矩 (图 4-2) ----
    sweeps, tq = [], []
    for j in ARM:
        vals = []
        for dq in np.linspace(-0.6, 0.6, 25):
            qqq = INIT.copy(); qqq[j] += dq
            vals.append(id_tau(cid, body, qqq, np.zeros(8))[j])
        sweeps.append(np.linspace(-0.6, 0.6, 25)); tq.append(vals)
    tau_init = id_tau(cid, body, INIT, np.zeros(8))
    np.savez(os.path.join(OUT, 'pos_torque.npz'),
             init=INIT, sweep=np.array(sweeps), torque=np.array(tq), tau_init=tau_init)
    print('tau_g(INIT) =', np.round(tau_init, 2))

    # ---- 滑轨: 沿用 Q1 量级增益 + 臂外环整定 (伺服) ----
    ku_tab = [None] * 8
    grid_rows = []
    for j in SLIDE:
        j = int(j)
        ku_tab[j] = (JT_NAMES[j], 'native', np.nan, SLIDE_KP, SLIDE_KD, np.nan, np.nan)
        print(f'tune {JT_NAMES[j]:14s} native: 沿用 Q1 量级增益 Kp={SLIDE_KP} Kd={SLIDE_KD}')
    for j in ARM:
        j = int(j)
        Kp, Kd, ovs, ts = tune_arm_outer(cid, body, idx, eff, j, grid_rows)
        ku_tab[j] = (JT_NAMES[j], 'servo', np.nan, Kp, Kd, ovs, ts)
        print(f'tune {JT_NAMES[j]:14s} servo : Kp={Kp:5.1f} Kd={Kd:5.2f} '
              f'(ovs={ovs:.1f}% t_s={ts:.2f}s)')
    np.savez(os.path.join(OUT, 'pos_matrix.npz'), names=np.array(ku_tab, dtype=object))
    np.savez(os.path.join(OUT, 'pos_matrix_full.npz'),
             grid=np.array(grid_rows, dtype=object))
    print('full grid rows (joint, Kp, Kd, ovs%, ts):')
    for row in grid_rows:
        print(row)
    tbase = tuned_base(ku_tab)   # 整定后: 非目标关节按各自整定增益刚性保持

    # ---- 阶跃响应(臂): 伺服开(前馈) vs 关(无前馈) ----
    # 注: 滑轨阶跃响应属于 Q1 报告范围, 此处不重测; 滑轨仅作为基座以 Q1 增益锁定。
    step_res, step_ser = [], []
    for j in ARM:
        jt, jmode, ku, kp_j, kd_j, _, _ = ku_tab[int(j)]
        qd = INIT.copy(); qd[j] = INIT[j] + STEP
        conds = [('ff-off', int(j)), ('ff-on', None)]
        for cond, off_j in conds:
            reset_to_init(cid, body, idx)
            dt = DT
            step = make_driver(cid, body, idx, eff, off_j)
            kpv, kdv = hold_gains(j, kp_j=kp_j, kd_j=kd_j, base=tbase)
            rc = run(cid, body, idx, step, lambda t: qd, kpv, kdv, 6.0, dt=dt)
            ovs, ts, ess = settle_metrics(rc, j, dt)
            step_res.append([jt, jmode, cond, ovs, ts, ess])
            step_ser.append(np.column_stack([rc['t'], rc['q'][:, j], rc['v'][:, j]]))
            print(f'step {jt:14s} {cond:6s}: ovs={ovs:6.2f}% t_s={ts:5.2f}s e_ss={ess:+.4f}')
    np.savez(os.path.join(OUT, 'pos_step.npz'),
             series=np.array(step_ser, dtype=object),
             metrics=np.array(step_res, dtype=object), init=INIT)

    # ---- 多关节正弦 (臂 servo+速度前馈, dt=1ms; 滑轨 native 保持) ----
    T, A, phases = 2.0, 0.2, np.array([0.0, 0.6, 1.2, 1.8, 2.4, 3.0])
    om = 2 * np.pi / T
    kp = np.array([ku_tab[i][3] for i in range(8)])
    kd = np.array([ku_tab[i][4] for i in range(8)])

    def sine_qd(t):
        v = INIT.copy()
        v[ARM] = INIT[ARM] + A * np.sin(om * t + phases)
        return v

    def sine_vd(t):
        v = np.zeros(8)
        v[ARM] = A * om * np.cos(om * t + phases)
        return v

    reset_to_init(cid, body, idx)
    step = make_driver(cid, body, idx, eff)
    kps, kds = tbase
    rc_s = run(cid, body, idx, step, sine_qd, kps, kds, 6.0,
               vd_fn=sine_vd, dt=DT)
    ss = int(1.0 / DT)
    err = rc_s['qd'][ss:] - rc_s['q'][ss:]
    print('sine RMS/max error per axis:')
    for i in ARM:
        d = err[:, i]
        print(f'  {JT_NAMES[i]:14s}: rms={np.sqrt(np.mean(d**2)):.4f} max={np.max(np.abs(d)):.4f}')
    np.savez(os.path.join(OUT, 'pos_sine.npz'),
             t=rc_s['t'], qd=rc_s['qd'], q=rc_s['q'], init=INIT, arm=ARM)

    # ---- 位置保持 3 s (伺服开) ----
    reset_to_init(cid, body, idx)
    rc_h = run(cid, body, idx, step, lambda t: INIT.copy(), kps, kds, 3.0, dt=DT)
    drift = np.max(np.abs(rc_h['q'] - INIT), axis=0)
    print('hold drift (max):', np.round(drift, 5))
    np.savez(os.path.join(OUT, 'pos_hold.npz'), t=rc_h['t'], q=rc_h['q'], init=INIT)

    # ---- 相位图 (图 4-1: 代表关节 joint5, 外环三档) ----
    j = 5
    qdj = INIT.copy(); qdj[j] += STEP
    phases_fig = []
    for Kp, Kd in [(4.0, 0.0), (15.0, 0.0), (kps[j], kds[j])]:
        reset_to_init(cid, body, idx)
        kpvv, kdvv = hold_gains(j, kp_j=Kp, kd_j=Kd, base=tbase)
        rc = run(cid, body, idx, step, lambda t: qdj, kpvv, kdvv, 4.0, dt=DT)
        phases_fig.append(np.column_stack([rc['q'][:, j], rc['v'][:, j]]))
    np.savez(os.path.join(OUT, 'pos_phase.npz'), phase=np.array(phases_fig, dtype=object))

    print('DONE position experiments')


if __name__ == '__main__':
    main()
