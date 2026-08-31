"""报告四共用模块: 真值滚球骨架 + 网格发球批次 + 预测器积分核心 + 指标定义。

目录:
- new_world / truth_roll: PyBullet DIRECT 真值滚球(1/240 s 子步, 与 V1 环境一致)
- solve_serve / grid_batch: 弹道反解网格化发球批次(16 起点网格 × 25 落点网格 = 400 发)
- accel / step_once / integrate_ball: 与 trajectory_calculator 同力模型的积分器族
  (euler/mid/rk4/rkf45 + 改进 A 触台速度律修正 / B 触台时刻二分), 不改原文件
- closed_form_landing: 一维分离近似闭式解(第 6 章对照基线)
- batch_metrics: 落点/飞行时间/最高点/过网速度/ADE/FDE 指标计算

输出: 由各 q5_exp_*.py 落盘 data/q4/*.npz。
"""
import os
import sys
import numpy as np
import pybullet as p
import pybullet_data

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARCH = os.path.join(ROOT, 'archives', 'arch_v1_single_arm')
sys.path.insert(0, ARCH)

from src.config import TABLE_GEOMETRY, PhysicsConstants
from src.scene_setup import TableLoader, PingPongServer

DT = 1.0 / 240.0                    # 与 V1 环境 SIM_TIME_STEP 一致
TABLE_Z = TABLE_GEOMETRY.height     # 台面高度 0.76
BALL_R = PhysicsConstants.BALL_RADIUS
G_VAL = 9.81                        # 预测器与验证原型一致口径; 环境 -9.8 差异进附录
SERVE_T = 0.55                      # 弹道反解飞行时间
SERVE_TARGET_Z = 0.90               # 发球目标球心高度


_LAST_TABLE_ID = None  # new_world 记录球台 body id, 供 truth_roll 接触检测使用


def new_world():
    global _LAST_TABLE_ID
    cid = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -G_VAL)
    p.setTimeStep(DT)
    p.loadURDF('plane.urdf')
    _LAST_TABLE_ID = TableLoader(cid).load()
    server = PingPongServer(cid)
    server.setup_ball_shapes()
    return cid, server, _LAST_TABLE_ID


def truth_roll(cid, server, start, vel, ang_vel=None, max_steps=720, want_landing2=False):
    """滚一条真值轨迹。返回 dict: traj/首落点(插值)/t_land/最高点/过网速度/触台前后速度。

    落点检测双通道: 几何穿越(慢球/静置) 或 首次接触(快球在步内弹起时采样点
    落在台面之上, 几何通道会漏判, 此时用触台前速度精细外插)。
    """
    ball = server.serve(start, vel, ang_vel)
    target_z = TABLE_Z + BALL_R
    prev = np.array(start, float)
    out = dict(traj=[prev.copy()], landing=None, t_land=None,
               max_z=prev[2], net_vel=None, v_in=None, v_out=None, fast=False,
               landing2=None, t_land2=None, v_in2=None, fast2=False)
    table_id = _LAST_TABLE_ID
    first_k = None
    for k in range(max_steps):
        if first_k is not None and (not want_landing2 or k - first_k > 160):
            break  # 不需要第二落点, 或 0.67 s 内无第二落点
        server.update_aerodynamics()
        vel_now = np.array(p.getBaseVelocity(ball, physicsClientId=cid)[0])
        p.stepSimulation(physicsClientId=cid)
        cur = np.array(p.getBasePositionAndOrientation(ball, physicsClientId=cid)[0])
        out['traj'].append(cur.copy())
        out['max_z'] = max(out['max_z'], cur[2])
        if prev[1] > 0 >= cur[1] and out['net_vel'] is None:
            net_s = prev[1] / (prev[1] - cur[1])
            out['net_pos'] = prev[:2] + net_s * (cur[:2] - prev[:2])
            out['net_vel'] = vel_now[:2].copy()
        crossed = prev[2] > target_z >= cur[2]
        contact = False
        if table_id is not None:
            contact = len(p.getContactPoints(ball, table_id, physicsClientId=cid)) > 0
        if (crossed or contact) and out['landing'] is None:
            if crossed:
                s = (target_z - prev[2]) / (cur[2] - prev[2])
                t_cross = (k + s) * DT
                xy = prev[:2] + s * (cur[:2] - prev[:2])
            else:  # 快球: 接触帧采样点在台面之上, 用步初(触台前)速度回推穿越时刻
                out['fast'] = True
                s = (prev[2] - target_z) / max(-vel_now[2] * DT, 1e-9)
                s = min(max(s, 0.0), 1.0)
                t_cross = (k + s) * DT
                xy = prev[:2] + s * vel_now[:2] * DT
            out['landing'] = np.array([xy[0], xy[1], TABLE_Z])
            out['t_land'] = t_cross
            out['v_in'] = vel_now  # 触台前一步步初速度
            # 碰后首帧速度: 触台帧的步末速度尚未包含恢复冲动结算, 需等速度转正
            v_out = None
            for _ in range(6):
                server.update_aerodynamics()
                p.stepSimulation(physicsClientId=cid)
                cur = np.array(p.getBasePositionAndOrientation(ball, physicsClientId=cid)[0])
                out['traj'].append(cur.copy())
                vv = np.array(p.getBaseVelocity(ball, physicsClientId=cid)[0])
                if vv[2] > 0.3:
                    v_out = vv
                    break
            out['v_out'] = v_out
            first_k = k
        elif (crossed or (contact and (k - first_k > 10))) and out['landing2'] is None:
            # 第二落点需与首触台间隔 ≥10 帧(接触检测滞后一帧, 否则会被同次接触回显)
            if crossed:
                s = (target_z - prev[2]) / (cur[2] - prev[2])
                t_cross = (k + s) * DT
                xy = prev[:2] + s * (cur[:2] - prev[:2])
            else:
                out['fast2'] = True
                s = (prev[2] - target_z) / max(-vel_now[2] * DT, 1e-9)
                s = min(max(s, 0.0), 1.0)
                t_cross = (k + s) * DT
                xy = prev[:2] + s * vel_now[:2] * DT
            out['landing2'] = np.array([xy[0], xy[1], TABLE_Z])
            out['t_land2'] = t_cross
            out['v_in2'] = vel_now
            break
        prev = cur
    server.remove_ball(ball)
    out['traj'] = np.array(out['traj'])
    return out


def solve_serve(start, target_2d, T=SERVE_T, g=G_VAL, target_z=SERVE_TARGET_Z):
    """弹道反解: 由起点与 2D 目标落点求初速(无阻力假设)。"""
    start = np.asarray(start, float)
    t2 = np.asarray(target_2d, float)
    v = (t2 - start[:2]) / T
    vz = (target_z - start[2]) / T + 0.5 * g * T
    return np.array([v[0], v[1], vz])


def grid_batch(rng=None, spin=None):
    """发球批次: 发球区 4×4 起点网格(x,y; z 均匀抽样) × 对方半台 5×5 落点网格 = 400 发。

    spin: None = 无旋; 'const' = ω_x 在 ±50 rad/s 环形指派(第 6 章旋度子批次用)。
    """
    rng = np.random.default_rng(0) if rng is None else rng
    sx = np.linspace(-0.4, 0.4, 4)
    sy = np.linspace(1.0, 1.3, 4)
    sz = rng.uniform(0.9, 1.1, 16)      # z 随起点 16 个, 固定种子
    tx = np.linspace(-0.5, 0.5, 5)
    ty = np.linspace(-0.45, -0.95, 5)
    pairs = [(a, b) for a in sx for b in sy]   # 16 个起点网格点
    starts, targets = [], []
    for i, (a, b) in enumerate(pairs):
        c = sz[i]                            # 每起点对应一个抽样 z
        for x in tx:
            for y in ty:
                starts.append([a, b, c])
                targets.append([x, y])
    starts = np.array(starts)
    targets = np.array(targets)
    vels = np.array([solve_serve(s, t) for s, t in zip(starts, targets)])
    angs = None
    if spin == 'const':
        om = np.array([50.0, -50.0, 50.0, -50.0])
        angs = np.zeros((len(starts), 3))
        angs[:, 0] = om[np.arange(len(starts)) % 4]
    return starts, vels, targets, angs


def accel(constants, v, omega=None):
    """与 trajectory_calculator._get_acceleration 完全同构的力模型(g=-9.81 写死)。"""
    a = np.array([0.0, 0.0, constants.BALL_MASS * (-G_VAL)])
    sp = float(np.linalg.norm(v))
    if sp > 1e-6:
        A = np.pi * constants.BALL_RADIUS ** 2
        drag = 0.5 * constants.AIR_DENSITY * constants.DRAG_COEFFICIENT * A * sp ** 2
        a -= drag * (v / sp)
    if omega is not None and constants.MAGNUS_COEFFICIENT > 0.0:
        a += constants.MAGNUS_COEFFICIENT * np.cross(omega, v)
    return a / constants.BALL_MASS


def step_once(method, constants, pos, vel, omega, dt):
    """单步推进, 返回 (pos, vel)。位置更新公式与 trajectory_calculator 的 RK4 一致:
    next_pos = pos + dt·vel + (dt²/6)·(k1v + k2v + k3v)。"""
    k1 = accel(constants, vel, omega)
    if method == 'euler':
        return pos + dt * vel, vel + dt * k1
    if method == 'mid':
        vm = vel + 0.5 * dt * k1
        am = accel(constants, vm, omega)
        return pos + dt * vm, vel + dt * am
    if method == 'rk4':
        k2 = accel(constants, vel + 0.5 * dt * k1, omega)
        k3 = accel(constants, vel + 0.5 * dt * k2, omega)
        k4 = accel(constants, vel + dt * k3, omega)
        vn = vel + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        pn = pos + dt * vel + dt * dt / 6.0 * (k1 + k2 + k3)
        return pn, vn
    # rkf45: 标准 Butcher 表; 位置按四阶嵌入权(阶段速度)推进
    a21 = 1 / 4
    a31, a32 = 3 / 32, 9 / 32
    a41, a42, a43 = 1932 / 2197, -7200 / 2197, 48000 / 2197
    a51, a52, a53, a54 = 439 / 216, -8, 3680 / 513, -845 / 4104
    a61, a62, a63, a64, a65 = -8 / 27, 2, -3544 / 2565, 1859 / 4104, -11 / 40
    b5 = np.array([16 / 135, 0, 6656 / 12825, 28561 / 56430, -9 / 50, 2 / 55])
    b4 = np.array([25 / 216, 0, 1408 / 2565, 2197 / 4104, -1 / 5, 0])
    k2 = accel(constants, vel + dt * a21 * k1, omega)
    k3 = accel(constants, vel + dt * (a31 * k1 + a32 * k2), omega)
    k4 = accel(constants, vel + dt * (a41 * k1 + a42 * k2 + a43 * k3), omega)
    k5 = accel(constants, vel + dt * (a51 * k1 + a52 * k2 + a53 * k3 + a54 * k4), omega)
    k6 = accel(constants, vel + dt * (a61 * k1 + a62 * k2 + a63 * k3 + a64 * k4 + a65 * k5), omega)
    ks = (k1, k2, k3, k4, k5, k6)
    s1 = vel
    s2 = vel + dt * a21 * k1
    s3 = vel + dt * (a31 * k1 + a32 * k2)
    s4 = vel + dt * (a41 * k1 + a42 * k2 + a43 * k3)
    s5 = vel + dt * (a51 * k1 + a52 * k2 + a53 * k3 + a54 * k4)
    s6 = vel + dt * (a61 * k1 + a62 * k2 + a63 * k3 + a64 * k4 + a65 * k5)
    stages = (s1, s2, s3, s4, s5, s6)
    vn = vel + dt * sum(b5[i] * ks[i] for i in range(6))
    pn = pos + dt * sum(b4[i] * stages[i] for i in range(6))
    return pn, vn


def integrate_ball(constants, start, vel, omega=None, method='rk4', dt=DT,
                   table_z=TABLE_Z, max_duration=3.0, max_bounces=1,
                   improved=0, rkf_tol=1e-4):
    """预测器积分核心(含弹跳), 现行版与 trajectory_calculator 逐行同构。

    improved: 0=现行(弹跳律作用步末速度, 落点线性插值);
              1=改进 A(弹跳律作用触台瞬间速度, 速度线性插值);
              2=改进 A+B(触台时刻对 z(t) 二分 4 次取细化速度)。
    返回 dict: ts(M,)/traj(M,3)/landing(2, 中心 xy)/t_land/bounce_count。
    """
    c = constants
    pos = np.array(start, dtype=np.float64)
    vel_ = np.array(vel, dtype=np.float64)
    om = np.array(omega, dtype=np.float64) if (omega is not None and c.MAGNUS_COEFFICIENT > 0.0) else None
    ts, traj = [0.0], [pos.copy()]
    landing, t_land, landing2, t_land2 = None, None, None, None
    bounces, t = 0, 0.0
    while t < max_duration - 1e-12:
        h = dt
        if method == 'rkf45':
            iters = 0
            while True:
                p2, v2 = step_once('rkf45', c, pos, vel_, om, h)
                p1, v1 = step_once('rk4', c, pos, vel_, om, h)
                err = float(np.linalg.norm(p2 - p1) + h * np.linalg.norm(v2 - v1))
                if err <= rkf_tol or h < dt * 1e-4:
                    break
                h = max(0.9 * h * (rkf_tol / max(err, 1e-12)) ** 0.2, dt * 1e-4)
                iters += 1
                if iters > 200:
                    raise RuntimeError('rkf45 自适应不收敛: h=%.2e err=%.2e' % (h, err))
        else:
            p2, v2 = step_once(method, c, pos, vel_, om, h)
        bot_cur, bot_next = pos[2] - BALL_R, p2[2] - BALL_R
        if bot_next <= table_z < bot_cur:
            bounces += 1
            s = (table_z - bot_cur) / (bot_next - bot_cur)
            inner = 'rk4' if method == 'rkf45' else method
            if improved >= 2:
                # 改进 B: 对球底 z(t) − table_z 在穿越区间二分 4 次
                tl, th = t, t + h
                for _ in range(4):
                    tm = 0.5 * (tl + th)
                    pm, _ = step_once(inner, c, pos, vel_, om, tm - t)
                    if pm[2] - BALL_R > table_z:
                        tl = tm
                    else:
                        th = tm
                t_star = 0.5 * (tl + th)
                s = (t_star - t) / h
            else:
                t_star = t + s * h
            impact = pos + s * (p2 - pos)
            if improved == 0:
                v_cross = v2                     # 现行: 弹跳律作用步末速度
            else:
                v_cross = vel_ + s * (v2 - vel_)  # 改进 A: 触台瞬间速度(线性插值)
            if landing is None:
                landing = impact[:2].copy()
                t_land = t_star
            elif landing2 is None:
                landing2 = impact[:2].copy()
                t_land2 = t_star
            vn = v_cross.copy()
            vn[2] = -vn[2] * c.TABLE_RESTITUTION
            vn[0] *= c.TABLE_TANGENTIAL_RETENTION
            vn[1] *= c.TABLE_TANGENTIAL_RETENTION
            pos, vel_, t = impact, vn, t_star
            if bounces > max_bounces:
                break
        else:
            pos, vel_, t = p2, v2, t + h
        ts.append(float(t))
        traj.append(pos.copy())
        if pos[2] < -1.0:
            break
    return dict(ts=np.array(ts), traj=np.array(traj), landing=landing, t_land=t_land,
                landing2=landing2, t_land2=t_land2, bounce_count=bounces)


def z_drag1d_closed(beta, z0, w0, t, g=G_VAL):
    """竖直 1D 重力+二次阻力闭式解(报告三公式): z(t) 由初始高度与初速。

    上升段用 tanh 消去初速, 过顶点后无缝切换自由落体段; |w0| < v_t 前提。
    """
    vt = np.sqrt(g / beta)
    if w0 > 0:
        th0 = np.arctanh(min(w0 / vt, 0.9999))
        t_zc = th0 * vt / g
        if t < t_zc:
            return z0 + vt ** 2 / g * (np.log(np.cosh(th0)) -
                                       np.log(np.cosh(th0 - g * t / vt)))
        z_zc = z0 + vt ** 2 / g * np.log(np.cosh(th0))
        return z_zc - vt ** 2 / g * np.log(np.cosh(g * (t - t_zc) / vt))
    a = np.arctanh(min(abs(w0) / vt, 0.9999)) if w0 < 0 else 0.0
    return z0 - vt ** 2 / g * (np.log(np.cosh(a + g * t / vt)) -
                               (np.log(np.cosh(a)) if a > 0 else 0.0))


def closed_form_landing(constants, start, vel, table_z=TABLE_Z, max_duration=3.0, n=3000):
    """一维分离近似闭式解: 各轴独立 1D 二次阻力, z 轴含重力(报告三公式)。

    局限: 忽略了三维耦合(|v| 用各轴分量代替), 只作第 6 章对照基线。
    返回 dict: ts/traj/landing/t_land(球心穿越 table_z+BALL_R 时刻)。
    """
    c = constants
    beta = 0.5 * c.AIR_DENSITY * c.DRAG_COEFFICIENT * np.pi * c.BALL_RADIUS ** 2 / c.BALL_MASS
    z0, w0 = float(start[2]), float(vel[2])
    vx0, vy0 = float(vel[0]), float(vel[1])

    def one_dim(u0, t):
        a = beta * abs(u0)
        if a < 1e-12:
            return u0, 0.0
        s = np.sign(u0)
        return s / beta * np.log1p(a * t), u0 / (1.0 + a * t)

    def z_at(t):
        return z_drag1d_closed(beta, z0, w0, t)

    hit_z = table_z + BALL_R
    t_grid = np.linspace(0.0, max_duration, n)
    zc = np.array([z_at(t) for t in t_grid])
    cross = np.where((zc[:-1] > hit_z) & (zc[1:] <= hit_z))[0]
    if cross.size == 0:
        return dict(ts=t_grid, traj=None, landing=None, t_land=None)
    i = cross[0]
    lo, hi = t_grid[i], t_grid[i + 1]
    for _ in range(24):
        tm = 0.5 * (lo + hi)
        if z_at(tm) > hit_z:
            lo = tm
        else:
            hi = tm
    t_star = 0.5 * (lo + hi)
    xa, _ = one_dim(vx0, t_star)
    ya, _ = one_dim(vy0, t_star)
    traj = np.zeros((n, 3))
    for j, tj in enumerate(t_grid):
        traj[j, 0] = start[0] + one_dim(vx0, tj)[0]
        traj[j, 1] = start[1] + one_dim(vy0, tj)[0]
        traj[j, 2] = z_at(tj)
    return dict(ts=t_grid, traj=traj,
                landing=np.array([start[0] + xa, start[1] + ya]), t_land=t_star)


def _interp_at(ts, traj, t):
    j = int(np.searchsorted(ts, t))
    j = min(max(j, 1), len(ts) - 1)
    s = (t - ts[j - 1]) / (ts[j] - ts[j - 1])
    return traj[j - 1] + s * (traj[j] - traj[j - 1])


def batch_metrics(preds, truths, dt_true=DT):
    """逐发指标: 落点(land)/飞行时间(t)/最高点(maxh)/过网速度(netv)/ADE/FDE。

    preds: integrate_ball 返回 dict 列表; truths: truth_roll 返回 dict 列表。
    ADE: 真值轨迹插值到预测器 t 网格, 在共同窗口取逐时刻位移误差均值;
    FDE: 共同终止时刻(两者较早落台/终止)的位移误差。
    """
    N = len(preds)
    m = dict(land=np.full(N, np.nan), t=np.full(N, np.nan), maxh=np.full(N, np.nan),
             netv=np.full(N, np.nan), ade=np.full(N, np.nan), fde=np.full(N, np.nan))
    t_idx = np.arange(len(truths[0]['traj'])) * dt_true
    for i, (pr, tr) in enumerate(zip(preds, truths)):
        if pr['landing'] is None or tr['landing'] is None:
            continue
        m['land'][i] = float(np.linalg.norm(pr['landing'] - tr['landing'][:2]))
        m['t'][i] = abs(pr['t_land'] - tr['t_land'])
        m['maxh'][i] = abs(float(pr['traj'][:, 2].max()) - tr['max_z'])
        # 过网速度: 预测侧 y=0 穿越处有限差分(取 xy), 真值侧记录值
        y = pr['traj'][:, 1]
        cj = np.where((y[:-1] > 0) & (y[1:] <= 0))[0]
        if cj.size and tr['net_vel'] is not None:
            j = cj[0]
            v = (pr['traj'][j + 1] - pr['traj'][j]) / (pr['ts'][j + 1] - pr['ts'][j])
            m['netv'][i] = float(np.linalg.norm(v[:2] - tr['net_vel']))
        # ADE: 窗口 0..min(预测结束, 真值落台)
        t_end = min(pr['ts'][-1], tr['t_land'])
        if t_end > 0:
            sel = pr['ts'] <= t_end
            if sel.sum() > 1:
                errs = np.linalg.norm(pr['traj'][sel] -
                                      np.array([_interp_at(t_idx, tr['traj'], tt)
                                                for tt in pr['ts'][sel]]), axis=1)
                m['ade'][i] = float(errs.mean())
        # FDE: 两者较早终止时刻
        t_f = min(tr['t_land'], pr['t_land'] if pr['t_land'] else pr['ts'][-1])
        if t_f > 0:
            e = np.linalg.norm(_interp_at(pr['ts'], pr['traj'], t_f) -
                               _interp_at(t_idx, tr['traj'], t_f))
            m['fde'][i] = float(e)
    return m


def bounce_window_err(preds, truths, w=0.25, step=0.005):
    """弹跳后 [t_land, t_land+w] 时段轨迹误差(逐发均值)。

    t_land 以真值触台时刻为共同锚点(改进 A/B 的作用段);
    对越出台边的发球依旧成立, 不受"第二落点为台下地面"的口径干扰。
    """
    N = len(preds)
    out = np.full(N, np.nan)
    t_idx = np.arange(len(truths[0]['traj'])) * DT
    for i, (pr, tr) in enumerate(zip(preds, truths)):
        if pr['landing'] is None or tr['landing'] is None:
            continue
        t0 = tr['t_land']
        t1 = min(t0 + w, (len(tr['traj']) - 1) * DT)  # 真值可能止于第二触台
        if pr['ts'][-1] < t1 - 1e-9 or t1 - t0 < 0.1:
            continue
        tau = np.arange(t0 + step, t1, step)
        if tau.size == 0:
            continue
        errs = np.linalg.norm(
            np.array([_interp_at(pr['ts'], pr['traj'], tt) for tt in tau]) -
            np.array([_interp_at(t_idx, tr['traj'], tt) for tt in tau]), axis=1)
        out[i] = float(errs.mean())
    return out


def summary(arr):
    """指标摘要(均值/中位数/95 分位), 忽略 NaN。"""
    a = np.asarray(arr, float)
    a = a[~np.isnan(a)]
    if a.size == 0:
        return np.array([np.nan, np.nan, np.nan])
    return np.array([a.mean(), np.median(a), np.percentile(a, 95)])


def run_parity_check():
    """自检: 本模块 rk4(现行弹跳) 与 trajectory_calculator 输出一致性(5 个验收用例)。"""
    from src.trajectory_calculator import TrajectoryCalculator
    cases = [
        ([0.0, 1.2, 1.0], [0.0, -4.0, 2.0]),
        ([0.5, 1.2, 1.0], [-0.3, -5.0, 2.5]),
        ([-0.5, 1.2, 1.1], [0.4, -4.5, 3.0]),
        ([0.0, 1.5, 0.9], [0.0, -6.0, 1.5]),
        ([0.3, 1.0, 1.2], [-0.2, -3.5, 2.0]),
    ]
    cal = TrajectoryCalculator()
    c = PhysicsConstants()
    print('case  my_land vs orig_land  max|traj diff|')
    for i, (sp, vl) in enumerate(cases):
        mine = integrate_ball(c, sp, vl, method='rk4', dt=1.0 / 120.0)
        traj_o, an = cal.calculate_trajectory_with_analysis_rk4(
            start_pos=sp, initial_vel=vl, table_z=TABLE_Z, dt=1.0 / 120.0, max_duration=3.0)
        d = np.linalg.norm(np.array(traj_o) - mine['traj']) / max(len(traj_o), 1)
        print('%d  %s  %.3e' % (i + 1, np.round(mine['landing'], 4), d))


if __name__ == '__main__':
    run_parity_check()