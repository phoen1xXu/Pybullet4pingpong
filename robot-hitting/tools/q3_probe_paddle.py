"""报告三 4.4 探针 v2: 球-拍/球-台 接触动力学实测(现状核实, 2026-08-27)。

测什么:
  A) 法向命中 e(V): 无重力, 球沿接触法向 −n 以 V 入射 → e = v'_n/v_in,n,
     V ∈ 0.2..6.5 m/s(找恢复死区/阈值); 同时记录接触持续时间;
  B) 方法交叉验证: 同一实验台测球-台面对(rest 1.0×1.0) → 与 4.2 节已记录的
     0.842(重力落高法)对账, 判断 0.842 是否=刚体求解器恢复系数本身;
  C) 斜向+自旋: V=6.5 斜 0.3, ω0 ∈ {0, ±100}(绕面内 t̂) → vn/vt/ω' 全向量;
  D) 球动力学信息: BALL_DYNAMICS 应用前后的 mass/惯量(mass 覆盖后惯量是否滞留
     URDF 3.31g 口径——决定 2/3 vs 2/5 的推导用哪个 I)。

口径与 env 一致: 1ms, DIRECT, BALL_DYNAMICS+ccd, 拍面 fixed 参数 / 台面+网
fixed 参数(physics_default.yaml 同名)。输出 data/q3/paddle_probe.npz。
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import pybullet as p
from src.v2.ball import BALL_DYNAMICS, step_aero

OUT = os.path.join(ROOT, 'data', 'q3')
os.makedirs(OUT, exist_ok=True)
DT = 1.0 / 1000.0
ROBOT_URDF = os.path.join(
    ROOT, 'src/v2/assets/combined_robot_paddle/urdf/combined_robot_paddle.urdf')
BALL_URDF = os.path.join(ROOT, 'src/v2/assets/ball/urdf/ball.urdf')
TABLE_URDF = os.path.join(ROOT, 'src/v2/assets/table/pingpong_table5.urdf')
INIT = np.array([0.389, -0.295, -1.225, 1.092, -0.139, 0.211, -0.877, -0.220])
PADDLE_FIXED = dict(restitution=1.0, lateralFriction=0.2, rollingFriction=0.2,
                    spinningFriction=0.2, mass=0.08)
TABLE_FIXED = dict(restitution=1.0, lateralFriction=0.1, rollingFriction=0.1,
                   spinningFriction=0.1)
NET_FIXED = dict(restitution=0.2, lateralFriction=0.5, spinningFriction=0.1)
V_SWEEP = [0.2, 0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0, 4.5, 6.5]


def setup():
    cid = p.connect(p.DIRECT)
    p.setGravity(0, 0, 0, physicsClientId=cid)
    p.setTimeStep(DT, physicsClientId=cid)
    robot = p.loadURDF(ROBOT_URDF, basePosition=[0, -2.5, 0], useFixedBase=True,
                       physicsClientId=cid)
    infos = [p.getJointInfo(robot, i, physicsClientId=cid)
             for i in range(p.getNumJoints(robot, physicsClientId=cid))]
    names = {v[1].decode(): i for i, v in enumerate(infos)}
    link_names = {v[12].decode(): i for i, v in enumerate(infos)}
    idx = np.array([names[n] for n in
                    ['y_slide_joint', 'x_slide_joint', 'joint2', 'joint3',
                     'joint4', 'joint5', 'joint6', 'joint7']])
    for i, j in enumerate(idx):
        p.resetJointState(robot, int(j), float(INIT[i]), 0.0, physicsClientId=cid)
    face = link_names['red_rubber_link']
    for ln in (link_names['red_rubber_link'], link_names['black_rubber_link']):
        p.changeDynamics(robot, ln, **PADDLE_FIXED, physicsClientId=cid)
    # 球-台面对: 台面链接 fixed 参数(网同)) + 台面 z 顶面
    table = p.loadURDF(TABLE_URDF, useFixedBase=True, physicsClientId=cid)
    tin = [p.getJointInfo(table, i, physicsClientId=cid)
           for i in range(p.getNumJoints(table, physicsClientId=cid))]
    tnames = {v[12].decode(): i for i, v in enumerate(tin)}
    for ln in [i for nm, i in tnames.items() if nm.startswith('table_link')]:
        p.changeDynamics(table, ln, **TABLE_FIXED, physicsClientId=cid)
    for ln in [i for nm, i in tnames.items() if nm == 'net_link']:
        p.changeDynamics(table, ln, **NET_FIXED, physicsClientId=cid)
    # 台面顶面 z: 从 table_link 位置推
    tl = min(tnames[k] for k in tnames if k.startswith('table_link'))
    st = p.getLinkState(table, tl, physicsClientId=cid)
    table_top_z = float(st[0][2])
    return cid, robot, face, table, tnames, table_top_z


def spawn_ball(cid, pos, vel, ang=(0, 0, 0)):
    bid = p.loadURDF(BALL_URDF, basePosition=pos.tolist(), physicsClientId=cid)
    p.resetBaseVelocity(bid, vel.tolist(), ang, physicsClientId=cid)
    p.changeDynamics(bid, -1, **BALL_DYNAMICS, physicsClientId=cid)
    p.changeDynamics(bid, -1, ccdSweptSphereRadius=0.02, physicsClientId=cid)
    return bid


def ball_state(cid, bid):
    pos, _ = p.getBasePositionAndOrientation(bid, physicsClientId=cid)
    vel, ang = p.getBaseVelocity(bid, physicsClientId=cid)
    return np.array(pos), np.array(vel), np.array(ang)


def hit_along(cid, ref_C, body_pair, normal, V, oblique=0.0, spin=0.0, t=None,
              max_t=2.0, rest_override=None):
    """无重力, 球以 v = V·(−n + oblique·t̂)/|·| 从 ref_C + n·0.15 命中 body_pair。

    返回 e_eff, vn, vt, omega(t̂ 分量), 接触步数, 出射全速度/全角速度。
    """
    n = normal / np.linalg.norm(normal)
    if t is None:
        t = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0])
    t = t - np.dot(t, n) * n
    t /= np.linalg.norm(t)
    C = np.asarray(ref_C, dtype=float)
    vin_n = (-n + oblique * t)
    vin_n /= np.linalg.norm(vin_n)
    vin = V * vin_n
    bid = spawn_ball(cid, C + n * 0.15, vin,
                     (spin * t).tolist() if abs(spin) > 0 else (0, 0, 0))
    if rest_override is not None:
        p.changeDynamics(bid, -1, restitution=rest_override, physicsClientId=cid)
    steps, tsim = 0, 0.0
    touched = False
    while tsim < max_t:
        step_aero(p, [bid], cid=cid)
        p.stepSimulation(physicsClientId=cid)
        tsim += DT
        cs = p.getContactPoints(bid, body_pair[0], physicsClientId=cid)
        if cs:
            touched, steps = True, steps + 1
        elif touched:
            break
    pos, vel, ang = ball_state(cid, bid)
    p.removeBody(bid, physicsClientId=cid)
    e = float(np.dot(vel, n) / (V * np.dot(vin_n, -n)))
    return dict(e_eff=e, vn=float(np.dot(vel, n)), vt=float(np.dot(vel, t)),
                omega=float(np.dot(ang, t)), vel=vel, ang=ang,
                steps=steps, dur=steps * DT)


def face_frame(cid, robot, face):
    st = p.getLinkState(robot, face, physicsClientId=cid)
    C = np.array(st[0])
    n = np.array(p.rotateVector(st[1], [0, 0, 1]), dtype=float)
    return C, n / np.linalg.norm(n)


def main():
    cid, robot, face, table, tnames, table_top_z = setup()
    C, n = face_frame(cid, robot, face)
    print(f'face C={np.round(C,4)} n={np.round(n,4)} table_top_z={table_top_z:.4f}')

    # 台面顶面中心(接口 B/B2 共用): table_link AABB 顶面
    tl = min(tnames[k] for k in tnames if k.startswith('table_link'))
    amin, amax = p.getAABB(table, tl, physicsClientId=cid)
    tC = np.array([(amin[0] + amax[0]) / 2, (amin[1] + amax[1]) / 2, amax[2]])

    # D) 球动力学信息: 覆盖前后(mass/lateralFriction/localInertialDiagonal 字段序)
    b0 = p.loadURDF(BALL_URDF, basePosition=[0, 2, 2], physicsClientId=cid)
    d0 = p.getDynamicsInfo(b0, -1, physicsClientId=cid)
    p.changeDynamics(b0, -1, **BALL_DYNAMICS, physicsClientId=cid)
    d1 = p.getDynamicsInfo(b0, -1, physicsClientId=cid)
    p.removeBody(b0, physicsClientId=cid)
    for tag, d in (('pre ', d0), ('post', d1)):
        print(f'ball {tag}: m={d[0]:.6f} lf={d[1]:.3f} I={np.round(np.array(d[2]), 9)}')

    # D2) 无接触飞行自旋保持对照(spin=100 纯飞行 0.1s)
    b_f = spawn_ball(cid, np.array([1.0, 1.0, 1.5]), np.zeros(3), (0, 0, 100))
    for _ in range(100):
        step_aero(p, [b_f], cid=cid)
        p.stepSimulation(physicsClientId=cid)
    _, _, ang_f = ball_state(cid, b_f)
    p.removeBody(b_f, physicsClientId=cid)
    print(f'flight-only  omega(end)={np.round(ang_f, 3)} (init 0,0,100)')

    # B2) 重力落高法(与仓库 0.842 记录同方法): 台面上方 h 落下 → e=sqrt(h'/h)
    import math
    for h in (0.10, 0.30, 0.60):
        p.setGravity(0, 0, -9.81, physicsClientId=cid)
        bid = spawn_ball(cid, tC + np.array([0.0, 0.0, h]), np.zeros(3))
        zs = []
        for _ in range(int(4.0 / DT)):
            step_aero(p, [bid], cid=cid)
            p.stepSimulation(physicsClientId=cid)
            zs.append(p.getBasePositionAndOrientation(
                bid, physicsClientId=cid)[0][2])
        p.removeBody(bid, physicsClientId=cid)
        zs = np.array(zs)
        peak = None
        for i in range(5, len(zs) - 1):
            if zs[i] > tC[2] + 0.015 and zs[i] >= zs[i - 1] and zs[i] >= zs[i + 1]:
                peak = zs[i]
                break
        hh = peak - tC[2] if peak is not None else 0.0
        print(f'gravity-drop h={h:.2f}: rebound h\'={hh:.4f} e=sqrt(h\'/h)={math.sqrt(hh / h):.4f}')
    p.setGravity(0, 0, 0, physicsClientId=cid)

    # A) 球-拍 e(V)
    rec = {'V': [], 'e': [], 'vn': [], 'vt': [], 'omega': [], 'dur_ms': []}
    for V in V_SWEEP:
        r = hit_along(cid, C, (robot, face), n, V)
        for k, v in [('V', V), ('e', r['e_eff']), ('vn', r['vn']),
                     ('vt', r['vt']), ('omega', r['omega']),
                     ('dur_ms', r['dur'] * 1e3)]:
            rec[k].append(v)
    print('paddle e(V)  V =', np.round(np.array(rec['V']), 2))
    print('paddle e(V)  e =', np.round(np.array(rec['e']), 4))
    print('paddle e(V) ms =', np.round(np.array(rec['dur_ms']), 2))

    # B) 球-台面 e(V) 交叉验证(参考点=台面 link AABB 顶面中心, 法向 +z)
    tl = min(tnames[k] for k in tnames if k.startswith('table_link'))
    amin, amax = p.getAABB(table, tl, physicsClientId=cid)
    tC = np.array([(amin[0] + amax[0]) / 2, (amin[1] + amax[1]) / 2, amax[2]])
    rec_t = {'V': [], 'e': [], 'dur_ms': []}
    for V in V_SWEEP:
        r = hit_along(cid, tC, (table, tl), np.array([0.0, 0.0, 1.0]), V)
        for k, v in [('V', V), ('e', r['e_eff']), ('dur_ms', r['dur'] * 1e3)]:
            rec_t[k].append(v)
    print('table  e(V)  V =', np.round(np.array(rec_t['V']), 2))
    print('table  e(V)  e =', np.round(np.array(rec_t['e']), 4))

    # C) 斜向+自旋
    rec['obli'] = {}
    for spin in [0.0, 100.0, -100.0]:
        r = hit_along(cid, C, (robot, face), n, 6.5, oblique=0.3, spin=spin)
        rec['obli'][str(spin)] = dict(
            e=r['e_eff'], vn=r['vn'], vt=r['vt'], omega=r['omega'],
            vel=np.round(r['vel'], 4), ang=np.round(r['ang'], 4))
        print(f'obli s={spin:6.1f}: e={r["e_eff"]:.4f} vn={r["vn"]:.4f} '
              f'vt={r["vt"]:.4f} omega={r["omega"]:.2f} '
              f'v={np.round(r["vel"],3)} w={np.round(r["ang"],3)}')

    # E) 操作速度(6.5 m/s)组合律扫描: 球 rest × 台面/拍面 rest 十字 → e_eff
    #    答案: 论文 Tuned 语义(台 0.9/拍 0.7)在高速区的有效 e 究竟该给多少
    rec['scan'] = {}
    for tag, pair, nrm in [('table', (table, tl), np.array([0.0, 0.0, 1.0])),
                           ('paddle', (robot, face), n)]:
        ref = tC if tag == 'table' else C
        mtx = np.zeros((4, 4))
        for i, e_s in enumerate([0.7, 0.8, 0.9, 1.0]):
            body, link = pair
            cfgs = dict(PADDLE_FIXED if tag == 'paddle' else TABLE_FIXED)
            cfgs['restitution'] = e_s
            p.changeDynamics(body, int(link), **cfgs, physicsClientId=cid)
            for j, e_b in enumerate([0.7, 0.8, 0.9, 1.0]):
                r = hit_along(cid, ref, pair, nrm, 6.5, rest_override=e_b)
                mtx[i, j] = r['e_eff']
        rec['scan'][tag] = mtx
        print(f'scan {tag} e_eff @6.5 m/s (surface x ball):')
        print(np.round(mtx, 3))
    np.savez(os.path.join(OUT, 'paddle_probe.npz'), C=C, n=n,
             table_top_z=table_top_z, ball_dyn=np.array([d1[0], *d1[2]]),
             **rec, table=np.array(rec_t))
    print('saved', os.path.join(OUT, 'paddle_probe.npz'))


if __name__ == '__main__':
    main()
