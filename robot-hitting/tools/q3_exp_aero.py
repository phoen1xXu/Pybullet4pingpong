"""报告三 E2: 空气动力学验证(4.1/7.1), 2026-08-27。

A) 模型→闭式解: β=ρCdA/(2m), v_t=sqrt(g/β); 两条 1D 闭式解——
   水平纯减速 v=v0/(1+βv0t), x=ln(1+βv0t)/β; 竖直自落 v=v_t·tanh(gt/v_t),
   z=z0−(v_t²/g)·ln cosh(gt/v_t)。
B) pybullet 数值 vs 闭式解@1ms: 两条曲线 1 s, 记录偏差时程(期望 <2 cm);
   竖直=重力+风阻; 水平=无重力(1D 前提)。
C) 风阻对发球落点的影响: 同一固定发球(baseline 中心值), aero on/off 各自
   首次触台落点差。
输出: data/q3/aero.npz; 打印 β/v_t/最大偏差/落点差。
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import pybullet as p
from src.v2.ball import (BALL_DYNAMICS, RHO, CD, RADIUS, A_CROSS, MASS, G,
                         step_aero)

OUT = os.path.join(ROOT, 'data', 'q3')
os.makedirs(OUT, exist_ok=True)
BALL_URDF = os.path.join(ROOT, 'src/v2/assets/ball/urdf/ball.urdf')
TABLE_URDF = os.path.join(ROOT, 'src/v2/assets/table/pingpong_table5.urdf')
DT = 1.0 / 1000.0
BETA = 0.5 * RHO * CD * A_CROSS / MASS
VT = np.sqrt(G / BETA)
TABLE_FIXED = dict(restitution=1.0, lateralFriction=0.1, rollingFriction=0.1,
                   spinningFriction=0.1)
SERVE = dict(start=np.array([0.355, 1.705, 0.58]),      # z 相对台面
             vel=np.array([0.0, -6.86, 0.11]))


def spawn(pb, cid, pos, vel):
    bid = pb.loadURDF(BALL_URDF, basePosition=pos.tolist(), physicsClientId=cid)
    pb.resetBaseVelocity(bid, vel.tolist(), [0, 0, 0], physicsClientId=cid)
    pb.changeDynamics(bid, -1, **BALL_DYNAMICS, physicsClientId=cid)
    pb.changeDynamics(bid, -1, ccdSweptSphereRadius=0.02, physicsClientId=cid)
    return bid


def pos_of(pb, cid, bid):
    return np.array(pb.getBasePositionAndOrientation(bid, physicsClientId=cid)[0])


def main():
    cid = p.connect(p.DIRECT)
    p.setTimeStep(DT, physicsClientId=cid)
    p.setAdditionalSearchPath(os.path.join(ROOT, '..', 'pybullet_data'))
    print('beta = %.5f /m   v_t = %.4f m/s   (rho=%.3f Cd=%.2f A=%.6f m=%.4f)' %
          (BETA, VT, RHO, CD, A_CROSS, MASS))

    # ---- B1 竖直自由落体(重力+风阻), 从 z0=5, 1 s ----
    p.setGravity(0, 0, -G, physicsClientId=cid)
    z0, dur, n = 5.0, 1.0, 1000
    bid = spawn(p, cid, np.array([0.0, 5.0, z0]), np.zeros(3))
    t, z, zp = np.arange(n) * DT, np.zeros(n), np.zeros(n)
    for k in range(n):
        step_aero(p, [bid], cid=cid)
        p.stepSimulation(physicsClientId=cid)
        t[k], z[k] = k * DT, pos_of(p, cid, bid)[2]
    p.removeBody(bid, physicsClientId=cid)
    zp = z0 - (VT ** 2 / G) * np.log(np.cosh(G * t / VT))
    err_v = z - zp
    print('vertical : max|z-za| = %.5f m @ t=%.3f   end err=%.5f' %
          (np.max(np.abs(err_v)), t[np.argmax(np.abs(err_v))], abs(err_v[-1])))

    # ---- B2 水平纯减速(无重力), v0=6.5 x̂, 1 s ----
    p.setGravity(0, 0, 0, physicsClientId=cid)
    v0 = 6.5
    bid = spawn(p, cid, np.array([0.0, 5.0, 3.0]), np.array([v0, 0, 0]))
    xa, x = np.zeros(n), np.zeros(n)
    for k in range(n):
        step_aero(p, [bid], cid=cid)
        p.stepSimulation(physicsClientId=cid)
        x[k] = pos_of(p, cid, bid)[0]
    p.removeBody(bid, physicsClientId=cid)
    xa = (1.0 / BETA) * np.log(1.0 + BETA * v0 * t)
    err_h = x - xa
    print('horiz    : max|x-xa| = %.5f m @ t=%.3f   end err=%.5f  x(1s)=%.3f' %
          (np.max(np.abs(err_h)), t[np.argmax(np.abs(err_h))], abs(err_h[-1]),
           x[-1]))

    # ---- C 风阻对落点影响: 固定发球 aero on/off ----
    table = p.loadURDF(TABLE_URDF, basePosition=[0, 0, 0], useFixedBase=True,
                       physicsClientId=cid)
    tn = {p.getJointInfo(table, i)[12].decode(): i
          for i in range(p.getNumJoints(table))}
    tlinks = {i for nm, i in tn.items() if nm.startswith('table_link')}
    for ln in tlinks:
        p.changeDynamics(table, ln, **TABLE_FIXED, physicsClientId=cid)
    p.setGravity(0, 0, -G, physicsClientId=cid)
    lands = {}
    for aero in (True, False):
        bid = spawn(p, cid,
                    np.array([SERVE['start'][0], SERVE['start'][1],
                              0.76 + SERVE['start'][2]]), SERVE['vel'])
        hit = None
        for k in range(int(3.0 / DT)):
            if aero:
                step_aero(p, [bid], cid=cid)
            p.stepSimulation(physicsClientId=cid)
            cs = [c for c in p.getContactPoints(bid, table, physicsClientId=cid)
                  if c[3] in tlinks or c[2] in tlinks]
            if cs:
                hit = pos_of(p, cid, bid).copy()
                hit_t = k * DT
                break
        p.removeBody(bid, physicsClientId=cid)
        lands[aero] = hit
        print('serve aero=%d: land=%s t=%.3f s' % (aero, np.round(hit, 4), hit_t))
    d_land = np.linalg.norm(lands[True] - lands[False])
    print('drag effect on landing: |d| = %.3f m  (Δy=%.3f)' %
          (d_land, lands[True][1] - lands[False][1]))
    np.savez(os.path.join(OUT, 'aero.npz'), t=t, z=z, za=zp, err_v=err_v,
             x=x, xa=xa, err_h=err_h, beta=BETA, vt=VT,
             land_on=lands[True], land_off=lands[False], serve=SERVE)
    print('saved', os.path.join(OUT, 'aero.npz'))


if __name__ == '__main__':
    main()
