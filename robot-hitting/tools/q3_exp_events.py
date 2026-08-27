"""报告三 E3: 事件判定实验(4.3/5.1/7.1/7.3), 2026-08-27。

全部用真实裁判(env 同款 Referee 类)作事件分类口径。

(a) 球-台接触寿命分布 + 裁判采样窗口对照: N=40 次 6.5 m/s 级撞击(重力+风阻),
    记录接触子步数/冲击速度; 对照"每步调用 ref.step(1ms 裁判)" vs "每 10 步调用
    一次(10ms 聚合旧裁判)"的 TABLE_ARM 事件检出率——漏检修复前的决定性复现。
(b) 隧道判据对照: 正击网 @6.5 m/s(无重力 1D 几何判据), 1/240 s 无 CCD(旧口径)
    vs 1 ms+CCD(现行) 各 N=20: NET 事件检出率/穿网率。
(c) CCD 首触穿透定量(1 ms 档): NET 事件时刻的重叠深度(mm)。
输出: data/q3/events.npz。
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import pybullet as p
from src.v2.ball import BALL_DYNAMICS, step_aero
from src.v2.referee import Referee

OUT = os.path.join(ROOT, 'data', 'q3')
os.makedirs(OUT, exist_ok=True)
BALL_URDF = os.path.join(ROOT, 'src/v2/assets/ball/urdf/ball.urdf')
TABLE_URDF = os.path.join(ROOT, 'src/v2/assets/table/pingpong_table5.urdf')
TABLE_FIXED = dict(restitution=1.0, lateralFriction=0.1, rollingFriction=0.1,
                   spinningFriction=0.1)
NET_FIXED = dict(restitution=0.2, lateralFriction=0.5, spinningFriction=0.1)
G = 9.81
DT = 1.0 / 1000.0
N_DROP = 40
N_NET = 20
SEED = 20260827


def spawn(pb, cid, pos, vel, ccd=0.02):
    bid = pb.loadURDF(BALL_URDF, basePosition=pos.tolist(), physicsClientId=cid)
    pb.resetBaseVelocity(bid, vel.tolist(), [0, 0, 0], physicsClientId=cid)
    pb.changeDynamics(bid, -1, **BALL_DYNAMICS, physicsClientId=cid)
    if ccd:
        pb.changeDynamics(bid, -1, ccdSweptSphereRadius=ccd, physicsClientId=cid)
    return bid


def main():
    cid = p.connect(p.DIRECT)
    p.setTimeStep(DT, physicsClientId=cid)
    table = p.loadURDF(TABLE_URDF, basePosition=[0, 0, 0], useFixedBase=True,
                       physicsClientId=cid)
    tn = {p.getJointInfo(table, i)[12].decode(): i
          for i in range(p.getNumJoints(table))}
    tlinks = {i for nm, i in tn.items() if nm.startswith('table_link')}
    for ln in tlinks:
        p.changeDynamics(table, ln, **TABLE_FIXED, physicsClientId=cid)
    nlink = tn['net_link']
    p.changeDynamics(table, nlink, **NET_FIXED, physicsClientId=cid)
    tl = tn['table_link_2']          # 本方半台 y∈[-1.37,0](TABLE_ARM 侧)
    tlo, thi = p.getAABB(table, tl, physicsClientId=cid)
    tC = np.array([(tlo[0] + thi[0]) / 2, (tlo[1] + thi[1]) / 2, thi[2]])
    nlo, nhi = p.getAABB(table, nlink, physicsClientId=cid)
    nC = (np.array(nlo) + np.array(nhi)) / 2
    n_half = (nhi[1] - nlo[1]) / 2
    r_eff = 0.023

    # ---- (a) 接触寿命 + 采样窗对照(真实裁判) ----
    rng = np.random.default_rng(SEED)
    p.setGravity(0, 0, -G, physicsClientId=cid)
    life, impacts = [], []
    det1, det10 = 0, 0
    for _ in range(N_DROP):
        x = tC[0] + rng.uniform(-0.3, 0.3)
        y = tC[1] + rng.uniform(-0.4, 0.4)
        bid = spawn(p, cid, np.array([x, y, tC[2] + 0.30]),
                    np.array([0.0, 0.0, -6.3]))
        ref1 = Referee(p, table, -1, None, cid=cid)      # 每步采样
        ref10 = Referee(p, table, -1, None, cid=cid)     # 每 10 步采样
        steps, first_v = 0, None
        for k in range(int(1.0 / DT)):
            step_aero(p, [bid], cid=cid)
            p.stepSimulation(physicsClientId=cid)
            cs = [c for c in p.getContactPoints(bid, table, physicsClientId=cid)
                  if c[2] in tlinks]
            if cs:
                if first_v is None:
                    first_v = np.linalg.norm(
                        p.getBaseVelocity(bid, physicsClientId=cid)[0])
                steps += 1
            if 'TABLE_ARM' in ref1.step(bid):
                det1 += 1
            if k % 10 == 0 and 'TABLE_ARM' in ref10.step(bid):
                det10 += 1
            if first_v is not None and steps and not cs:
                break
        p.removeBody(bid, physicsClientId=cid)
        life.append(steps * DT * 1000)
        impacts.append(first_v)
    life, impacts = np.array(life), np.array(impacts)
    print('(a) contact life ms : mean=%.2f median=%.2f max=%.2f' %
          (life.mean(), np.median(life), life.max()))
    print('(a) impact speed m/s: mean=%.3f' % impacts.mean())
    print('(a) TABLE_ARM detect 1ms=%d/%d  10ms=%d/%d (%.0f%%)' %
          (det1, N_DROP, det10, N_DROP, 100.0 * det10 / N_DROP))
    p.setGravity(0, 0, 0, physicsClientId=cid)

    # ---- (b/c) 隧道判据对照(真实裁判 NET 事件; 无重力 1D 几何) ----
    results = {}
    for V in (6.5, 9.4):
      for tag, dt, ccd in [('1_240_noCCD', 1.0 / 240.0, 0.0),
                           ('1ms_CCD', DT, 0.02)]:
        p.setTimeStep(dt, physicsClientId=cid)
        rng = np.random.default_rng(SEED)
        hits, thru, overlap = 0, 0, []
        for _ in range(N_NET):
            x = nC[0] + rng.uniform(-0.05, 0.05)
            z = nC[2] + rng.uniform(-0.01, 0.01)
            bid = spawn(p, cid, np.array([x, nC[1] - 0.8, z]),
                        np.array([0.0, V, 0.0]), ccd=ccd)
            ref = Referee(p, table, -1, None, cid=cid)
            hit, crossed = False, False
            for _ in range(int(0.6 / dt)):
                p.stepSimulation(physicsClientId=cid)
                ev = ref.step(bid)
                if 'NET' in ev:
                    hit = True
                    yb = p.getBasePositionAndOrientation(
                        bid, physicsClientId=cid)[0][1]
                    overlap.append(r_eff + n_half - abs(yb - nC[1]))
                    break
                yb = p.getBasePositionAndOrientation(
                    bid, physicsClientId=cid)[0][1]
                if yb > nC[1] + r_eff + n_half + 0.005:
                    crossed = True
                    break
            p.removeBody(bid, physicsClientId=cid)
            hits += int(hit)
            thru += int(crossed and not hit)
        key = f'V{V}_{tag}'
        results[key] = dict(det=hits, thru=thru,
                            ov=np.array(overlap) * 1000 if overlap else np.array([]))
        print('(b) V=%-4s %-12s NET det=%d/%d  tunnel=%d/%d  overlap mm=%s' %
              (V, tag, hits, N_NET, thru, N_NET,
               np.round(results[key]['ov'], 2) if overlap else '-'))
    p.setTimeStep(DT, physicsClientId=cid)
    np.savez(os.path.join(OUT, 'events.npz'), life_ms=life, impacts=impacts,
             detect_1ms=det1, detect_10ms=det10, n_drop=N_DROP,
             n_net=N_NET, net=nC, net_half_thick=n_half, r_eff=r_eff,
             **{f'{k}_det': v['det'] for k, v in results.items()},
             **{f'{k}_thru': v['thru'] for k, v in results.items()},
             **{f'{k}_ov': v['ov'] for k, v in results.items()})
    print('saved', os.path.join(OUT, 'events.npz'))


if __name__ == '__main__':
    main()
