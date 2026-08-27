"""报告三 E5: 发球分布验证(§5.3/§7.2), 2026-08-27。口径=env 同款预滚+裁判。

(a) σ/箱宽比扫描: div ∈ {7,8,10} × n=300, 预滚至首个事件, 过网失败率
    = 首触非 TABLE_ARM(坏球语义: NET/GROUND/TABLE_OPP/ROBOT_BODY)——复现
    "div=10 → 0.00%、div=8 压线 1.00%" 记录;
(b) 落点包络内比例: (a) 有效发球(d=10)首个 TABLE_ARM 触点的 (x,y) 落在
    [0.18,0.42]×[−0.73,−0.37] 内的比例——复现 87.9% @n=298 记录;
(c) 拒绝采样统计(d=10): 每次有效发球的尝试次数(1=首样本即过网失败,
    2+≈重采), 报告尝试次数分布与最坏尝试数;
(d) velocity_offset 档: 12 seed × 20 样本, 首样本接受率(=0 重采比例)。
输出: data/q3/serve_dist.npz。
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import pybullet as p
import src.v2.ball as ballmod
from src.v2.ball import (BALL_DYNAMICS, TABLE_TOP_Z, DISTRIBUTIONS,
                         sample_serve, step_aero)
from src.v2.referee import Referee

OUT = os.path.join(ROOT, 'data', 'q3')
os.makedirs(OUT, exist_ok=True)
BALL_URDF = os.path.join(ROOT, 'src/v2/assets/ball/urdf/ball.urdf')
TABLE_URDF = os.path.join(ROOT, 'src/v2/assets/table/pingpong_table5.urdf')
TABLE_FIXED = dict(restitution=1.0, lateralFriction=0.1, rollingFriction=0.1,
                   spinningFriction=0.1)
DT = 1.0 / 1000.0
SEED = 20260827
N = 300
MAX_ATT = 10


def main():
    cid = p.connect(p.DIRECT)
    p.setTimeStep(DT, physicsClientId=cid)
    p.setGravity(0, 0, -9.81, physicsClientId=cid)
    table = p.loadURDF(TABLE_URDF, basePosition=[0, 0, 0], useFixedBase=True,
                       physicsClientId=cid)
    tn = {p.getJointInfo(table, i)[12].decode(): i
          for i in range(p.getNumJoints(table))}
    tlinks = {i for nm, i in tn.items() if nm.startswith('table_link')}
    for ln in tlinks:
        p.changeDynamics(table, ln, **TABLE_FIXED, physicsClientId=cid)
    ref = Referee(p, table, -1, None, cid=cid)

    def preflight(start_rel, vel, div):
        """预滚样本到首个事件; 返回 (首触事件, 触点击球位置, 尝试序)≈(kind, pos, att)。
        div 仅用于标识; 采样由调用方完成。"""
        bid = p.loadURDF(BALL_URDF,
                         basePosition=[float(start_rel[0]), float(start_rel[1]),
                                       TABLE_TOP_Z + float(start_rel[2])],
                         physicsClientId=cid)
        p.resetBaseVelocity(bid, vel.tolist(), [0, 0, 0], physicsClientId=cid)
        p.changeDynamics(bid, -1, **BALL_DYNAMICS, physicsClientId=cid)
        p.changeDynamics(bid, -1, ccdSweptSphereRadius=0.02, physicsClientId=cid)
        first, pos = None, None
        for k in range(int(2.0 / DT)):
            step_aero(p, [bid], cid=cid)
            p.stepSimulation(physicsClientId=cid)
            ev = ref.step(bid)
            if ev:
                first = ev[0]
                pos = np.array(p.getBasePositionAndOrientation(
                    bid, physicsClientId=cid)[0])
                break
        p.removeBody(bid, physicsClientId=cid)
        return first, pos

    def valid_attempt(d, shape, div):
        """拒绝采样: 预滚至首触=TABLE_ARM, 记录尝试次数与各次坏球种类。"""
        for att in range(1, MAX_ATT + 1):
            start, vel = sample_serve(d, shape=shape)
            kind, pos = preflight(start, vel, div)
            if kind == 'TABLE_ARM':
                return att, start, vel, pos
            kinds[div].append(kind)
        return MAX_ATT + 1, start, vel, pos      # 兜底: 末样本(联合概率~0)

    # ---- (a)+(b)+(c): baseline 三档 σ 扫描 ----
    d = DISTRIBUTIONS['baseline']
    scan, env, kinds = {}, {}, {}
    for div in (7, 8, 10):
        ballmod.GAUSS_SIGMA_DIV = float(div)
        kinds[div] = []
        np.random.seed(SEED)
        bad, atts, lands = 0, [], []
        for _ in range(N):
            att, start, vel, pos = valid_attempt(d, 'gauss', div)
            bad += int(att > 1)                    # 需要重采 = 该样本曾坏球
            atts.append(att)
            if att == 1:
                lands.append(pos)
        lands = np.array(lands)
        fail_rate = 100.0 * np.sum(np.array(atts) > 1) / N
        lo_x, hi_x = d['land_x']
        lo_y, hi_y = d['land_y']
        in_env = (np.sum((lands[:, 0] >= lo_x) & (lands[:, 0] <= hi_x) &
                         (lands[:, 1] >= lo_y) & (lands[:, 1] <= hi_y))
                  if len(lands) else 0)
        scan[div] = dict(fail_pct=fail_rate, atts=np.array(atts), lands=lands,
                         n_land=len(lands),
                         env_pct=100.0 * in_env / max(1, len(lands)))
        print('(a) div=%2d: 过网失败(重采)率=%.2f%%  n_first=%d  att mean=%.3f max=%d'
              % (div, fail_rate, len(lands), np.mean(atts), max(atts)))
        from collections import Counter
        print('(a) div=%2d: 坏球种类=%s' % (div, dict(Counter(kinds[div]))))
        print('(b) div=%2d: 落点包络内=%.1f%% (n=%d)' %
              (div, scan[div]['env_pct'], len(lands)))

    # ---- (d) velocity_offset 档 ----
    dv = DISTRIBUTIONS['velocity_offset']
    ballmod.GAUSS_SIGMA_DIV = 10.0
    kinds[100] = []
    np.random.seed(SEED)
    vo_atts = []
    for s in range(12):
        for _ in range(20):
            att, start, vel, pos = valid_attempt(dv, 'gauss', 100)
            vo_atts.append(att)
    vo_atts = np.array(vo_atts)
    print('(d) velocity_offset: 首样本接受率=%.1f%% (n=%d, att mean=%.3f max=%d)'
          % (100.0 * np.mean(vo_atts == 1), len(vo_atts), vo_atts.mean(),
             vo_atts.max()))
    print('(d) velocity_offset: 坏球种类=%s' % dict(Counter(kinds[100])))
    np.savez(os.path.join(OUT, 'serve_dist.npz'),
             scan={k: (v['fail_pct'], v['atts'], v['lands'], v['env_pct'])
                   for k, v in scan.items()},
             vo_atts=vo_atts, seed=SEED, n=N)
    print('saved', os.path.join(OUT, 'serve_dist.npz'))


if __name__ == '__main__':
    main()
