"""报告三 E5: 发球分布验证(§5.3/§7.2), 2026-08-27。口径=env 同款预滚+裁判。

(a) σ/箱宽比扫描: div ∈ {7,8,10} × n=300, 预滚至首个事件, 过网失败率
    = 首触非 TABLE_ARM(坏球语义: NET/GROUND/TABLE_OPP/ROBOT_BODY)——复现
    "div=10 → 0.00%、div=8 压线 1.00%" 记录;
(b) 落点包络内比例: (a) 有效发球(d=10)首个 TABLE_ARM 触点的 (x,y) 落在
    [0.18,0.42]×[−0.73,−0.37] 内的比例——复现 87.9% @n=298 记录;
(c) 拒绝采样统计(d=10): 每次有效发球的尝试次数(1=首样本即过网失败,
    2+≈重采), 报告尝试次数分布与最坏尝试数;
(d) velocity_offset 档: 12 seed × 20 样本, 首样本接受率(=0 重采比例)。
2026-09-11 补录: div=10 基线样本同录 240 Hz 轨迹(scan[10][4])与触台后
一段(scan[10][5], 至下一事件或 0.35 s), 供图 5-3 轨迹投影叠加; 落点/率值
经复现校验与原档逐项一致才覆写。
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

    def preflight(start_rel, vel, div, record=False):
        """预滚样本到首个事件; 返回 (首触事件, 触点击球位置, 轨迹, 触台后轨迹)。
        div 仅用于标识; 采样由调用方完成。record=True 时同录 240 Hz 轨迹
        (每 4 个 1 ms 子步取一点, 首触点收尾), 并续录触台后一段(至下一
        裁判事件或 0.35 s 截断), 供图 5-3 渲染反弹段。"""
        bid = p.loadURDF(BALL_URDF,
                         basePosition=[float(start_rel[0]), float(start_rel[1]),
                                       TABLE_TOP_Z + float(start_rel[2])],
                         physicsClientId=cid)
        p.resetBaseVelocity(bid, vel.tolist(), [0, 0, 0], physicsClientId=cid)
        p.changeDynamics(bid, -1, **BALL_DYNAMICS, physicsClientId=cid)
        p.changeDynamics(bid, -1, ccdSweptSphereRadius=0.02, physicsClientId=cid)
        first, pos, traj = None, None, []
        for k in range(int(2.0 / DT)):
            step_aero(p, [bid], cid=cid)
            p.stepSimulation(physicsClientId=cid)
            if record and k % 4 == 0:
                traj.append(p.getBasePositionAndOrientation(
                    bid, physicsClientId=cid)[0])
            ev = ref.step(bid)
            if ev:
                first = ev[0]
                pos = np.array(p.getBasePositionAndOrientation(
                    bid, physicsClientId=cid)[0])
                break
        traj_post = []
        if record and first is not None:
            for k2 in range(int(0.35 / DT)):
                step_aero(p, [bid], cid=cid)
                p.stepSimulation(physicsClientId=cid)
                if k2 % 4 == 0:
                    traj_post.append(p.getBasePositionAndOrientation(
                        bid, physicsClientId=cid)[0])
                if ref.step(bid):
                    traj_post.append(p.getBasePositionAndOrientation(
                        bid, physicsClientId=cid)[0])
                    break
            traj_post.insert(0, pos)       # 段头=首触点, 与主轨迹共点
        p.removeBody(bid, physicsClientId=cid)
        return (first, pos, np.array(traj) if record else None,
                np.array(traj_post) if record else None)

    def valid_attempt(d, shape, div, record=False):
        """拒绝采样: 预滚至首触=TABLE_ARM, 记录尝试次数与各次坏球种类。"""
        for att in range(1, MAX_ATT + 1):
            start, vel = sample_serve(d, shape=shape)
            kind, pos, traj, traj_post = preflight(start, vel, div, record=record)
            if kind == 'TABLE_ARM':
                return att, start, vel, pos, traj, traj_post
            kinds[div].append(kind)
        return MAX_ATT + 1, start, vel, pos, traj, traj_post   # 兜底(联合概率~0)

    # ---- (a)+(b)+(c): baseline 三档 σ 扫描 ----
    d = DISTRIBUTIONS['baseline']
    scan, env, kinds = {}, {}, {}
    for div in (7, 8, 10):
        ballmod.GAUSS_SIGMA_DIV = float(div)
        kinds[div] = []
        np.random.seed(SEED)
        bad, atts, lands, trajs, trajs_post = 0, [], [], [], []
        for _ in range(N):
            att, start, vel, pos, traj, traj_post = valid_attempt(
                d, 'gauss', div, record=(div == 10))
            bad += int(att > 1)                    # 需要重采 = 该样本曾坏球
            atts.append(att)
            if att == 1:
                lands.append(pos)
                if div == 10:
                    trajs.append(traj)
                    trajs_post.append(traj_post)
        lands = np.array(lands)
        fail_rate = 100.0 * np.sum(np.array(atts) > 1) / N
        lo_x, hi_x = d['land_x']
        lo_y, hi_y = d['land_y']
        in_env = (np.sum((lands[:, 0] >= lo_x) & (lands[:, 0] <= hi_x) &
                         (lands[:, 1] >= lo_y) & (lands[:, 1] <= hi_y))
                  if len(lands) else 0)
        scan[div] = dict(fail_pct=fail_rate, atts=np.array(atts), lands=lands,
                         n_land=len(lands),
                         env_pct=100.0 * in_env / max(1, len(lands)),
                         trajs=(np.array(trajs, dtype=object) if div == 10
                                else None),
                         trajs_post=(np.array(trajs_post, dtype=object)
                                     if div == 10 else None))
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
            att, start, vel, pos, _tr, _tp = valid_attempt(dv, 'gauss', 100)
            vo_atts.append(att)
    vo_atts = np.array(vo_atts)
    print('(d) velocity_offset: 首样本接受率=%.1f%% (n=%d, att mean=%.3f max=%d)'
          % (100.0 * np.mean(vo_atts == 1), len(vo_atts), vo_atts.mean(),
             vo_atts.max()))
    print('(d) velocity_offset: 坏球种类=%s' % dict(Counter(kinds[100])))
    # ---- 复现校验: lands/fail/env/vo_atts 与在档 npz 逐项一致才允许覆写 ----
    prev_path = os.path.join(OUT, 'serve_dist.npz')
    if os.path.exists(prev_path):
        prev = np.load(prev_path, allow_pickle=True)
        ok = True
        for div in (7, 8, 10):
            po, no = prev['scan'].item()[div], scan[div]
            ok &= (po[0] == no['fail_pct'] and po[3] == no['env_pct']
                   and po[1].shape == no['atts'].shape
                   and np.array_equal(po[1], no['atts'])
                   and po[2].shape == no['lands'].shape
                   and np.allclose(po[2], no['lands']))
        ok &= np.array_equal(prev['vo_atts'], vo_atts)
        if not ok:
            print('REPRO CHECK FAILED: 与在档 serve_dist.npz 不一致, 不覆写')
            sys.exit(1)
        print('repro check OK: lands/fail/env/vo_atts 与在档 npz 逐项一致')
    np.savez(os.path.join(OUT, 'serve_dist.npz'),
             scan={k: (v['fail_pct'], v['atts'], v['lands'], v['env_pct'],
                       v['trajs'], v['trajs_post'])
                   for k, v in scan.items()},
             vo_atts=vo_atts, seed=SEED, n=N)
    print('saved', os.path.join(OUT, 'serve_dist.npz'))


if __name__ == '__main__':
    main()
