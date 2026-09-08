"""报告四 第3章实验: 仿真保真度(风阻/多弹跳能量衰减), 2026-08-29。

A) 有无风阻轨迹对比: 同一初速两条预测轨迹(风阻开/关)叠画素材;
B) 弹道反解发球落点偏移统计: 反解按无阻力假设, 仿真开风阻后实际落点与
   目标落点之差 = 风阻影响量化(100 发);
C) 多弹跳能量衰减: 竖直落球连弹, 峰值高度序列对理论衰减线(e=0.953/0.90
   两条), 并从峰值序列反测 e 与报告三落高法互证。
输出: data/q4/fidelity.npz。
"""
import os
import sys

import numpy as np
import pybullet as p

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
sys.path.insert(0, os.path.join(ROOT, 'archives', 'arch_v1_single_arm'))

import q4_common as c5
from src.config import PhysicsConstants

OUT = os.path.join(ROOT, 'data', 'q4')
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(0)


def multi_bounce_roll(cid, server, table_id, start, vel, max_steps=2400):
    """连弹滚球: 返回接触时刻/位置序列与各次飞行峰值高度序列。

    以"接触刚出现"为一次弹跳事件(快球步内弹起也可捕获), 静置接触不重复计数。
    """
    ball = server.serve(start, vel)
    hit_z = c5.TABLE_Z + c5.BALL_R
    prev = np.array(start, float)
    contacts, peaks = [], [float(start[2])]
    cur_peak = float(start[2])
    prev_contact = False
    for k in range(max_steps):
        server.update_aerodynamics()
        p.stepSimulation(physicsClientId=cid)
        cur = np.array(p.getBasePositionAndOrientation(ball, physicsClientId=cid)[0])
        cur_peak = max(cur_peak, cur[2])
        crossed = prev[2] > hit_z >= cur[2]
        contacted = len(p.getContactPoints(ball, table_id, physicsClientId=cid)) > 0
        if crossed or (contacted and not prev_contact and (cur[2] - prev[2]) < 0):
            # 纯接触分支要求仍在下降(接触检测滞后一帧, 弹起帧 vz>0 会重复计数)
            s = (hit_z - prev[2]) / (cur[2] - prev[2]) if crossed else 0.5
            contacts.append((k + s) * c5.DT)
            peaks.append(cur_peak)
            cur_peak = cur[2]
            prev_contact = True  # 本帧已计数, 防下一帧重复触发
        if cur[2] < 0.4 and len(contacts) >= 2 and k * c5.DT - contacts[-1] > 0.8:
            break  # 静置/滚离, 不再产生可测回弹
        prev_contact = contacted
        prev = cur
    server.remove_ball(ball)
    return np.array(contacts), np.array(peaks)


def main():
    c = PhysicsConstants()
    cid, server, table_id = c5.new_world()

    # ---- A: 有无风阻轨迹对(预测侧, 同一初速) ----
    start = np.array([0.0, 1.15, 1.0])
    vel = c5.solve_serve(start, np.array([0.0, -0.70]))
    omega = None
    c_nodrag = PhysicsConstants()
    c_nodrag.DRAG_COEFFICIENT = 0.0
    pr_on = c5.integrate_ball(c, start, vel, omega, method='rk4', dt=c5.DT)
    pr_off = c5.integrate_ball(c_nodrag, start, vel, omega, method='rk4', dt=c5.DT)
    traj_on = pr_on['traj']
    traj_off = pr_off['traj']
    print('aero on/off land:', np.round(pr_on['landing'], 4), np.round(pr_off['landing'], 4))

    # ---- B: 弹道反解发球落点偏移(真值侧, 风阻开) ----
    starts, vels, targets, _ = c5.grid_batch(RNG, spin=None)
    rng = np.random.default_rng(3)
    idx = rng.choice(len(starts), 100, replace=False)
    off, dxy = [], []
    for i in idx:
        tr = c5.truth_roll(cid, server, starts[i], vels[i])
        if tr['landing'] is not None:
            d = tr['landing'][:2] - targets[i]
            off.append(np.linalg.norm(d))
            dxy.append(d)
    off = np.array(off)
    dxy = np.array(dxy)
    print('serve offset [mm] mean/med/p95:', np.round(off * 1000, 1))
    print('delta xy mean [mm]:', np.round(dxy.mean(axis=0) * 1000, 1))
    big = np.where(off > 0.5)[0]
    for j in big:
        print('OUTLIER idx %d start=%s target=%s off=%.2f d=%s'
              % (j, np.round(starts[idx[j]], 3), np.round(targets[idx[j]], 3),
                 off[j], np.round(dxy[j], 3)))

    # ---- C: 多弹跳能量衰减 ----
    start_b = np.array([0.0, -0.5, 1.2])  # y=-0.5 避开球网线(y=0)
    contacts, peaks = multi_bounce_roll(cid, server, table_id, start_b, np.zeros(3))
    if len(peaks) < 3:
        contacts, peaks = multi_bounce_roll(cid, server, table_id,
                                            np.array([0.0, -0.5, 1.8]), np.zeros(3))
    if len(peaks) < 2:
        raise RuntimeError('多弹跳实验未捕获到弹跳')
    # 尾段微弹跳(回弹 <2cm)是接触抖动伪影, 只保留干净回弹链; 首个元素是初始下落段,
    # 不属衰减链, 一并丢弃(bl: 弹跳 n 后的飞行峰值, n>=1)
    keep = np.where(peaks > 0.805)[0]
    peaks = peaks[keep][1:]
    contacts = contacts[np.maximum(keep - 1, 0)[1:]] if len(contacts) >= 2 else contacts
    e_ratio = np.sqrt(peaks[1:] / np.maximum(peaks[:-1], 1e-9))
    e_ref_meas = 0.953   # 报告三 §4.2 台面 e_eff 实测(三带均线)
    e_ref_pred = 0.90    # 预测器 TABLE_RESTITUTION
    n = len(peaks)
    nn = max(n - 1, 1)
    line_meas = peaks[0] * e_ref_meas ** (2 * np.arange(nn))
    line_pred = peaks[0] * e_ref_pred ** (2 * np.arange(nn))
    print('bounces:', n, '  peaks:', np.round(peaks, 3))
    print('e_ratio median:', round(np.median(e_ratio), 3))

    np.savez(os.path.join(OUT, 'fidelity.npz'),
             serve_start=start, serve_vel=vel,
             traj_on=traj_on, traj_off=traj_off,
             land_on=pr_on['landing'], land_off=pr_off['landing'],
             starts=starts[idx], vels=vels[idx], targets=targets[idx],
             off=off, dxy=dxy,
             contacts=contacts, peaks=peaks, e_ratio=e_ratio,
             e_ref_meas=e_ref_meas, e_ref_pred=e_ref_pred,
             line_meas=line_meas, line_pred=line_pred[:n - 1])
    print('saved', os.path.join(OUT, 'fidelity.npz'))


if __name__ == '__main__':
    main()