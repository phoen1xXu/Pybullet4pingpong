"""报告五 §5.4 探针: 真值侧积分方案判别与地板相位归因, 2026-08-30。

A) 方案判别: 滚一发代表球, 步间位移有限差分对步初速度 v_n 与步末速度 v_{n+1}:
   半隐式欧拉判据为 FD == v_{n+1} 逐位; 同力模型欧拉预测器速度与真值逐位比对。
B) 相位归因: 以与引擎同构的半隐式方案构造预测器, 400 发网格批量测首落点误差:
   若 13.9 mm 地板源自积分方案相位, 该预测器误差应近零(对照 欧拉 23.5 / RK4 13.9 mm)。
输出: data/q5/engine_probe.npz。
"""
import os
import sys

import numpy as np
import pybullet as p

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
sys.path.insert(0, os.path.join(ROOT, 'archives', 'arch_v1_single_arm'))

import q5_common as c5
from src.config import PhysicsConstants

OUT = os.path.join(ROOT, 'data', 'q5')
os.makedirs(OUT, exist_ok=True)


def main():
    cid, server, _ = c5.new_world()
    c = PhysicsConstants()

    # ---- A 单发方案判别 ----
    start, vel = [0.0, 1.15, 1.0], [0.0, -3.36, 2.52]
    ball = server.serve(start, vel)
    poss, vels = [np.array(start, float)], []
    for k in range(200):
        server.update_aerodynamics()
        vels.append(np.array(p.getBaseVelocity(ball, physicsClientId=cid)[0]).copy())
        p.stepSimulation(physicsClientId=cid)
        poss.append(np.array(p.getBasePositionAndOrientation(ball, physicsClientId=cid)[0]))
    poss = np.array(poss)
    vels = np.array(vels)
    fd = np.diff(poss, axis=0) / c5.DT
    fd_vs_vn = float(np.abs(fd - vels).max())
    fd_vs_vn1 = float(np.abs(fd[:-1] - vels[1:]).max())
    pp, vv = np.array(start, float), np.array(vel, float)
    euler_vel_maxdiff = 0.0
    for k in range(120):
        euler_vel_maxdiff = max(euler_vel_maxdiff, float(np.abs(vv - vels[k]).max()))
        pp, vv = c5.step_once('euler', c, pp, vv, None, c5.DT)
    server.remove_ball(ball)

    # ---- B 半隐式预测器 400 发首落点 ----
    starts, vels_b, _, _ = c5.grid_batch(np.random.default_rng(0))
    truths = [c5.truth_roll(cid, server, s, v) for s, v in zip(starts, vels_b)]
    errs = []
    for s, v, tr in zip(starts, vels_b, truths):
        pos, vel_ = np.array(s, float), np.array(v, float)
        t, land = 0.0, None
        while t < 3.0 and land is None:
            vn = vel_ + c5.DT * c5.accel(c, vel_, None)   # 半隐式: 先速度
            pn = pos + c5.DT * vn                          # 后位置(步末速度)
            bot_c, bot_n = pos[2] - c5.BALL_R, pn[2] - c5.BALL_R
            if bot_n <= c5.TABLE_Z < bot_c:
                sfrac = (c5.TABLE_Z - bot_c) / (bot_n - bot_c)
                land = (pos + sfrac * (pn - pos))[:2]
            pos, vel_, t = pn, vn, t + c5.DT
        if land is not None and tr['landing'] is not None:
            errs.append(float(np.linalg.norm(land - tr['landing'][:2])))
    semi_land_err = np.array(errs)

    np.savez(os.path.join(OUT, 'engine_probe.npz'),
             fd_vs_vn=fd_vs_vn, fd_vs_vn1=fd_vs_vn1,
             euler_vel_maxdiff=euler_vel_maxdiff, semi_land_err=semi_land_err)
    s = c5.summary(semi_land_err) * 1000
    print('\r%.2e %.2e %.2e | semi land mm [%.3f %.3f %.3f] n=%d'
          % (fd_vs_vn, fd_vs_vn1, euler_vel_maxdiff, s[0], s[1], s[2], len(errs)))


if __name__ == '__main__':
    main()
