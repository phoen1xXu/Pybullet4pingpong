"""报告五 第7章实验: κ/e 数据驱动重标定 + 输入噪声传播, 2026-08-29。

A) 400 发真值滚球, 收集每次触台前速度 v_in 与触台后首帧速度 v_out,
   e_i = -v_out_z/v_in_z, κ_i = |v_out_xy|/|v_in_xy|, 取中位数作标定值;
   用标定值构造 constants 副本, 复测核心格(风阻+RK4)第二落点误差前后对比;
B) 噪声传播: 预测输入位置注 σ_p 高斯噪声(0/1/2/5/10 mm)、速度注
   σ_v(0/0.02/0.05/0.1 m/s), 每档 200 发 × 5 噪声实现, 落点误差对噪声幅度曲线。
   噪音只加在预测器输入端, 环境观测管线口径不变。
输出: data/q5/recalib.npz。
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
sys.path.insert(0, os.path.join(ROOT, 'archives', 'arch_v1_single_arm'))

import q5_common as c5
from src.config import PhysicsConstants

OUT = os.path.join(ROOT, 'data', 'q5')
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(0)
SIGMA_P = np.array([0.0, 1.0, 2.0, 5.0, 10.0]) * 1e-3   # m
SIGMA_V = np.array([0.0, 0.02, 0.05, 0.1])               # m/s
N_REAL = 5


def main():
    cid, server, _ = c5.new_world()
    c = PhysicsConstants()
    starts, vels, targets, _ = c5.grid_batch(RNG)

    # ---- A1: 触台前后速度对 → e/κ ----
    truths = [c5.truth_roll(cid, server, s, v, want_landing2=True)
              for s, v in zip(starts, vels)]  # 弹跳窗指标需要真值轨迹延续过首落点
    e_all, k_all = [], []
    for tr in truths:
        if tr['v_in'] is None or tr['v_out'] is None:
            continue
        vin, vout = tr['v_in'], tr['v_out']
        if vin[2] < -0.5 and np.linalg.norm(vin[:2]) > 0.3:
            e_all.append(-vout[2] / vin[2])
            k_all.append(np.linalg.norm(vout[:2]) / np.linalg.norm(vin[:2]))
    e_all, k_all = np.array(e_all), np.array(k_all)
    e_m, k_m = np.median(e_all), np.median(k_all)
    print('e: 现行 0.90 → 实测中位 %.3f (p5-p95 %.3f-%.3f, n=%d)'
          % (e_m, np.percentile(e_all, 5), np.percentile(e_all, 95), len(e_all)))
    print('κ: 现行 0.76 → 实测中位 %.3f (p5-p95 %.3f-%.3f, n=%d)'
          % (k_m, np.percentile(k_all, 5), np.percentile(k_all, 95), len(k_all)))

    # ---- A2: 重标定后复测核心格(弹跳后 0.25s 轨迹误差, 弹跳参数的作用面) ----
    cc = PhysicsConstants()
    cc.TABLE_RESTITUTION = float(e_m)
    cc.TABLE_TANGENTIAL_RETENTION = float(k_m)
    preds_b = [c5.integrate_ball(c, s, v, None, 'rk4', dt=c5.DT)
               for s, v in zip(starts, vels)]
    preds_a = [c5.integrate_ball(cc, s, v, None, 'rk4', dt=c5.DT)
               for s, v in zip(starts, vels)]
    e_b = c5.bounce_window_err(preds_b, truths)
    e_a = c5.bounce_window_err(preds_a, truths)
    e_b, e_a = e_b[~np.isnan(e_b)], e_a[~np.isnan(e_a)]
    print('bounce-window err 现行 med %.1f mm | 重标定 med %.1f mm | 收敛 %d 发'
          % (c5.summary(e_b)[1] * 1000, c5.summary(e_a)[1] * 1000, len(e_b)))

    # ---- B: 噪声传播(现行配置) ----
    n_use = 200
    res_p, res_v = {}, {}
    rng2 = np.random.default_rng(11)
    for sp in SIGMA_P:
        per = []
        for i in range(n_use):
            tr = truths[i]
            ds = []
            for r in range(N_REAL):
                s_n = starts[i] + rng2.normal(0, sp, 3)
                pr = c5.integrate_ball(c, s_n, vels[i], None, 'rk4', dt=c5.DT)
                if pr['landing'] is not None and tr['landing'] is not None:
                    ds.append(np.linalg.norm(pr['landing'] - tr['landing'][:2]))
            if ds:
                per.append(np.mean(ds))
        res_p[sp] = np.array(per)
        print('sigma_p %.0f mm: land err mean/p95 %.1f / %.1f mm'
              % (sp * 1000, np.mean(res_p[sp]) * 1000, np.percentile(res_p[sp], 95) * 1000))
    for sv in SIGMA_V:
        per = []
        for i in range(n_use):
            tr = truths[i]
            ds = []
            for r in range(N_REAL):
                v_n = vels[i] + rng2.normal(0, sv, 3)
                pr = c5.integrate_ball(c, starts[i], v_n, None, 'rk4', dt=c5.DT)
                if pr['landing'] is not None and tr['landing'] is not None:
                    ds.append(np.linalg.norm(pr['landing'] - tr['landing'][:2]))
            if ds:
                per.append(np.mean(ds))
        res_v[sv] = np.array(per)
        print('sigma_v %.0f mm/s: land err mean/p95 %.1f / %.1f mm'
              % (sv * 1000, np.mean(res_v[sv]) * 1000, np.percentile(res_v[sv], 95) * 1000))

    np.savez(os.path.join(OUT, 'recalib.npz'),
             e_all=e_all, kappa_all=k_all, e_med=e_m, kappa_med=k_m,
             bounce_err_before=e_b, bounce_err_after=e_a,
             sigma_p=SIGMA_P, err_p_mean=np.array([np.mean(res_p[s]) for s in SIGMA_P]),
             err_p_p95=np.array([np.percentile(res_p[s], 95) for s in SIGMA_P]),
             sigma_v=SIGMA_V, err_v_mean=np.array([np.mean(res_v[s]) for s in SIGMA_V]),
             err_v_p95=np.array([np.percentile(res_v[s], 95) for s in SIGMA_V]))
    print('saved', os.path.join(OUT, 'recalib.npz'))


if __name__ == '__main__':
    main()