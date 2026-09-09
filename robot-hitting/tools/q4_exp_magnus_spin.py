"""报告四 Magnus 强旋外推复跑(2026-09-09 第三轮评审批注响应): 旋度批次落点贡献对 (自旋, 系数) 的实测。

口径与 q4_exp_pred_matrix 旋度子批次完全一致: 同一 100 发旋度批次(种子 7, ω_x 环形指派),
Magnus 项对落点的贡献 = 同批预测中 风阻+Magnus 与 仅风阻 的落点之差(中位)。
- 自旋档: ±50(现行批次基线, 应复现已发布 6.5 mm) / ±150 / ±628 rad/s
  (628 rad/s = 文献弧圈条件 100 rps, Inaba 2017 实验条件, q4_literature.md §2.3);
- 系数档: 1e-6 kg(现行) / 1.2e-5 kg(文献等效带上限, q4_literature.md §2.5 换算端点)。
背景: 展望旧句"系数约十倍与 150 rad/s 强旋推算 6–10 厘米"与 §6.1 实测线性度矛盾
(线性应为 6.5 mm × 10 × 3 ≈ 195 mm), 本实验以实测数字替换推算。
输出: data/q4/magnus_spin.npz
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
sys.path.insert(0, os.path.join(ROOT, 'archives', 'arch_v1_single_arm'))

import q4_common as c5
from src.config import PhysicsConstants

OUT = os.path.join(ROOT, 'data', 'q4')
os.makedirs(OUT, exist_ok=True)

OMEGAS = [50.0, 150.0, 628.0]
COEFS = [1.0e-6, 1.2e-5]


def main():
    # 与 pred_matrix 旋度子批次同源: 种子 7, spin='const' 环形 ±50, 取前 100 发
    starts, vels, _, angs50 = c5.grid_batch(np.random.default_rng(7), spin='const')
    starts, vels, angs50 = starts[:100], vels[:100], angs50[:100].copy()

    contrib = {}
    for w in OMEGAS:
        angs = angs50.copy()
        angs[:, 0] *= w / 50.0
        for cm in COEFS:
            c = PhysicsConstants()
            c.MAGNUS_COEFFICIENT = cm
            pm = np.array([c5.integrate_ball(c, s, v, a, 'rk4', dt=c5.DT)['landing']
                           for s, v, a in zip(starts, vels, angs)]).astype(float)
            pd = np.array([c5.integrate_ball(c, s, v, None, 'rk4', dt=c5.DT)['landing']
                           for s, v in zip(starts, vels)]).astype(float)
            d = np.linalg.norm(pm - pd, axis=1)
            contrib['w%d_c%.1e' % (int(w), cm)] = d
            print('omega=%d coef=%.1e: contrib med %.2f mm  (mean %.2f p95 %.2f, n=%d)'
                  % (int(w), cm, np.median(d) * 1000, d.mean() * 1000,
                     np.percentile(d, 95) * 1000, d.size))

    arr = {'omegas': np.array(OMEGAS), 'coefs': np.array(COEFS)}
    for k, v in contrib.items():
        arr['contrib_' + k] = v
        arr['med_' + k] = np.array([np.median(v)])
    np.savez(os.path.join(OUT, 'magnus_spin.npz'), **arr)
    print('saved', os.path.join(OUT, 'magnus_spin.npz'))


if __name__ == '__main__':
    main()
