"""报告五 第6章实验: 预测器选型对比(模型形式 × 数值方法矩阵), 2026-08-29。

- 真值 = PyBullet 批量仿真(§2.2 骨架, 400 发网格发球, 固定种子);
- 模型形式轴: 抛物线(关风阻关 Magnus)/仅风阻/风阻+Magnus;
  数值轴: 欧拉/显式中点/RK4; 另加"一维分离闭式解"对照基线(局限见正文);
- 指标: 落点/飞行时间/最高点/过网速度/ADE/FDE(均值/中位数/95 分位);
- 旋度子批次(100 发, ω_x=±50 rad/s): 单独量化 Magnus 项的落点贡献。
输出: data/q5/pred_matrix.npz。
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
METHODS = ['euler', 'mid', 'rk4']
MODELS = ['parab', 'drag', 'magnus']


def model_constants(model):
    c = PhysicsConstants()
    if model == 'parab':
        c.DRAG_COEFFICIENT = 0.0   # 抛物线: 关风阻关 Magnus
    return c


def main():
    cid, server, _ = c5.new_world()
    c = PhysicsConstants()

    # ---- 主批次: 400 发无旋 ----
    starts, vels, targets, _ = c5.grid_batch(RNG)
    truths = [c5.truth_roll(cid, server, s, v) for s, v in zip(starts, vels)]
    print('truth 400 done, fast ratio %.3f' % np.mean([t['fast'] for t in truths]))

    # ---- 每格指标 ----
    cells = {}
    for model in MODELS:
        cc = model_constants(model)
        for method in METHODS:
            preds = []
            for s, v in zip(starts, vels):
                preds.append(c5.integrate_ball(cc, s, v, None, method, dt=c5.DT))
            m = c5.batch_metrics(preds, truths)
            key = '%s_%s' % (model, method)
            cells[key] = m
            print('%s: land med %.1f | t med %.2f ms | ade med %.1f mm | fde med %.1f mm'
                  % (key, c5.summary(m['land'])[1] * 1000, c5.summary(m['t'])[1] * 1000,
                     c5.summary(m['ade'])[1] * 1000, c5.summary(m['fde'])[1] * 1000))

    # ---- 闭式解基线(一维分离近似) ----
    preds_cf = [c5.closed_form_landing(c, s, v) for s, v in zip(starts, vels)]
    m = c5.batch_metrics(preds_cf, truths)
    cells['cf_base'] = m
    print('cf_base: land med %.1f | t med %.2f ms | ade med %.1f | fde med %.1f'
          % (c5.summary(m['land'])[1] * 1000, c5.summary(m['t'])[1] * 1000,
             c5.summary(m['ade'])[1] * 1000, c5.summary(m['fde'])[1] * 1000))

    # ---- 旋度子批次: Magnus 项贡献 ----
    starts_s, vels_s, targets_s, angs_s = c5.grid_batch(np.random.default_rng(7), spin='const')
    starts_s, vels_s, targets_s, angs_s = starts_s[:100], vels_s[:100], targets_s[:100], angs_s[:100]
    truths_s = [c5.truth_roll(cid, server, s, v, a)
                for s, v, a in zip(starts_s, vels_s, angs_s)]
    spin = {}
    for tag, model, om_flag in (('drag', 'drag', False), ('magnus', 'magnus', True)):
        cc = model_constants(model)
        errs = []
        for s, v, a, tr in zip(starts_s, vels_s, angs_s, truths_s):
            om = a if om_flag else None
            pr = c5.integrate_ball(cc, s, v, om, 'rk4', dt=c5.DT)
            if pr['landing'] is not None and tr['landing'] is not None:
                errs.append(float(np.linalg.norm(pr['landing'] - tr['landing'][:2])))
        spin[tag] = np.array(errs)
        print('spin %s: land med %.1f mm' % (tag, c5.summary(errs)[1] * 1000))
    # Magnus 项对落点贡献: 同批旋度下 风阻+Magnus 与 仅风阻 预测落点之差
    pred_mag = np.array([c5.integrate_ball(c, s, v, a, 'rk4', dt=c5.DT)['landing']
                         for s, v, a in zip(starts_s, vels_s, angs_s)]).astype(float)
    pred_drg = np.array([c5.integrate_ball(c, s, v, None, 'rk4', dt=c5.DT)['landing']
                         for s, v in zip(starts_s, vels_s)]).astype(float)
    err_abs = np.linalg.norm(pred_mag - pred_drg, axis=1)

    # ---- 落盘 ----
    arr = {}
    for key, m in cells.items():
        for k in ('land', 't', 'maxh', 'netv', 'ade', 'fde'):
            arr['%s_%s' % (key, k)] = m[k]
    matrix = np.zeros((len(MODELS), len(METHODS)))
    for i, model in enumerate(MODELS):
        for j, method in enumerate(METHODS):
            matrix[i, j] = c5.summary(cells['%s_%s' % (model, method)]['land'])[1]
    arr['matrix_land_med'] = matrix
    arr.update(spin_magnus_contrib=err_abs, spin_land_drag=spin['drag'],
               spin_land_magnus=spin['magnus'])
    np.savez(os.path.join(OUT, 'pred_matrix.npz'), **arr)
    print('matrix land med [mm]:\n', np.round(matrix * 1000, 1))
    print('magnus contrib @spin med %.2f mm' % (np.median(err_abs) * 1000))
    print('saved', os.path.join(OUT, 'pred_matrix.npz'))


if __name__ == '__main__':
    main()