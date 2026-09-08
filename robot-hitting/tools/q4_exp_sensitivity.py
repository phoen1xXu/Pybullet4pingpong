"""报告四 第5章实验: 仿真精调(预测器参数敏感性), 2026-08-29。

以弹道反解批次为输入, 分别扰动 β(经 C_D)、TABLE_RESTITUTION、
TABLE_TANGENTIAL_RETENTION、MAGNUS_COEFFICIENT(±10/±20%),
Magnus 系数另加 ±50/±100% 加密档;
扰动方式: PhysicsConstants 实例改字段注入 TrajectoryCalculator 同构积分核心;
响应量: 落点偏移(相对基线)、飞行时间偏移; 归一化敏感系数 S = (Δ量/基线量)/(Δ参数/参数)。
Magnus 在无旋口径(ω=0)下响应恒为零, 另配 ±50 rad/s 旋度批次单独计量。
输出: data/q4/sensitivity.npz。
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
RNG = np.random.default_rng(1)
LEVELS = np.array([-0.2, -0.1, 0.1, 0.2])   # 相对扰动
MAG_EXTRA = np.array([-0.5, 0.5, 1.0])      # Magnus 加密档(乘数偏移)


def perturbed(c, field, frac):
    cc = PhysicsConstants()
    setattr(cc, field, getattr(c, field) * (1 + frac))
    return cc


def run_serves(cid, server, starts, vels, angs, constants_c, baseline_land, baseline_t,
               baseline_land2=None, want_land=True):
    """对一组发球在给定常量下预测, 返回 (落点偏移[首], 飞行时间偏移[首])。

    baseline_land2 提供时另返回第二落点偏移(pair 参数用于 e/κ 敏感性的正确口径)。
    """
    dland, dt_off, dland2 = [], [], []
    for i, (s, v) in enumerate(zip(starts, vels)):
        om = None if angs is None else angs[i]
        pr = c5.integrate_ball(constants_c, s, v, om, 'rk4', dt=c5.DT)
        if pr['landing'] is not None:
            dland.append(np.linalg.norm(pr['landing'] - baseline_land[i]))
            dt_off.append(abs(pr['t_land'] - baseline_t[i]))
        if baseline_land2 is not None and pr['landing2'] is not None \
                and baseline_land2[i] is not None:
            dland2.append(np.linalg.norm(pr['landing2'] - baseline_land2[i]))
    if baseline_land2 is None:
        return np.array(dland), np.array(dt_off)
    return np.array(dland), np.array(dt_off), np.array(dland2)


def main():
    cid, server, _ = c5.new_world()
    c = PhysicsConstants()
    starts, vels, targets, _ = c5.grid_batch(RNG)
    starts, vels, targets = starts[:100], vels[:100], targets[:100]
    angs_off = np.zeros((100, 3))            # 无旋
    angs_spin = np.zeros((100, 3))
    angs_spin[:, 0] = 50.0                    # 旋度批次(ω_x=50 rad/s)

    # 基线预测: 首落点 + 第二落点(弹跳参数敏感性/第4章同口径在第二落点上评估)
    base = [c5.integrate_ball(c, s, v, None, 'rk4', dt=c5.DT)
            for s, v in zip(starts, vels)]
    base_land = np.array([b['landing'] for b in base])
    base_t = np.array([b['t_land'] for b in base])
    base_land2 = [b['landing2'] for b in base]
    chars = np.median(np.linalg.norm(base_land - starts[:, :2], axis=1))
    char_t = np.median(base_t)
    print('char dist %.3f m   char t %.3f s' % (chars, char_t))

    # 主矩阵: β 在首落点响应; e/κ 作用在触台后, 首落点零响应(方法学要点), 以第二落点计量
    resp = {}   # (field, level) -> (dland_med, dt_med, dland2_med 或 None)
    for fkey, fname in [('beta', 'DRAG_COEFFICIENT')]:
        for lev in LEVELS:
            cc = perturbed(c, fname, lev)
            dl, dt_ = run_serves(cid, server, starts, vels, None, cc,
                                 base_land, base_t)
            resp[(fkey, lev)] = (np.median(dl), np.median(dt_), None)
            print('beta %+.1f%%  dland med %.1f mm  dt med %.2f ms'
                  % (lev * 100, np.median(dl) * 1000, np.median(dt_) * 1000))
    fields2 = [('e', 'TABLE_RESTITUTION'), ('kappa', 'TABLE_TANGENTIAL_RETENTION')]
    for fkey, fname in fields2:
        for lev in LEVELS:
            cc = perturbed(c, fname, lev)
            dl, dt_, dl2 = run_serves(cid, server, starts, vels, None, cc,
                                      base_land, base_t, base_land2)
            resp[(fkey, lev)] = (np.median(dl), np.median(dt_), np.median(dl2))
            print('%s %+.1f%%  land2 med %.1f mm  (first-land 0 by construct)'
                  % (fkey, lev * 100, np.median(dl2) * 1000))
    # Magnus: 无旋口径(恒零) + 旋度口径(±50 rad/s)
    base_spin = [c5.integrate_ball(c, s, v, om, 'rk4', dt=c5.DT)
                 for s, v, om in zip(starts, vels, angs_spin)]
    base_spin_land = np.array([b['landing'] for b in base_spin])
    dl_off = np.linalg.norm(base_spin_land - base_land, axis=1)   # Magnus 效应本身
    print('Magnus effect @50rad/s: dland med %.2f mm' % (np.median(dl_off) * 1000))
    resp_mag = {}
    levs_mag = np.concatenate([LEVELS, MAG_EXTRA])
    for lev in levs_mag:
        cc = perturbed(c, 'MAGNUS_COEFFICIENT', lev)
        dl = []
        for s, v, om, bl in zip(starts, vels, angs_spin, base_spin_land):
            pr = c5.integrate_ball(cc, s, v, om, 'rk4', dt=c5.DT)
            dl.append(np.linalg.norm(pr['landing'] - bl))
        resp_mag[lev] = np.median(dl)
        print('mag %+.0f%%(spin) dland med %.2f mm' % (lev * 100, np.median(dl) * 1000))
    # 无旋口径 Magnus 响应: 恒零, 记录即结论
    dl0 = []
    for lev in LEVELS:
        cc = perturbed(c, 'MAGNUS_COEFFICIENT', lev)
        dl, _ = run_serves(cid, server, starts, vels, None, cc,
                           [b['landing'] for b in base], [b['t_land'] for b in base])
        dl0.append(np.median(dl))
    print('mag no-spin dland med all-zero:', np.round(np.array(dl0) * 1000, 3))

    # 归一化敏感系数: (Δ响应对/基线值)/(Δ参数/参数), 取 ±20% 档
    dlev = 0.2
    land2_valid = np.array([b for b in base_land2 if b is not None])
    char2 = np.median(np.linalg.norm(land2_valid - base_land[:len(land2_valid)], axis=1))
    S = {}
    S['beta'] = ((resp[('beta', dlev)][0] + resp[('beta', -dlev)][0]) / 2 / chars) / dlev
    for fkey in ('e', 'kappa'):
        S[fkey] = ((resp[(fkey, dlev)][2] + resp[(fkey, -dlev)][2]) / 2 / char2) / dlev
    S['magnus'] = ((resp_mag[0.2] + resp_mag[-0.2]) / 2 / np.median(dl_off + 1e-9)) / dlev
    print('S 落点(β 首落点口径, e/κ 第二落点口径, Magnus 旋度口径):',
          {k: round(v, 4) for k, v in S.items()})

    np.savez(os.path.join(OUT, 'sensitivity.npz'),
             levels=LEVELS, mag_extra=MAG_EXTRA,
             dl_beta=np.array([resp[('beta', l)][0] for l in LEVELS]),
             dl2_e=np.array([resp[('e', l)][2] for l in LEVELS]),
             dl2_kappa=np.array([resp[('kappa', l)][2] for l in LEVELS]),
             dl_mag_spin=np.array([resp_mag[l] for l in levs_mag]),
             dt_beta=np.array([resp[('beta', l)][1] for l in LEVELS]),
             mag_effect_spin=np.median(dl_off), chars=chars, char_t=char_t, char2=char2,
             S_beta=S['beta'], S_e=S['e'], S_kappa=S['kappa'], S_magnus=S['magnus'],
             mag_nospin=np.array(dl0))
    print('saved', os.path.join(OUT, 'sensitivity.npz'))


if __name__ == '__main__':
    main()