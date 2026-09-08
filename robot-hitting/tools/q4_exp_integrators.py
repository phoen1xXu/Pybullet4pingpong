"""报告四 第4章实验: 数值方法比较与改进(收敛阶/触台两步改进/性价比), 2026-08-29。

A) 收敛阶: 无弹跳纯飞行段, 参考解 = dt=1e-4 的 RK4(3D 全模型); 竖直一维
   另以闭式解(报告三公式)互证; dt ∈ {1/30,1/60,1/120,1/240,1/480};
B) 改进 A(触台速度律修正)/改进 AB(+触台时刻二分): 400 发批量对 PyBullet 真值,
   分别在 dt=1/240(环境口径)与 dt=0.05(预测器默认口径)下计量落点误差收益;
C) 耗时-误差性价比: 各积分器 × 步长(自适应 RKF45 按容差)跑 400 发计时。
输出: data/q4/integrators.npz。
"""
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
sys.path.insert(0, os.path.join(ROOT, 'archives', 'arch_v1_single_arm'))

import q4_common as c5
from src.config import PhysicsConstants

OUT = os.path.join(ROOT, 'data', 'q4')
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(0)
DT_SET = np.array([1 / 30, 1 / 60, 1 / 120, 1 / 240, 1 / 480])
METHODS = ['euler', 'mid', 'rk4']


def integrate_flight(constants, start, vel, omega, method, dt, n):
    """纯飞行积分(无弹跳), 返回终点位置。"""
    pos = np.array(start, float)
    v = np.array(vel, float)
    om = None if (omega is None or constants.MAGNUS_COEFFICIENT <= 0) else np.array(omega, float)
    for _ in range(n):
        pos, v = c5.step_once(method, constants, pos, v, om, dt)
    return pos


def convergence():
    """双参照收敛阶: 3D 全模型 vs RK4@1e-4; 竖直 1D vs 闭式解。"""
    c = PhysicsConstants()
    start = np.array([0.0, 1.15, 1.0])
    vel = c5.solve_serve(start, np.array([0.0, -0.70]))
    T = 0.5
    ref = integrate_flight(c, start, vel, None, 'rk4', 1e-4, int(T / 1e-4))
    order3d = np.zeros((3, len(DT_SET)))
    for i, dt in enumerate(DT_SET):
        n = int(round(T / dt))
        for j, m in enumerate(METHODS):
            order3d[j, i] = np.linalg.norm(integrate_flight(c, start, vel, None, m, dt, n) - ref)
    # 竖直 1D: 自由落体参考闭式解
    z0, w0 = 1.2, 0.0
    beta = 0.5 * c.AIR_DENSITY * c.DRAG_COEFFICIENT * np.pi * c.BALL_RADIUS ** 2 / c.BALL_MASS
    order1d = np.zeros((3, len(DT_SET)))
    for i, dt in enumerate(DT_SET):
        n = int(round(T / dt))
        ref1 = c5.z_drag1d_closed(beta, z0, w0, T)
        for j, m in enumerate(METHODS):
            end = integrate_flight(c, np.array([0.0, 0.0, z0]), np.zeros(3), None, m, dt, n)
            order1d[j, i] = abs(end[2] - ref1)

    def slopes(err):
        sl = []
        for row in err:
            x = np.log10(1 / DT_SET)
            # 下限只为防 log(0): 须低于最细档真实误差(1D RK4 @1/480 约 3.7e-13),
            # 旧值 1e-12 会截断该档、把拟合斜率压成 3.68(伪影), 取 1e-14。
            y = np.log10(np.maximum(row, 1e-14))
            sl.append(np.polyfit(x, y, 1)[0])
        return np.array(sl)
    s3d, s1d = slopes(order3d), slopes(order1d)
    print('3d slopes euler/mid/rk4:', np.round(s3d, 2))
    print('1d slopes euler/mid/rk4:', np.round(s1d, 2))
    print('order3d last-dt err [mm]:', np.round(order3d[:, -1] * 1000, 3))
    return order3d, order1d, s3d, s1d


def main():
    cid, server, _ = c5.new_world()
    starts, vels, targets, _ = c5.grid_batch(RNG)
    order3d, order1d, s3d, s1d = convergence()

    truths = [c5.truth_roll(cid, server, s, v, want_landing2=True)
              for s, v in zip(starts, vels)]
    print('truth batch done, fast-ball ratio: %.2f'
          % np.mean([t['fast'] for t in truths]))

    # 改进实验: 弹跳律影响的是触台之后的轨迹段(首落点在弹跳前, 与弹跳律无关)。
    # 指标: 首落点误差(模型失配地板) + 弹跳后 0.25 s 轨迹误差(改进收益作用段)。
    c = PhysicsConstants()
    imp = {}
    for dt in (c5.DT, 0.05):
        for name, imp_lvl in (('cur', 0), ('impA', 1), ('impAB', 2)):
            preds = [c5.integrate_ball(c, s, v, None, 'rk4', dt=dt, improved=imp_lvl)
                     for s, v in zip(starts, vels)]
            e1 = np.array([np.linalg.norm(pr['landing'] - tr['landing'][:2])
                           for pr, tr in zip(preds, truths)
                           if pr['landing'] is not None and tr['landing'] is not None])
            e2 = c5.bounce_window_err(preds, truths)
            e2 = e2[~np.isnan(e2)]
            imp['%s_%s' % (dt, name)] = np.array(e1)
            imp['%s_%s_bw' % (dt, name)] = np.array(e2)
            s1, s2 = c5.summary(e1), c5.summary(e2)
            print('dt=%.3g %-4s first-med %.1f mm | bounce-window med/p95 %.1f / %.1f mm (n=%d)'
                  % (dt, name, s1[1] * 1000, s2[1] * 1000, s2[2] * 1000, len(e2)))

    # 耗时-误差
    t_rows_m, t_rows_e = [], []
    for m in METHODS:
        for dt in DT_SET:
            t0 = time.perf_counter()
            errs = []
            for s, v, tr in zip(starts, vels, truths):
                pr = c5.integrate_ball(c, s, v, None, m, dt=dt)
                if pr['landing'] is not None and tr['landing'] is not None:
                    errs.append(float(np.linalg.norm(pr['landing'] - tr['landing'][:2])))
            sec = time.perf_counter() - t0
            t_rows_m.append((m, dt, sec, c5.summary(errs)[1]))
            print('int %-5s dt=%-8.4f 400发 %.2f s   land-med %.1f mm'
                  % (m, dt, sec, c5.summary(errs)[1] * 1000))
    for tol in (1e-2, 1e-3, 1e-4):
        t0 = time.perf_counter()
        errs = []
        for s, v, tr in zip(starts, vels, truths):
            pr = c5.integrate_ball(c, s, v, None, 'rkf45', dt=c5.DT, rkf_tol=tol)
            if pr['landing'] is not None and tr['landing'] is not None:
                errs.append(float(np.linalg.norm(pr['landing'] - tr['landing'][:2])))
        sec = time.perf_counter() - t0
        t_rows_e.append(('rkf45', tol, sec, c5.summary(errs)[1]))
        print('int rkf45 tol=%-7.1e 400发 %.2f s   land-med %.1f mm'
              % (tol, sec, c5.summary(errs)[1] * 1000))

    # 触台速度律修正量的量级(改进A的对象): 步末速度与触台瞬间速度之差 ≈ g·dt·E[1−s]
    impact_dv = np.array([9.81 * d / 2.0 for d in (c5.DT, 0.05)])
    print('impact velocity correction ~g·dt/2 [cm/s]:', np.round(impact_dv * 100, 2))

    np.savez(os.path.join(OUT, 'integrators.npz'),
             dt_set=DT_SET, order3d=order3d, order1d=order1d, slopes3d=s3d, slopes1d=s1d,
             land_cur_dt240=imp['%s_cur' % c5.DT], land_impA_dt240=imp['%s_impA' % c5.DT],
             land_impAB_dt240=imp['%s_impAB' % c5.DT],
             land_cur_dt005=imp['0.05_cur'], land_impA_dt005=imp['0.05_impA'],
             land_impAB_dt005=imp['0.05_impAB'],
             bw_cur_dt240=imp['%s_cur_bw' % c5.DT], bw_impA_dt240=imp['%s_impA_bw' % c5.DT],
             bw_impAB_dt240=imp['%s_impAB_bw' % c5.DT],
             bw_cur_dt005=imp['0.05_cur_bw'], bw_impA_dt005=imp['0.05_impA_bw'],
             bw_impAB_dt005=imp['0.05_impAB_bw'],
             impact_dv=impact_dv,
             timing_method=np.array([r[0] for r in t_rows_m + t_rows_e]),
             timing_set=np.array([r[1] for r in t_rows_m + t_rows_e]),
             timing_sec=np.array([r[2] for r in t_rows_m + t_rows_e]),
             timing_err=np.array([r[3] for r in t_rows_m + t_rows_e]))
    print('saved', os.path.join(OUT, 'integrators.npz'))


if __name__ == '__main__':
    main()