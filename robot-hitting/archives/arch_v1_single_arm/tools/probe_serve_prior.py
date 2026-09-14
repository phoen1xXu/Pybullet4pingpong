# tools/probe_serve_prior.py
"""合法来球的先验结构扫描(SPEC_new_env.md §5.8, 实施顺序 N2 的收尾)。

§5.8 立的问题: 合法来球在轨迹分布上有什么先验结构, 与发球的起点区/落点区如何
强相关。判据 = 求旋钮→来球那张映射的秩与奇异结构: 秩亏方向 = 不同发球给出同
一个来球(课程白档), 秩满方向 = 真正独立的难度轴。**读数不预判** —— 本探针只
出数, 结论的解读进规格。

映射的取法(几何层, 全解析, 阶段一无气动):
  旋钮 θ = (起点 3 + 落点 2 + extra 轴 T) = 6 维, extra 固定 'time'
  事件  = 弹跳后**下降沿**穿越拍心面 z_ref(默认 0.894, user1 拍心面)
  状态  s_abs = (x, y, t_c, vx, vy, vz)  6 维 —— 带时钟锚点
         s_rel = (x, y,      vx, vy, vz)  5 维 —— 只看球不看钟(裁决靠物理事件,
                  拦截发生在事件上; 观测若只含球的相对状态, 策略看到的正是这个)

计数先行(待扫描验证的一条): 弹跳后轨迹由 (落点 xy + 弹起速度 3) = 5 个量完全
决定 ⟹ θ(6) → s_rel(5) 必有 ≥1 维核。解析候选 = "起点沿出手前的弹道弧滑动"
(保持落点与全程速度不变, 只改出手点)。扫描要给: 核方向与该候选的对齐度,
以及除它之外还有没有别的白方向(σ5/σ1)。

三段输出:
  1) 旋钮区上的可行性结构(哪片不可行、为什么)
  2) 支持集点云(弹跳后轨迹扫过的空间)分带统计
  3) 近网带推论: 同种子同口径复现步 0 的 300 动作盒采样与 IK 可达判定
     (probe_gate_index_check.py 第 4 节, rng 1234, 门控 q[6], 12 档 roll,
      应复现 283/300 —— 复现不了后面别用), 失败点逐个对支持集点云求最近邻,
      按接触距离(拍半径+球半径 = 0.098 m)裁决"白除名/真缺口"
  4) 秩结构: 规格化(旋钮按区间半宽、状态按采样 std)后的 FD 雅可比 SVD,
     s_rel 与 s_abs 两套, 核方向对齐度, 逐轴敏感度

用法(在 archives/arch_v1_single_arm 下):
  ../../.venv311/Scripts/python.exe tools/probe_serve_prior.py
  ../../.venv311/Scripts/python.exe tools/probe_serve_prior.py --n 50000 --z-ref 0.894
  PROBE_DUMP=1 ... (支持集点云落 data/probe_serve_prior_cloud.npz)
"""
import argparse
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from src.serve_solver import ServeSpec, ServeSolver

# ---- 旋钮区(测度层, 本探针的默认口径; 换区重跑数字会变, 结论要带区声明) ----
START_X = (-0.4, 0.4)            # 旧 SERVING_AREA 的起点盒
START_Y = (1.0, 1.3)
START_Z = (0.9, 1.1)
LAND_X = (-0.7625, 0.7625)       # 机器人半台全宽(合法落点的几何上限)
LAND_Y = (-1.37, -0.10)          # 半台纵深, 近网侧留 0.10
T_RANGE = (0.40, 0.85)           # extra 轴('time')的课程带
Z_REF_DEFAULT = 0.894            # user1 拍心面(SPEC §1.6)
CONTACT_D = 0.078 + 0.020        # 拍半径 + 球半径: 接触成立的距离
DT_CLOUD = 0.01                  # 支持集点云的轨迹采样步
CLOUD_CUT = dict(z_lo=0.10, abs_x=2.0, abs_y=3.5, tau=2.0)   # 截断条件

# 半宽( FD 步长与规格化共用; 顺序 = sx, sy, sz, lx, ly, T )
HALF = np.array([(START_X[1] - START_X[0]) / 2, (START_Y[1] - START_Y[0]) / 2,
                 (START_Z[1] - START_Z[0]) / 2, (LAND_X[1] - LAND_X[0]) / 2,
                 (LAND_Y[1] - LAND_Y[0]) / 2, (T_RANGE[1] - T_RANGE[0]) / 2])
CENTER = np.array([(START_X[0] + START_X[1]) / 2, (START_Y[0] + START_Y[1]) / 2,
                   (START_Z[0] + START_Z[1]) / 2, (LAND_X[0] + LAND_X[1]) / 2,
                   (LAND_Y[0] + LAND_Y[1]) / 2, (T_RANGE[0] + T_RANGE[1]) / 2])


def theta_to_spec(theta):
    return ServeSpec(start=theta[0:3].copy(), landing=theta[3:5].copy(),
                     extra='time', extra_value=float(theta[5]))


def sample_theta(rng):
    lo = CENTER - HALF
    hi = CENTER + HALF
    return lo + rng.uniform(size=6) * (hi - lo)


def crossing_state(solver, theta, z_ref):
    """解算 + 取下降沿穿越事件态; 返回 (s_abs 6 或 None, 失败原因或 None)。"""
    try:
        sol = solver.solve(theta_to_spec(theta))
    except ValueError:                        # 扰动踩出落点合法域
        return None, 'out_of_domain'
    if not sol.feasible:
        return None, sol.reason
    desc = [c for c in solver.plane_crossings(sol, z_ref) if not c.ascending]
    if not desc:
        return None, 'no_descending_crossing'
    c = desc[0]
    s = np.array([c.position[0], c.position[1], c.t,
                  c.velocity[0], c.velocity[1], c.velocity[2]])
    return s, sol


def fd_jac_normalized(solver, theta, z_ref, scales, with_time):
    """规格化坐标下的中心差分雅可比; 模板点失效返回 None。"""
    cols = []
    h_norm = 1e-3
    for j in range(6):
        tp, tm = theta.copy(), theta.copy()
        tp[j] += h_norm * HALF[j]
        tm[j] -= h_norm * HALF[j]
        sp, _ = crossing_state(solver, tp, z_ref)
        sm, _ = crossing_state(solver, tm, z_ref)
        if sp is None or sm is None:
            return None
        cols.append((sp - sm) / (2 * h_norm))
    J = np.column_stack(cols)                     # 6×6(含时刻), 行 2 = t_c
    if not with_time:
        J = np.delete(J, 2, axis=0)               # 5×6, 去时刻
    return J / scales[:J.shape[0], None]


def main():
    ap = argparse.ArgumentParser(description='§5.8 先验结构扫描')
    ap.add_argument('--n', type=int, default=20000)
    ap.add_argument('--n-jac', type=int, default=150)
    ap.add_argument('--z-ref', type=float, default=Z_REF_DEFAULT)
    global LAND_Y, T_RANGE
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--land-y', type=str, default=f'{LAND_Y[0]},{LAND_Y[1]}',
                    help='落点 y 区间 lo,hi(测度层敏感性分析用)')
    ap.add_argument('--t-range', type=str, default=f'{T_RANGE[0]},{T_RANGE[1]}',
                    help='extra 轴 T 区间 lo,hi')
    args = ap.parse_args()
    # CLI 覆盖落点 y 与 T 区间(连带 HALF/CENTER 重算, FD 与采样共用)
    LAND_Y = tuple(float(v) for v in args.land_y.split(','))
    T_RANGE = tuple(float(v) for v in args.t_range.split(','))
    HALF[4] = (LAND_Y[1] - LAND_Y[0]) / 2
    CENTER[4] = (LAND_Y[0] + LAND_Y[1]) / 2
    HALF[5] = (T_RANGE[1] - T_RANGE[0]) / 2
    CENTER[5] = (T_RANGE[0] + T_RANGE[1]) / 2
    solver = ServeSolver()
    rng = np.random.default_rng(args.seed)

    # ================= 1) 可行性结构 =================
    states, fails = [], {}
    for _ in range(args.n):
        theta = sample_theta(rng)
        s, why = crossing_state(solver, theta, args.z_ref)
        if s is None:
            fails[why] = fails.get(why, 0) + 1
        else:
            states.append(s)
    states = np.array(states)
    n_ok = len(states)
    print(f'=== 1) 可行性(z_ref={args.z_ref}, 旋钮区见文件头) ===')
    print(f'  可行且有下降穿越: {n_ok}/{args.n} = {100 * n_ok / args.n:.1f}%')
    for k, v in sorted(fails.items(), key=lambda kv: -kv[1]):
        print(f'  {k:24s} {v:6d} ({100 * v / args.n:.1f}%)')

    # ================= 2) 支持集点云分带 =================
    print('\n=== 2) 支持集(弹跳后轨迹; 截断 z<{z_lo} |x|>{abs_x} |y|>{abs_y} '
          'τ>{tau}s) ==='.format(**CLOUD_CUT))
    bands = [(-0.10, -0.85, '近网带 y∈(−0.85,−0.10]'),
             (-0.85, -1.20, '中带 y∈(−1.20,−0.85]'),
             (-1.20, -1.60, '深带 y∈(−1.60,−1.20]'),
             (-1.60, -3.50, '台外 y≤−1.60')]
    cloud_pos, cloud_vel, band_of = [], [], []
    rng2 = np.random.default_rng(args.seed + 1)
    for _ in range(args.n):
        theta = sample_theta(rng2)
        sol = solver.solve(theta_to_spec(theta))
        if not sol.feasible:
            continue
        vb, lz = sol.bounce_vel, solver.contact_z
        vx_b, vy_b, vz_b = float(vb[0]), float(vb[1]), float(vb[2])
        lx, ly = float(sol.spec.landing[0]), float(sol.spec.landing[1])
        tau = 0.0
        while tau <= CLOUD_CUT['tau']:
            tau += DT_CLOUD
            z = lz + vz_b * tau - 0.5 * solver.gravity * tau * tau
            x, y = lx + vx_b * tau, ly + vy_b * tau
            if (z < CLOUD_CUT['z_lo'] or abs(x) > CLOUD_CUT['abs_x']
                    or abs(y) > CLOUD_CUT['abs_y']):
                break
            cloud_pos.append((x, y, z))
            cloud_vel.append((vx_b, vy_b, vz_b - solver.gravity * tau))
            band_of.append(0 if y > -0.85 else
                           1 if y > -1.20 else
                           2 if y > -1.60 else 3)
    cloud_pos = np.asarray(cloud_pos)
    cloud_vel = np.asarray(cloud_vel)
    band_of = np.asarray(band_of)
    print(f'  点云 {len(cloud_pos)} 点(轨迹步 {DT_CLOUD * 1e3:.0f} ms)')
    for i, (y_hi, y_lo, name) in enumerate(bands):
        m = band_of == i
        if not m.any():
            print(f'  {name:22s} 空')
            continue
        zs = cloud_pos[m, 2]
        print(f'  {name:22s} {m.sum():8d} 点  z: p50={np.percentile(zs, 50):.2f}'
              f' p95={np.percentile(zs, 95):.2f} max={zs.max():.2f}'
              f'  x∈[{cloud_pos[m, 0].min():.2f},{cloud_pos[m, 0].max():.2f}]')
    if os.environ.get('PROBE_DUMP') == '1':
        out = os.path.join(ROOT, 'data', 'probe_serve_prior_cloud.npz')
        np.savez_compressed(out, pos=cloud_pos.astype(np.float32),
                            vel=cloud_vel.astype(np.float32))
        print(f'  [PROBE_DUMP] 点云落 {out}')

    # ================= 3) 近网带推论(步 0 的 300 点复现) =================
    print('\n=== 3) 近网带推论: 步 0 动作盒 300 点(同口径复现) ===')
    import pybullet as p
    import probe_hit_kinematics as K

    def margin_at(q8, k):
        a = abs(float(q8[k])) % math.pi
        return min(a, math.pi - a)

    cid, body, idx, lo, hi, face, base_y0, _red = K.setup()
    seeds = K.make_seed_bank(lo, hi, 8, 0)
    nlo, nhi = np.array([-1.0, 0.1, 0.0]), np.array([1.0, 1.0, 1.0])
    rng4 = np.random.default_rng(1234)
    p4 = rng4.uniform(K.HIT_LO, K.HIT_HI, size=(300, 3))
    n4 = rng4.uniform(nlo, nhi, size=(300, 3))
    n4 /= np.linalg.norm(n4, axis=1, keepdims=True)
    orig_margin = K.wrist_margin
    K.wrist_margin = lambda q8: margin_at(q8, 6)       # 门控 q[6], 同第 4 节
    hit, bad = 0, []
    for pt, nm in zip(p4, n4):
        ok, _d, _r = K.try_reach_with_roll(
            cid, body, idx, lo, hi, face, base_y0, pt, nm, seeds, 0.55)
        hit += bool(ok)
        if not ok:
            bad.append(pt)
    K.wrist_margin = orig_margin
    p.disconnect(physicsClientId=cid)
    print(f'  IK 可达复现: {hit}/300 = {100 * hit / 300:.1f}%'
          f'{"  ✅ 与步 0 头条(283/300, 94.3%)一致" if hit == 283 else "  ⚠ 与 283 不符, 以下数字慎用"}')
    bad = np.asarray(bad)
    if len(bad) == 0:
        print('  无失败点')
    else:
        print(f'  失败点 {len(bad)} 个, 逐点对支持集点云最近邻'
              f'(接触距离 {CONTACT_D:.3f} m):')
        # 分块暴力最近邻(点云 ~1e6, 查询 17, 直接算)
        dmin, imin = np.full(len(bad), np.inf), np.zeros(len(bad), int)
        for s0 in range(0, len(cloud_pos), 200000):
            chunk = cloud_pos[s0:s0 + 200000]
            d = np.linalg.norm(bad[:, None, :] - chunk[None, :, :], axis=2)
            j = d.argmin(axis=1)
            closer = d[np.arange(len(bad)), j] < dmin
            dmin[closer] = d[np.arange(len(bad)), j][closer]
            imin[closer] = s0 + j[closer]
        n_in = int((dmin < CONTACT_D).sum())
        for k, (pt, d, i) in enumerate(zip(bad, dmin, imin)):
            v = cloud_vel[i]
            verdict = '支持集内(真缺口)' if d < CONTACT_D else '支持集外(白除名)'
            print(f'   #{k + 1:2d} ({pt[0]:+.2f},{pt[1]:+.2f},{pt[2]:+.2f})'
                  f'  最近 {d * 100:5.1f} cm  处速度 ({v[0]:+.1f},{v[1]:+.1f},'
                  f'{v[2]:+.1f}) m/s  {verdict}')
        print(f'  小计: 支持集内 {n_in} / {len(bad)}'
              f'({"全部除名, 实际可达率 100%" if n_in == 0 else "存在真缺口"})')

    # ================= 4) 秩结构 =================
    print(f'\n=== 4) 秩结构(FD 雅可比 SVD, 规格化: 旋钮按区间半宽, '
          f'状态按采样 std) ===')
    scales = states.std(axis=0)
    scales[scales < 1e-9] = 1.0
    rng3 = np.random.default_rng(args.seed + 2)
    jac_rel, jac_abs, aligns, kernels = [], [], [], []
    tries = 0
    while len(jac_rel) < args.n_jac and tries < args.n_jac * 40:
        tries += 1
        theta = sample_theta(rng3)
        J5 = fd_jac_normalized(solver, theta, args.z_ref, scales, with_time=False)
        if J5 is None:
            continue
        J6 = fd_jac_normalized(solver, theta, args.z_ref, scales, with_time=True)
        if J6 is None:
            continue
        u, sv, vt = np.linalg.svd(J5)
        v_kernel = vt[-1]                             # 最小奇异值的右奇异向量
        # 解析核: 起点沿出手弧回滑 ds = −v0·dT(保持落点与全程速度, 只改出手点)
        # 由 d(vx)=d(vy)=d(vz_land)=0 且 dl=0 解出; 量纲自检 [m/s]·[s]=[m]
        sol = solver.solve(theta_to_spec(theta))
        u_phys = np.array([-sol.v0[0], -sol.v0[1], -sol.v0[2], 0.0, 0.0, 1.0])
        u_norm = u_phys / HALF
        u_norm /= np.linalg.norm(u_norm)
        aligns.append(abs(float(u_norm @ v_kernel)))
        kernels.append(u_norm)
        jac_rel.append(sv)
        jac_abs.append(np.linalg.svd(J6, compute_uv=False))
    jac_rel, jac_abs = np.array(jac_rel), np.array(jac_abs)
    aligns = np.array(aligns)
    print(f'  样本 {len(jac_rel)} 个(模板 {tries - len(jac_rel)} 个因扰动失效跳过)')
    r5 = jac_rel[:, -1] / jac_rel[:, 0]
    r6 = jac_abs[:, -1] / jac_abs[:, 0]
    print('  s_rel(5×6, 去时刻): 核方向由矩阵形状恒为零(6 旋钮 → 5 个弹跳后'
          '不变量, 计数论证), 其身份由下方对齐度给出')
    print(f'  额外白方向: σ5/σ1 中位 {np.median(r5):.3f}'
          f'  min {r5.min():.3f}   ← 除保证核外最小的奇异值, 离 0 远 = 无额外白档')
    print(f'  s_abs(6×6, 含时刻): σ6/σ1 中位 {np.median(r6):.3e}'
          f'  min {r6.min():.2e}   ← 带时钟锚点后核方向变得(弱)可观')
    print(f'  核方向 vs 解析候选(起点沿出手弧滑动) |cos|: 中位 '
          f'{np.median(aligns):.4f}  min {aligns.min():.4f}')
    km = np.median(np.array(kernels), axis=0)
    km = km / np.linalg.norm(km)
    kp = km / HALF                                    # 反规格化到物理坐标
    dT_ms = 1e-3                                      # 每 dT=1ms 的物理位移
    slide = -kp[:3] / kp[5] * dT_ms if abs(kp[5]) > 1e-9 else np.zeros(3)
    print(f'  核方向读法(物理坐标中位): 每延长 T 1 ms, 出手点沿出手方向的反向滑 '
          f'({slide[0] * 1e3:+.2f}, {slide[1] * 1e3:+.2f}, {slide[2] * 1e3:+.2f})'
          f' mm —— 即把出手点沿弹道弧向回挪, 落点与来球全程不变')
    # 逐轴敏感度(s_rel 规格化列范数的中位)
    Jcols = []
    rng4b = np.random.default_rng(args.seed + 3)
    cnt = 0
    while cnt < 200:
        theta = sample_theta(rng4b)
        J5 = fd_jac_normalized(solver, theta, args.z_ref, scales, with_time=False)
        if J5 is None:
            continue
        cnt += 1
        Jcols.append(np.linalg.norm(J5, axis=0))
    Jcols = np.array(Jcols)
    names = ['起点x', '起点y', '起点z', '落点x', '落点y', 'T']
    med = np.median(Jcols, axis=0)
    for nm_, m_ in sorted(zip(names, med), key=lambda t: -t[1]):
        print(f'    轴 {nm_:4s} 敏感度中位 {m_:.3f}')


if __name__ == '__main__':
    main()
