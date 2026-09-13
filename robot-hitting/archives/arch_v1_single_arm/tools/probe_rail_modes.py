# tools/probe_rail_modes.py
"""滑轨的两种"钉死"模式 —— 为新环境的阶段一/阶段二验收标准出读数。

用户 2026-09-13 描述的最终效果(以某一个准备姿态为例):

    阶段一: 保持姿态大体不变, 仅移动滑轨控制拍面接近接球点。
    阶段二: 两个滑轨大体不变, 调用逆运动学解算, 根据策略输出的规划挥拍打球。

两条子命令, 各测一面:

  --freeze-arm   阶段一的拍心面。臂 q[2:8] 冻结在 ready, 只扫两条滑轨。
                 滑轨是棱柱关节(axis 分别 (0,1,0) 与 (1,0,0)), 故整条臂被**纯平移**,
                 拍心的可达集是一张**水平面**、朝向恒定、速度只能水平 —— 这几条解析
                 可推, 本命令用 FK 坐实, 并给出这张面与动作盒足迹的可用交集。
                 **它不改任何场景, 也不做碰撞检测**: 臂在水平扫掠中会不会撞台面
                 不在本命令的射程内(见输出末段的"未测"行)。

  --pin-rail     阶段二的可达率。滑轨钉死(ready 值 / 其 ±ε 带, 只沿 y_slide 放),
                 只让 6 轴 DLS + roll 搜索解。对照 = 现役生产行为(滑轨规则 ±0.3
                 三档搜索), 同一次运行、同点、同种子, 两组数字直接可比 ——
                 层 docstring 的 **88.0%**(150 点 × 3 法向, 搜 12 档 roll)应在此复现,
                 复现不了就说明本探针的采样与层测过的那次不同口径, 后面的数别用。

  --z-sweep      阶段一改良型的竖直行程(用户 2026-09-13 提出: 滑轨给 xy、臂给 z,
                 可达集从一张面长成一个盒子)。滑轨钉在 ready 值, 目标取
                 `拍心_ready + (Δx, Δy, Δz)`, 朝向锁死为 ready 的实测四元数,
                 扫描 Δz 求可行区间。

                 一条解析性质: 滑轨是刚性平移、臂基座随之整体移动, 故臂面对的
                 **相对**目标只含 (0, 0, Δz) 一项, 与 (Δx, Δy) 无关 ⟹ 竖直行程
                 应该在所有 xy 档上相同, 盒子是干净的。本命令用四档 (Δx, Δy)
                 复测来坐实或推翻这条(若某个角落的行程变短, 那盒子就不是盒子)。

                 同样不做碰撞检测: 拍盘最低点离台面的静态余量会算出来报, 但臂的
                 杆件间距不在射程内。

用法(在 archives/arch_v1_single_arm 下):
  ../../.venv311/Scripts/python.exe tools/probe_rail_modes.py --freeze-arm
  ../../.venv311/Scripts/python.exe tools/probe_rail_modes.py --pin-rail --n 150
  ../../.venv311/Scripts/python.exe tools/probe_rail_modes.py --z-sweep --ready user1
"""
import argparse
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np

from src.hit_kinematics import ARM_COLS, JT_NAMES, HitKinematicsLayer, _scratch

# 与 probe_hit_kinematics 同口径(动作盒 + 代表法向 + 采样种子), 数字才可比
HIT_LO = np.array([-1.0, -1.8, 0.85])
HIT_HI = np.array([1.0, -0.5, 1.50])
DEFAULT_NORMALS = [(0.0, 1.0, 0.0), (0.0, 0.866, 0.5), (0.0, 0.707, 0.707)]

# src/config.py 的台面与拍盘尺寸(硬编码以保持本探针不依赖场景装载)
TABLE_Z = 0.760
TABLE_X = 0.7625          # 半宽
TABLE_Y = 1.370           # 半长
PADDLE_R = 0.078          # 胶皮半径, 拍盘最大外缘

# --vel-sweep 的方向表(单位矢量, agent 局部系)。
# **不带 ± 成对**: 钳制只看 |qd_j|, 而 `contact_joint_velocity` 对 v_cmd 线性,
# 故 d 与 −d 的拍速上限恒相等 —— 放两列是浪费。取的是互不共线的五条。
VEL_DIRS = [
    ('+y', np.array([0.0, 1.0, 0.0])),          # 主撞击方向(向网)
    ('+z', np.array([0.0, 0.0, 1.0])),          # 纯抬
    ('+x', np.array([1.0, 0.0, 0.0])),          # 纯侧
    ('前上45', np.array([0.0, 0.707, 0.707])),   # 抬着打
    ('前下45', np.array([0.0, 0.707, -0.707])),  # 压着打
]

# pose_slider_gui.py 的两个预设(决议 10: 两个都要, 各训一个基模)
READY_POSE = {
    'user1': np.array([0.3789, 0.0211, 0.0000, 0.8830, -0.0670, 0.0000,
                       0.5186, 1.5432]),
    'user2': np.array([0.5474, 0.0000, -1.2253, 1.3856, -0.4014, 0.0000,
                       -0.6967, 0.0000]),
}


def make_layer():
    _cid, body, _face, _lo, _hi, _y0 = _scratch()
    return HitKinematicsLayer(body, _cid)


# ----------------------------------------------------------------------
# --freeze-arm
# ----------------------------------------------------------------------
def run_freeze_arm(layer, args):
    q0 = READY_POSE[args.ready]
    c0, n0, h0 = layer.fk_paddle_axes(q0)
    print(f'ready = {args.ready}')
    print(f'  q8        {np.round(q0, 4).tolist()}')
    print(f'  拍心      {np.round(c0, 4)}')
    print(f'  黑面法向  {np.round(n0, 4)}')
    print(f'  握柄轴    {np.round(h0, 4)}')
    print(f'  拍心 z    {c0[2]:.4f}   (台面 0.760 上方 {c0[2] - 0.760:+.4f} m)')

    print('\n滑轨 → 拍心 的增益(m/m, 只动一条滑轨, 臂冻结)')
    for k, nm in ((0, 'y_slide'), (1, 'x_slide')):
        rows = []
        for d in (-0.1, +0.1):
            q = q0.copy()
            q[k] += d
            c, _n, _h = layer.fk_paddle_axes(q)
            rows.append((c - c0) / d)
        a, b = rows
        print(f'  {nm}:  Δ拍心/Δq = {np.round(a, 6)} (d=-0.1)  '
              f'{np.round(b, 6)} (d=+0.1)')

    print('\n朝向与 z 的恒定性(扫 y_slide 全程 41 点)')
    ys = np.linspace(layer.lo[0], layer.hi[0], 41)
    zs, dns, dhs = [], [], []
    for y in ys:
        q = q0.copy()
        q[0] = y
        c, n, h = layer.fk_paddle_axes(q)
        zs.append(c[2])
        dns.append(np.linalg.norm(n - n0))
        dhs.append(np.linalg.norm(h - h0))
    print(f'   z    spread = {max(zs) - min(zs):.3e} m')
    print(f'   法向 spread = {max(dns):.3e}   握柄 spread = {max(dhs):.3e}')

    # 全行程的拍心面。y_slide/x_slide 对拍心是单位增益平移 ⇒ 面 = 矩形
    xlo = c0[0] + layer.lo[1] - q0[1]
    xhi = c0[0] + layer.hi[1] - q0[1]
    ylo = c0[1] + layer.lo[0] - q0[0]
    yhi = c0[1] + layer.hi[0] - q0[0]
    print('\n拍心面(滑轨全行程, 纯平移)')
    print(f'   x [{xlo:+.3f}, {xhi:+.3f}]   y [{ylo:+.3f}, {yhi:+.3f}]'
          f'   z = {c0[2]:.4f} 常数')
    print(f'   动作盒足迹 x [{HIT_LO[0]:+.3f}, {HIT_HI[0]:+.3f}]  '
          f'y [{HIT_LO[1]:+.3f}, {HIT_HI[1]:+.3f}]  '
          f'z [{HIT_LO[2]:.2f}, {HIT_HI[2]:.2f}]')
    ox = max(0.0, min(xhi, HIT_HI[0]) - max(xlo, HIT_LO[0]))
    oy = max(0.0, min(yhi, HIT_HI[1]) - max(ylo, HIT_LO[1]))
    ax = HIT_HI[0] - HIT_LO[0]
    ay = HIT_HI[1] - HIT_LO[1]
    print(f'   交集 x 宽 {ox:.3f} m   y 宽 {oy:.3f} m  '
          f'= 动作盒足迹面积 {ax:.2f}×{ay:.2f} 的 {ox * oy / (ax * ay) * 100:.1f}%')
    print(f'   z 维度: 动作盒给 [{HIT_LO[2]:.2f}, {HIT_HI[2]:.2f}], '
          f'本模式只有 {{{c0[2]:.4f}}} 一个值 —— 差 {HIT_HI[2] - HIT_LO[2]:.2f} m')

    vmax = np.asarray(layer.profile.max_velocity, dtype=float)
    print('\n拍心速度(接触瞬时)')
    print(f'   只有水平分量; 上限 = 两条滑轨轴速 '
          f'({vmax[0]:.1f}, {vmax[1]:.1f}) m/s 在 XY 上的合成')
    print('   拍面法向恒定 ⇒ 出球方向的可控自由度只剩"在哪接"与"以多快接"')

    print('\n未测(本命令射程外)')
    print('   · 臂在水平扫掠中与台面/网/自身的碰撞 —— 需要装场景, 本命令只跑运动学')


# ----------------------------------------------------------------------
# --pin-rail
# ----------------------------------------------------------------------
def reach_one(layer, pt, nm, seeds, rails):
    """钉死候选 rails 时的可达判定。rails=None 走生产行为(规则 ±0.3 搜索)。"""
    if rails is None:
        ok, cand, roll = layer.try_reach_with_roll(pt, nm, seeds)
        return ok, cand, roll
    best = None
    for rc in rails:
        ok, cand, roll = layer.try_reach_with_roll(pt, nm, seeds, rail2=rc)
        if best is None or cand[2] < best[0][2]:
            best = (cand, roll)
        if ok:
            return True, cand, roll
    return False, best[0], best[1]


def run_pin_rail(layer, args):
    rng = np.random.default_rng(args.seed)
    pts = rng.uniform(HIT_LO, HIT_HI, size=(args.n, 3))
    normals = [np.array(nm, dtype=float) / np.linalg.norm(nm)
               for nm in args.normals]
    seeds = layer.make_seed_bank(args.seeds, args.seed)
    q0 = READY_POSE[args.ready]
    rail_ready = np.array([q0[0], q0[1]])

    configs = [('生产(规则±0.3 搜索)', None),
               (f'pin@{args.ready}', [rail_ready])]
    if args.band > 0:
        band = [rail_ready + np.array([d, 0.0])
                for d in (-args.band, 0.0, args.band)]
        band = [r for r in band
                if layer.lo[0] - 1e-9 <= r[0] <= layer.hi[0] + 1e-9]
        configs.append((f'pin@{args.ready}±{args.band}(只 y_slide)', band))

    print(f'scan points = {len(pts)}  normals = {len(normals)}  '
          f'seeds = {len(seeds)}  seed = {args.seed}')
    print(f'ready = {args.ready}  滑轨值 = {np.round(rail_ready, 4).tolist()}')
    print(f'滑轨行程 y_slide [{layer.lo[0]:+.3f},{layer.hi[0]:+.3f}]  '
          f'x_slide [{layer.lo[1]:+.3f},{layer.hi[1]:+.3f}]')
    print(f'pinned 值离行程两端: y_slide {rail_ready[0] - layer.lo[0]:.3f} / '
          f'{layer.hi[0] - rail_ready[0]:.3f} m')

    results = {}
    for label, rails in configs:
        print(f'\n[{label}]')
        t0 = time.perf_counter()
        ok_mat = np.zeros((len(normals), len(pts)), dtype=bool)
        for ni, nm in enumerate(normals):
            for k, pt in enumerate(pts):
                ok, _c, _r = reach_one(layer, pt, nm, seeds, rails)
                ok_mat[ni, k] = ok
                if args.progress and k % max(1, len(pts) // 20) == 0:
                    print(f'\r  n={ni + 1}/{len(normals)} {k}/{len(pts)}',
                          end='', flush=True)
            print(f'  法向 {np.round(nm, 3)}  可达 {ok_mat[ni].mean() * 100:5.1f}%')
        if args.progress:
            print('\r' + ' ' * 40 + '\r', end='', flush=True)
        ok_all = ok_mat.all(axis=0)
        dt = time.perf_counter() - t0
        print(f'  合计(全体法向都可达) {ok_all.mean() * 100:5.1f}%   '
              f'墙钟 {dt:.0f}s')
        results[label] = ok_all
        if len(configs) > 1 and label != configs[0][0]:
            base = ok_mat[0]
            # y 分档: 看失败集中在哪
            edges = np.linspace(HIT_LO[1], HIT_HI[1], 8)
            row = []
            for a, b in zip(edges[:-1], edges[1:]):
                m = (pts[:, 1] >= a) & (pts[:, 1] < b)
                row.append(ok_all[m].mean() if m.any() else float('nan'))
            print('  y 分档 ' + ' '.join(f'{v:.2f}' for v in edges))
            print('  可达   ' + ' '.join(f'{v:.2f}' for v in row))
            del base

    print('\n对照判据')
    print('  生产配置应复现层 docstring 的 88.0%(150 点 × 3 法向, 搜 12 档 roll)。')
    print('  复现不了就说明采样口径与那次不同, 其余数字别用。')
    if os.environ.get('PROBE_DUMP'):
        out = os.path.join(ROOT, 'data', 'probe_rail_modes.npz')
        os.makedirs(os.path.dirname(out), exist_ok=True)
        np.savez(out, pts=pts, normals=np.array(normals),
                 ready=READY_POSE[args.ready],
                 **{f'ok{i}': v for i, v in enumerate(results.values())})
        print(f'写出 {os.path.relpath(out, ROOT)}')


# ----------------------------------------------------------------------
# --z-sweep
# ----------------------------------------------------------------------
def _runs(mask, vals):
    """mask 的全部连续 True 段 → [(lo, hi), ...]。"""
    segs, i = [], 0
    while i < len(mask):
        if mask[i]:
            j = i
            while j + 1 < len(mask) and mask[j + 1]:
                j += 1
            segs.append((float(vals[i]), float(vals[j])))
            i = j + 1
        else:
            i += 1
    return segs


def _sweep_dz(layer, c0, dzs, orn, normal, rail, seeds, mode,
              margin_min=None):
    """滑轨钉在 `rail`, 扫 Δz。mode: 'fixed'(锁死朝向) / 'roll'(允许搜 roll)。

    ⚠ **`try_reach` 返回的 `best` 是残差最小者, 不一定是过门控的那一个**
    (该函数 `:443-449`: 每个候选先比残差更新 `best`, 再判 `_sol_ok`, 通过时把
    `best` 原样返回)。所以想要"**被接受解**"的性质, 必须把 `margin_min` 松到 0
    再读 —— 那时门控只剩残差, `best` 恒等于通过者。本函数的 `q6s` / `smar` 就是
    按这个前提记录的。
    """
    n = len(dzs)
    ok = np.zeros(n, dtype=bool)
    residual = np.full(n, np.nan)
    smar = np.full(n, np.nan)
    q6s = [None] * n
    for i, dz in enumerate(dzs):
        tgt = c0 + np.array([0.0, 0.0, dz])
        if mode == 'fixed':
            good, best = layer.try_reach(tgt, orn, seeds, rails=[rail],
                                         margin_min=margin_min)
        else:
            good, best, _rd = layer.try_reach_with_roll(
                tgt, normal, seeds, rail2=rail, margin_min=margin_min)
        ok[i] = good
        residual[i] = best[2]
        q6s[i] = None if best is None else np.asarray(best[0], dtype=float)
        if best is not None:
            smar[i] = layer.singularity_margin(
                np.concatenate([best[1], best[0]]))
    return ok, residual, smar, q6s


def run_z_sweep(layer, args):
    q0 = READY_POSE[args.ready]
    c0, quat0, rot0 = layer._fk(q0)
    rail0 = np.array([q0[0], q0[1]])
    seeds = layer.make_seed_bank(args.seeds, args.seed)
    n0 = rot0 @ layer.NORMAL_LOCAL_AXIS

    # 朝向恒定 ⟹ 拍盘最低点相对拍心的 z 偏移是常数。拍盘在局部 xy 平面内,
    # 世界 z 向的半径 = R·hypot(u_z, v_z), u/v 是局部 x/y 的世界像。
    rim_dz = -PADDLE_R * math.hypot(rot0[2, 0], rot0[2, 1])

    print(f'ready = {args.ready}')
    print(f'  q8          {np.round(q0, 4).tolist()}')
    print(f'  拍心        {np.round(c0, 4)}')
    print(f'  黑面法向    {np.round(n0, 4)}')
    print(f'  滑轨(ready) {np.round(rail0, 4).tolist()}')
    print(f'  拍盘最低点  拍心 z{rim_dz:+.4f} ⟹ 台面净空 '
          f'{c0[2] + rim_dz - TABLE_Z:+.4f} m (静态)')
    print(f'  层门控 joint_margin ≥ {layer.JOINT_MARGIN_MIN:.4f}, '
          f'singularity ≥ {math.degrees(layer.SINGULARITY_MIN_RAD):.1f}°')

    dzs = np.arange(args.z_lo, args.z_hi + 1e-9, args.z_step)
    mm = None if args.margin_deg is None else math.radians(args.margin_deg)
    print(f'\n扫 Δz ∈ [{args.z_lo:+.2f}, {args.z_hi:+.2f}] 步长 {args.z_step:.3f}'
          f' ({len(dzs)} 点), 滑轨钉在 ready 值')
    print('奇异门控 = ' + (f'层默认 '
                         f'{math.degrees(layer.SINGULARITY_MIN_RAD):.1f}°'
                         if mm is None else f'{args.margin_deg:.1f}°(本次覆盖)'))

    _SJ = list(ARM_COLS).index(layer.SINGULARITY_JOINT)

    out = {}
    for mode, label in (('fixed', 'A 朝向锁死为 ready(本提案)'),
                        ('roll', 'B 允许 roll 搜索(对照)')):
        ok, res, smar, q6s = _sweep_dz(layer, c0, dzs, quat0, n0, rail0,
                                       seeds, mode, margin_min=mm)
        segs = _runs(ok, dzs)
        print(f'\n[{label}]  可达 {int(ok.sum())}/{len(dzs)} '
              f'= {ok.mean() * 100:.1f}%')
        if segs:
            best = max(segs, key=lambda s: s[1] - s[0])
            print('  连续段 ' + '  '.join(f'[{a:+.3f}, {b:+.3f}]' for a, b in segs))
            print(f'  最长段 [{best[0]:+.3f}, {best[1]:+.3f}] '
                  f'跨度 {best[1] - best[0]:.3f} m  ⟹ 拍心 z ∈ '
                  f'[{c0[2] + best[0]:.3f}, {c0[2] + best[1]:.3f}]')
        else:
            print('  (无可行段)')
        if args.rows:
            print('      Δz    拍心z  可达   残差mm   奇异裕度   q[6]deg'
                  '   关节裕度')
            for i, dz in enumerate(dzs):
                q6 = q6s[i]
                if q6 is None:
                    print(f'   {dz:+.3f}  {c0[2] + dz:6.3f}   --')
                    continue
                q8r = np.concatenate([rail0, q6])
                print(f'   {dz:+.3f}  {c0[2] + dz:6.3f}   '
                      f'{"ok " if ok[i] else "失败"}  {res[i] * 1000:8.3f}  '
                      f'{math.degrees(smar[i]):8.2f}°  '
                      f'{math.degrees(q6[_SJ]):8.2f}  '
                      f'{layer.joint_margin(q8r):8.4f}')
        out[mode] = ok
        out[mode + '_res'] = res

    # 独立性: 臂面对的**相对**目标只含 Δz, 故换 (Δx, Δy) 后 z 段应当不变
    print('\n独立性检验(滑轨换档, 同一 z 扫描; 相对目标相同 ⟹ 段应当一致)')
    for dx, dy in ((0.0, -0.3), (0.0, 0.3), (-0.3, 0.0), (0.3, 0.0)):
        rc = rail0 + np.array([dy, dx])          # rail0 = (y_slide, x_slide)
        if not (layer.lo[0] - 1e-9 <= rc[0] <= layer.hi[0] + 1e-9
                and layer.lo[1] - 1e-9 <= rc[1] <= layer.hi[1] + 1e-9):
            print(f'  Δ拍心=({dx:+.2f}, {dy:+.2f})  超滑轨行程, 跳过')
            continue
        shifted = c0 + np.array([dx, dy, 0.0])
        ok, _res, _sm, _q6 = _sweep_dz(layer, shifted, dzs, quat0, n0, rc,
                                       seeds, 'fixed', margin_min=mm)
        segs = _runs(ok, dzs)
        span = max((b - a for a, b in segs), default=float('nan'))
        print(f'  Δ拍心=({dx:+.2f}, {dy:+.2f})  最长段 {span:.3f} m   '
              + ('  '.join(f'[{a:+.3f}, {b:+.3f}]' for a, b in segs) or '(无)'))

    # 盒子: xy 来自滑轨行程, z 来自上面的扫描
    xlo = c0[0] + layer.lo[1] - rail0[1]
    xhi = c0[0] + layer.hi[1] - rail0[1]
    ylo = c0[1] + layer.lo[0] - rail0[0]
    yhi = c0[1] + layer.hi[0] - rail0[0]
    segs = _runs(out['fixed'], dzs)
    if segs:
        best = max(segs, key=lambda s: s[1] - s[0])
        zlo, zhi = c0[2] + best[0], c0[2] + best[1]
        if len(segs) > 1:
            print(f'  注意: 可行段不连续(共 {len(segs)} 段), 盒子只取最长的一段')
    else:
        zlo = zhi = float('nan')
    print('\n可达盒(滑轨全行程 × 竖直行程, 朝向锁死)')
    print(f'  x [{xlo:+.3f}, {xhi:+.3f}]  y [{ylo:+.3f}, {yhi:+.3f}]  '
          f'z [{zlo:+.3f}, {zhi:+.3f}]')
    print(f'  尺寸 {xhi - xlo:.3f} × {yhi - ylo:.3f} × {zhi - zlo:.3f} m')
    floor = TABLE_Z + abs(rim_dz)
    print(f'  台面 z={TABLE_Z:.3f}; 拍盘静态净空 '
          f'{c0[2] + rim_dz - TABLE_Z:+.3f} m ⟹ 向下的档位受台面硬限, '
          f'物理可用下界 ≈ {max(zlo, floor):.3f} m')

    print('\n未测(本命令射程外)')
    print('  · 臂杆件在竖直伸展中与台面/网的碰撞; 拍盘净空只是拍盘, 不含臂')

    if os.environ.get('PROBE_DUMP'):
        out_path = os.path.join(ROOT, 'data',
                                f'probe_z_sweep_{args.ready}.npz')
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        np.savez(out_path, ready_name=args.ready, q0=q0, c0=c0, quat0=quat0,
                 normal0=n0, rim_dz=rim_dz, dzs=dzs,
                 xlo=xlo, xhi=xhi, ylo=ylo, yhi=yhi, zlo=zlo, zhi=zhi,
                 **out)
        print(f'\n写出 {os.path.relpath(out_path, ROOT)}')


# ----------------------------------------------------------------------
# --vel-sweep
# ----------------------------------------------------------------------
def run_vel_sweep(layer, args):
    """每个高度档跑一遍闭式速度标定, 出"拍速上限随高度"的剖面。

    复刻 `plan_hit` 的钳制链(见该函数 ② 段注释), 不重写几何: 逐轴上限取
    min(vmax6, amax6·T, cap_margin), 其中 cap_margin 由"端点速度 V 所需的半程
    偏移 d = V·(T − V/(2·amax)) 不超过该轴余量"反解。

    `contact_joint_velocity` 对 v_cmd 线性, 故沿**单位方向** d 的拍速上限有闭式

        m_max(d) = min_j  cap_j / |qd_j(d)|

    回报的就是它, 单位 m/s —— "这个高度上、这个方向, 拍心最快能打多快"。
    用单位方向而非定幅指令, 是为了让不同高度之间可比(定幅指令会在钳制处饱和,
    而饱和之后曲线是一片平的, 什么都看不出来)。
    """
    q0 = READY_POSE[args.ready]
    c0, quat0, _rot0 = layer._fk(q0)
    rail0 = np.array([q0[0], q0[1]])
    seeds = layer.make_seed_bank(args.seeds, args.seed)

    T = layer.HALF_SWING_STEPS * layer.sim_time_step
    cols = list(ARM_COLS)
    amax6 = np.asarray(layer.profile.max_accel, dtype=float)[cols]
    vmax6 = np.asarray(layer.profile.max_velocity, dtype=float)[cols]
    lo6 = np.asarray(layer.lo, dtype=float)[cols]
    hi6 = np.asarray(layer.hi, dtype=float)[cols]

    print(f'ready = {args.ready}   拍心 {np.round(c0, 4)}   '
          f'滑轨钉在 {np.round(rail0, 4).tolist()}')
    print(f'窗口 T = {T:.4f} s ({layer.HALF_SWING_STEPS} 步 @ '
          f'{1.0 / layer.sim_time_step:.0f} Hz);  滑轨在挥拍段静止, 只算臂')

    dzs = np.arange(args.z_lo, args.z_hi + 1e-9, args.z_step)
    hdr = ('    Δz    拍心z  ' + ' '.join(f'{lab:>7}' for lab, _ in VEL_DIRS)
           + '   关节裕度  奇异裕度')
    print('\n' + hdr)
    print('  ' + '-' * (len(hdr) + 4))

    mat = np.full((len(dzs), len(VEL_DIRS)), np.nan)
    binds = [[] for _ in VEL_DIRS]
    for i, dz in enumerate(dzs):
        ok, best = layer.try_reach(c0 + np.array([0.0, 0.0, dz]), quat0,
                                   seeds, rails=[rail0])
        if not ok:
            print(f'  {dz:+.2f}  {c0[2] + dz:6.3f}   '
                  + ' '.join(f'{"--":>7}' for _ in VEL_DIRS)
                  + '   (不可达)')
            continue
        q6, rail2, _res, _ne = best
        q8 = np.concatenate([rail2, q6])
        margin6 = np.minimum(q6 - lo6, hi6 - q6)
        cap_margin = amax6 * (T - np.sqrt(
            np.maximum(T * T - 2.0 * margin6 / amax6, 0.0)))
        cap6 = np.minimum(np.minimum(vmax6, amax6 * T), cap_margin)

        for j, (_lab, d) in enumerate(VEL_DIRS):
            need = np.abs(layer.contact_joint_velocity(q8, d))
            ratio = np.where(need > 1e-9, cap6 / np.maximum(need, 1e-12), np.inf)
            k = int(np.argmin(ratio))
            mat[i, j] = ratio[k]
            binds[j].append(JT_NAMES[cols[k]])
        print(f'  {dz:+.2f}  {c0[2] + dz:6.3f}   '
              + ' '.join(f'{v:7.3f}' for v in mat[i])
              + f'   {layer.joint_margin(q8):8.4f}  '
              f'{math.degrees(layer.singularity_margin(q8)):7.1f}°')

    good = ~np.isnan(mat[:, 0])
    print('\n各列(可行档上)的最小 / 中位 / 最大 拍速上限, m/s')
    for j, (lab, _d) in enumerate(VEL_DIRS):
        col = mat[good, j]
        print(f'  {lab:>4}  {col.min():6.3f}  {np.median(col):6.3f}  '
              f'{col.max():6.3f}   瓶颈轴 ' +
              ' '.join(f'{n}×{binds[j].count(n)}'
                       for n in sorted(set(binds[j]),
                                       key=lambda x: -binds[j].count(x))[:3]))

    print('\n读法提醒')
    print('  · 这是**上限**, 不是"策略会用到"的值。定动作盒边界看的是它, 不是均值。')
    print('  · 滑轨贡献不在内: 滑轨单位增益、精确兑现, 但只有水平分量且上限 2/4 m/s。')
    print('  · 关节裕度/奇异裕度是构型的健康分, **方向无关**; 拍速上限才是方向相关的真量。')

    if os.environ.get('PROBE_DUMP'):
        out_path = os.path.join(ROOT, 'data',
                                f'probe_vel_sweep_{args.ready}.npz')
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        np.savez(out_path, ready_name=args.ready, q0=q0, c0=c0, dzs=dzs,
                 vmax_mat=mat,
                 dirs=np.array([d for _l, d in VEL_DIRS]),
                 dir_labels=np.array([l for l, _d in VEL_DIRS]))
        print(f'\n写出 {os.path.relpath(out_path, ROOT)}')


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--freeze-arm', action='store_true')
    ap.add_argument('--pin-rail', action='store_true')
    ap.add_argument('--z-sweep', action='store_true')
    ap.add_argument('--vel-sweep', action='store_true')
    ap.add_argument('--ready', choices=sorted(READY_POSE), default='user1')
    ap.add_argument('--n', type=int, default=150)
    ap.add_argument('--band', type=float, default=0.15,
                    help='pin 模式沿 y_slide 允许的偏移(m); 0 = 只测钉死点')
    ap.add_argument('--seeds', type=int, default=8)
    ap.add_argument('--normals',
                    type=lambda s: [float(x) for x in s.split(',')],
                    default=None, help='如 0,1,0')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--z-lo', dest='z_lo', type=float, default=-0.30)
    ap.add_argument('--z-hi', dest='z_hi', type=float, default=0.60)
    ap.add_argument('--z-step', dest='z_step', type=float, default=0.01)
    ap.add_argument('--margin-deg', dest='margin_deg', type=float, default=None,
                    help='覆盖奇异门控(度); 不传用层的 10°。传 0 时 try_reach '
                         '返回的 best 恒等于被接受解, 才能读它的 q[6]/裕度')
    ap.add_argument('--rows', action='store_true',
                    help='--z-sweep 逐行打印被接受解的残差/奇异裕度/q[6]')
    ap.add_argument('--progress', action='store_true')
    args = ap.parse_args()

    if not (args.freeze_arm or args.pin_rail or args.z_sweep
            or args.vel_sweep):
        ap.error('至少选一个: --freeze-arm / --pin-rail / --z-sweep / '
                 '--vel-sweep')
    args.normals = [args.normals] if args.normals else DEFAULT_NORMALS

    layer = make_layer()
    print(f'URDF 基座 y 偏移 = {layer.arm_base_y0:.4f} m')
    for flag, fn in ((args.freeze_arm, run_freeze_arm),
                     (args.pin_rail, run_pin_rail),
                     (args.z_sweep, run_z_sweep),
                     (args.vel_sweep, run_vel_sweep)):
        if flag:
            print('\n' + '=' * 64 + '\n')
            fn(layer, args)


if __name__ == '__main__':
    main()
