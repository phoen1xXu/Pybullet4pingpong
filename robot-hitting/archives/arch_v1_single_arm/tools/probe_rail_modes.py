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

用法(在 archives/arch_v1_single_arm 下):
  ../../.venv311/Scripts/python.exe tools/probe_rail_modes.py --freeze-arm
  ../../.venv311/Scripts/python.exe tools/probe_rail_modes.py --pin-rail --n 150
"""
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np

from src.hit_kinematics import HitKinematicsLayer, _scratch

# 与 probe_hit_kinematics 同口径(动作盒 + 代表法向 + 采样种子), 数字才可比
HIT_LO = np.array([-1.0, -1.8, 0.85])
HIT_HI = np.array([1.0, -0.5, 1.50])
DEFAULT_NORMALS = [(0.0, 1.0, 0.0), (0.0, 0.866, 0.5), (0.0, 0.707, 0.707)]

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
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--freeze-arm', action='store_true')
    ap.add_argument('--pin-rail', action='store_true')
    ap.add_argument('--ready', choices=sorted(READY_POSE), default='user1')
    ap.add_argument('--n', type=int, default=150)
    ap.add_argument('--band', type=float, default=0.15,
                    help='pin 模式沿 y_slide 允许的偏移(m); 0 = 只测钉死点')
    ap.add_argument('--seeds', type=int, default=8)
    ap.add_argument('--normals',
                    type=lambda s: [float(x) for x in s.split(',')],
                    default=None, help='如 0,1,0')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--progress', action='store_true')
    args = ap.parse_args()

    if not (args.freeze_arm or args.pin_rail):
        ap.error('至少选一个: --freeze-arm / --pin-rail')
    args.normals = [args.normals] if args.normals else DEFAULT_NORMALS

    layer = make_layer()
    print(f'URDF 基座 y 偏移 = {layer.arm_base_y0:.4f} m')
    if args.freeze_arm:
        run_freeze_arm(layer, args)
    if args.pin_rail:
        if args.freeze_arm:
            print('\n' + '=' * 64 + '\n')
        run_pin_rail(layer, args)


if __name__ == '__main__':
    main()
