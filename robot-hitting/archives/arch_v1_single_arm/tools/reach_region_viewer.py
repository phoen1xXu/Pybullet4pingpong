#!/usr/bin/env python
# tools/reach_region_viewer.py
"""可达空间放进真实场景里看 —— GUI 窗口, 可转可缩放, 供人工判读。

**这不是结论, 是给人看的东西。** 盒子的形状由 `probe_rail_modes.py --z-sweep` 的
读数决定, 本脚本只负责摆进场景; 机位与判读归人。刻意不做自动判据。

摆进场景的四件东西:
  1. **可达盒线框**(12 条棱)。滑轨全行程 × 竖直可行段的运动学结果,
     x 向 4 m / y 向 2 m / z 向是实测的 Δz 段。
  2. **下界面片**(实心薄板, 半透明)。按台面**足迹**(x 与 y 都算)切成至多四片:
     足迹之内橙色, 高度 = 拍盘触台底线; 足迹之外蓝色, 高度 = 运动学下界。台外那
     片虽然只受运动学约束, 但台是**从地面到 0.76 的实心方块** ⟹ 紧贴的是侧壁,
     拍盘与臂杆件都得留侧向余量(本脚本未建这条过渡带)。
  3. **可移动高度切片**: 一条水平矩形, 随滑条上下走, 用来问"这个高度上盒子有多宽"。
  4. **拍速梯**: 沿 z 逐段上色(绿快红慢)的竖条, 颜色 = 该高度上 +y 主撞击方向的
     拍速上限(来自 `--vel-sweep`)。摆在盒子旁侧, 不遮线框。

滑条(pybullet GUI 右栏):
  1 pose        0 = user1, 1 = user2(>=0.5 取 user2)
  2 box         1 = 画线框与底线
  3 slice z     高度切片的位置(米); 超出可行段时只画在段内
  4 ladder      1 = 画拍速梯
  5 arrow len   拍面法向箭头长度(米), 0 = 隐藏

鼠标: 左键拖动旋转, 滚轮缩放, Ctrl+左键/中键平移。

用法:
  ../../.venv311/Scripts/python.exe tools/reach_region_viewer.py
  ../../.venv311/Scripts/python.exe tools/reach_region_viewer.py --pose user2
  # 无窗口自检(不开 GUI, 画一遍就退, 打印几何读数):
  ../../.venv311/Scripts/python.exe tools/reach_region_viewer.py --selftest
"""
import argparse
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import pybullet as p
import pybullet_data

URDF_ROBOT = os.path.join(ROOT, 'urdf', 'combined_robot_paddle', 'urdf',
                          'combined_robot_paddle.urdf')
URDF_TABLE = os.path.join(ROOT, 'urdf', 'table', 'pingpong_table5.urdf')
JT_NAMES = ['y_slide_joint', 'x_slide_joint', 'joint2', 'joint3', 'joint4',
            'joint5', 'joint6', 'joint7']
BASE_Y = -2.5
TABLE_Z = 0.760
# 台面足迹。URDF 实测: 台是**从地面到 0.76 的实心方块**(box 1.37×1.525×0.76,
# origin z=0.38), 不是"薄台面 + 腿" ⟹ 台外一段紧贴着的是**从地面起的侧壁**,
# 不是空场。故台外下界虽然只受运动学约束, 越过它仍要留出拍盘半径的侧向余量。
TABLE_X = 0.7625
TABLE_Y = 1.370
PADDLE_R = 0.078

READY_POSE = {
    'user1': np.array([0.3789, 0.0211, 0.0000, 0.8830, -0.0670, 0.0000,
                       0.5186, 1.5432]),
    'user2': np.array([0.5474, 0.0000, -1.2253, 1.3856, -0.4014, 0.0000,
                       -0.6967, 0.0000]),
}


def ready_q8(name):
    """优先用探针写出的 npz(它是实测值), 没有才退回上面的字面量。"""
    path = os.path.join(ROOT, 'data', f'probe_z_sweep_{name}.npz')
    if os.path.exists(path):
        return np.load(path)['q0']
    return READY_POSE[name]

BOX_COLOR = [0.25, 0.65, 1.0]
FLOOR_COLOR = [0.85, 0.45, 0.25]
SLICE_COLOR = [1.0, 0.9, 0.2]
EDGE_COLOR = [0.15, 0.15, 0.15]


def load_readout(name):
    zp = os.path.join(ROOT, 'data', f'probe_z_sweep_{name}.npz')
    vp = os.path.join(ROOT, 'data', f'probe_vel_sweep_{name}.npz')
    if not os.path.exists(zp):
        raise SystemExit(f'缺 {zp}\n先跑: probe_rail_modes.py --z-sweep '
                         f'--ready {name}')
    z = dict(np.load(zp))
    v = dict(np.load(vp)) if os.path.exists(vp) else None
    return z, v


def segments(z, dzs):
    ok = z['fixed']
    out, i = [], 0
    while i < len(ok):
        if ok[i]:
            j = i
            while j + 1 < len(ok) and ok[j + 1]:
                j += 1
            out.append((float(z['c0'][2] + dzs[i]), float(z['c0'][2] + dzs[j])))
            i = j + 1
        else:
            i += 1
    return out


def setup(gui=True):
    cid = p.connect(p.GUI if gui else p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=cid)
    p.setGravity(0, 0, 0, physicsClientId=cid)
    p.setTimeStep(1.0 / 240.0, physicsClientId=cid)
    p.loadURDF('plane.urdf', physicsClientId=cid)
    p.loadURDF(URDF_TABLE, basePosition=[0, 0, 0], useFixedBase=True,
               physicsClientId=cid)
    ids = {}
    for side, y, yaw in (('A', BASE_Y, 0.0), ('B', -BASE_Y, math.pi)):
        orn = p.getQuaternionFromEuler([0, 0, yaw])
        body = p.loadURDF(URDF_ROBOT, basePosition=[0, y, 0],
                          baseOrientation=orn, useFixedBase=True,
                          physicsClientId=cid)
        n = p.getNumJoints(body, physicsClientId=cid)
        name2j = {p.getJointInfo(body, i, physicsClientId=cid)[1].decode(): i
                  for i in range(n)}
        name2link = {p.getJointInfo(body, i, physicsClientId=cid)[12].decode(): i
                     for i in range(n)}
        ids[side] = {'body': body,
                     'idx': np.array([name2j[nm] for nm in JT_NAMES], dtype=int),
                     'face': name2link['face_link']}
    # 盒子 4 m × 2 m, 比机器人本体大得多 —— 初始机位要拉够远才框得住
    p.resetDebugVisualizerCamera(7.5, 40, -18, [0.0, -1.6, 0.9],
                                 physicsClientId=cid)
    return cid, ids


def drive(cid, ids, side, q8):
    spec = ids[side]
    for k, j in enumerate(spec['idx']):
        p.resetJointState(spec['body'], int(j), float(q8[k]), 0.0,
                          physicsClientId=cid)


def paddle(cid, ids, side):
    spec = ids[side]
    st = p.getLinkState(spec['body'], spec['face'],
                        computeForwardKinematics=1, physicsClientId=cid)
    rot = np.array(p.getMatrixFromQuaternion(st[5])).reshape(3, 3)
    return np.array(st[4]), rot @ np.array([0.0, 0.0, -1.0])


def box_corners(xlo, xhi, ylo, yhi, zlo, zhi):
    return np.array([[xlo, ylo, zlo], [xhi, ylo, zlo],
                     [xhi, yhi, zlo], [xlo, yhi, zlo],
                     [xlo, ylo, zhi], [xhi, ylo, zhi],
                     [xhi, yhi, zhi], [xlo, yhi, zhi]])


BOX_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
             (0, 4), (1, 5), (2, 6), (3, 7)]


def add_line(cid, a, b, color, lw=2.0, item=None):
    return p.addUserDebugLine(list(map(float, a)), list(map(float, b)), color,
                              lw, 0, replaceItemUniqueId=item if item else -1,
                              physicsClientId=cid)


def rect_path(xs, ys, z):
    c = [np.array([xs[0], ys[0], z]), np.array([xs[1], ys[0], z]),
         np.array([xs[1], ys[1], z]), np.array([xs[0], ys[1], z])]
    return [(c[k], c[(k + 1) % 4]) for k in range(4)]


def make_plate(cid, xs, ys, z, rgba, thickness=0.005):
    """一块只有视觉、没有碰撞的薄板 —— 用来把下界面画成"面"而不只是边框。

    pybullet 的调试线画不出填充面, 故走 `createVisualShape` + 质量 0 的
    `createMultiBody`(碰撞形状给 -1)。半透明在 GUI 的 OpenGL 渲染下生效。
    """
    half = [(xs[1] - xs[0]) / 2.0, (ys[1] - ys[0]) / 2.0, thickness / 2.0]
    vs = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=rgba,
                             physicsClientId=cid)
    # 质量 0 + 无碰撞形状 = 纯视觉的静态薄板(createMultiBody 没有 useFixedBase,
    # 质量给 0 本身就是钉住的)
    return p.createMultiBody(
        0, -1, vs, basePosition=[(xs[0] + xs[1]) / 2.0,
                                 (ys[0] + ys[1]) / 2.0, z],
        physicsClientId=cid)


def bottom_patches(xs, ys, txs, tys, z_kin, z_tab):
    """盒子底面的分片 → [(xs, ys, z, 标签), ...]。

    用户 2026-09-13 定的分法: 以台面足迹为界, **足迹之内**的底取橙色面(拍盘触台
    的底线), **足迹之外**暂时取蓝色面(运动学下界)。分界用的是**足迹**(x 与 y 都
    算), 不只是 y —— 盒子 4 m 宽而台只有 1.525 m 宽, 只按 y 切会把台两侧算错。
    至多四片; 完全不重叠时退化成整块底面一片。

    这里不建 0.078 m 的过渡带: 那条带里约束是渐变的(拍盘部分悬在台外), 画成硬边
    是有意的简化, 读数时按拍盘半径打折即可。
    """
    ox0, ox1 = max(xs[0], txs[0]), min(xs[1], txs[1])
    oy0, oy1 = max(ys[0], tys[0]), min(ys[1], tys[1])
    if ox0 >= ox1 or oy0 >= oy1:
        return [(xs, ys, z_kin, '台外')]
    out = []
    if ys[0] < oy0:
        out.append(((xs[0], xs[1]), (ys[0], oy0), z_kin, '台外'))
    if ys[1] > oy1:
        out.append(((xs[0], xs[1]), (oy1, ys[1]), z_kin, '台外'))
    if xs[0] < ox0:
        out.append(((xs[0], ox0), (oy0, oy1), z_kin, '台外'))
    if xs[1] > ox1:
        out.append(((ox1, xs[1]), (oy0, oy1), z_kin, '台外'))
    out.append(((ox0, ox1), (oy0, oy1), z_tab, '台内'))
    return out


def vel_color(v, vmax):
    """0 → 红, vmax → 绿。"""
    t = float(np.clip(v / max(vmax, 1e-6), 0.0, 1.0))
    return [1.0 - 0.85 * t, 0.15 + 0.75 * t, 0.15]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pose', choices=sorted(READY_POSE), default='user1')
    ap.add_argument('--selftest', action='store_true',
                    help='无窗口: 画一遍、打印读数、退出')
    args = ap.parse_args()

    z, v = load_readout(args.pose)
    cid, ids = setup(gui=not args.selftest)

    def rebuild(sl_pose, sl_ladder, sl_arrow, sl_box, store):
        """换姿态 = 重铺所有静态件。返回 (拍心, 法向, 底线, 可行段, z, v)。"""
        name = 'user2' if sl_pose >= 0.5 else 'user1'
        if name != store.get('pose'):
            store['pose'] = name
            z, v = load_readout(name)
            store['z'], store['v'] = z, v
        z, v = store['z'], store['v']
        segs = segments(z, z['dzs'])
        q0 = ready_q8(name)
        drive(cid, ids, 'A', q0)
        drive(cid, ids, 'B', q0)
        c0, n0 = paddle(cid, ids, 'A')
        floor = TABLE_Z + abs(float(z['rim_dz']))

        for it in store['static']:
            p.removeUserDebugItem(it, physicsClientId=cid)
        for b in store['plates']:
            p.removeBody(b, physicsClientId=cid)
        store['static'] = []
        store['plates'] = []
        store['slice_z'] = None       # 换姿态/开关后强制重画切片
        S = store['static']
        store['patches'] = []
        if sl_box >= 0.5:
            for zlo, zhi in segs:
                c = box_corners(z['xlo'], z['xhi'], z['ylo'], z['yhi'],
                                zlo, zhi)
                for a, b in BOX_EDGES:
                    S.append(add_line(cid, c[a], c[b], BOX_COLOR, 2.2))
                # 只画顶面; 底面单独按台面足迹分片画(见下)
                for a, b in rect_path((z['xlo'], z['xhi']),
                                      (z['ylo'], z['yhi']), zhi):
                    S.append(add_line(cid, a, b, BOX_COLOR, 1.2))
            # 底面分片: 台面足迹内 = 橙色(拍盘触台底线), 台外 = 蓝色(运动学下界)
            zk = min(a for a, _ in segs)
            for pxs, pys, pz, kind in bottom_patches(
                    (z['xlo'], z['xhi']), (z['ylo'], z['yhi']),
                    (-TABLE_X, TABLE_X), (-TABLE_Y, TABLE_Y), zk, floor):
                inb = kind == '台内'
                col = FLOOR_COLOR if inb else BOX_COLOR
                for a, b in rect_path(pxs, pys, pz):
                    S.append(add_line(cid, a, b, col, 2.4 if inb else 1.4))
                store['plates'].append(make_plate(
                    cid, pxs, pys, pz,
                    [col[0], col[1], col[2], 0.34 if inb else 0.20]))
                store['patches'].append(
                    (kind, pxs, pys, pz, (pxs[1] - pxs[0]) * (pys[1] - pys[0])))
        if sl_arrow > 1e-3:
            S.append(add_line(cid, c0, c0 + n0 * sl_arrow, [1.0, 0.1, 0.1], 5.0))
        # 拍速梯: 竖条逐段上色(绿快红慢), 摆在**准备姿态拍心附近**而不是盒子
        # 的远角 —— 盒子 x 向 4 m, 摆在 xhi 旁边会跑到视野外(踩过)。
        store['ladder'] = None
        if sl_ladder >= 0.5 and v is not None:
            jy = [str(s) for s in v['dir_labels']].index('+y')
            zs = z['c0'][2] + v['dzs']
            col = v['vmax_mat'][:, jy]
            vmax = float(np.nanmax(col))
            lx, ly = float(c0[0]) + 0.45, float(c0[1])
            n_seg = 0
            for k in range(len(zs) - 1):
                val = col[k]
                if np.isnan(val):
                    continue
                S.append(add_line(cid, [lx, ly, zs[k]], [lx, ly, zs[k + 1]],
                                  vel_color(val, vmax), 7.0))
                n_seg += 1
            ok = col[~np.isnan(col)]
            if ok.size:
                S.append(p.addUserDebugText(
                    f'+y vmax  {ok.min():.2f} .. {ok.max():.2f} m/s',
                    [lx, ly, float(np.nanmin(zs)) - 0.06], [1.0, 1.0, 1.0], 1.1,
                    0, physicsClientId=cid))
                store['ladder'] = (n_seg, float(ok.min()), float(ok.max()),
                                   lx, ly)
        return c0, n0, floor, segs, z, v

    sliders = []
    if not args.selftest:
        sliders.append(p.addUserDebugParameter('1 pose (0=user1 1=user2)',
                                               0.0, 1.0, 0.0,
                                               physicsClientId=cid))
        sliders.append(p.addUserDebugParameter('2 box', 0.0, 1.0, 1.0,
                                               physicsClientId=cid))
        sliders.append(p.addUserDebugParameter('3 slice z [m]', 0.55, 1.70,
                                               0.90, physicsClientId=cid))
        sliders.append(p.addUserDebugParameter('4 ladder (+y 拍速梯)', 0.0, 1.0,
                                               1.0, physicsClientId=cid))
        sliders.append(p.addUserDebugParameter('5 arrow len [m]', 0.0, 0.6,
                                               0.25, physicsClientId=cid))

    store = {'static': [], 'plates': [], 'slice': [], 'slice_z': None,
             'pose': None, 'patches': []}
    first, prev = True, None
    try:
        while p.isConnected(cid):
            if args.selftest:
                # pose box slice ladder arrow
                sl = [1.0 if args.pose == 'user2' else 0.0,
                      1.0, 0.90, 1.0, 0.25]
            else:
                sl = [p.readUserDebugParameter(s, physicsClientId=cid)
                      for s in sliders]
            key = (round(sl[0]), round(sl[1]), round(sl[3]),
                   round(sl[4], 3))
            if first or key != prev:
                c0, n0, floor, segs, z, v = rebuild(
                    sl[0], sl[3], sl[4], sl[1], store)
                prev, first = key, False
                if args.selftest:
                    print(f'pose={store["pose"]}  拍心={np.round(c0, 4)}  '
                          f'法向={np.round(n0, 3)}')
                    print(f'  盒子 x [{z["xlo"]:+.3f}, {z["xhi"]:+.3f}]  '
                          f'y [{z["ylo"]:+.3f}, {z["yhi"]:+.3f}]')
                    print('  可行段 ' + '  '.join(
                        f'z[{a:.3f}, {b:.3f}]' for a, b in segs))
                    pats = store['patches']
                    tot = sum(q[4] for q in pats)
                    print(f'  拍盘触台底线 z={floor:.4f} (台面 {TABLE_Z:.3f} '
                          f'+ 拍盘 {abs(float(z["rim_dz"])):.4f});  '
                          f'底面 {len(pats)} 片, 合计 {tot:.2f} m²')
                    for kind, pxs, pys, pz, ar in pats:
                        print(f'    {kind}  x[{pxs[0]:+.3f},{pxs[1]:+.3f}]  '
                              f'y[{pys[0]:+.3f},{pys[1]:+.3f}]  z={pz:.4f}  '
                              f'{ar:.3f} m² ({ar / tot * 100 if tot else 0:.0f}%)')
                    lad = store.get('ladder')
                    print('  拍速梯 ' + ('未画' if not lad else
                          f'{lad[0]} 段  区间 {lad[1]:.2f}..{lad[2]:.2f} m/s  '
                          f'位置 x={lad[3]:.3f} y={lad[4]:.3f}'))
                    print(f'  调试线 {len(store["static"])} 条 + '
                          f'下界面片 {len(store["plates"])} 块')

            # 高度切片: 只画在可达段内, 且**只在高度真的变了时重画** ——
            # 每帧 remove+add 会在 GUI 刷新线程里闪。
            zsz = float(sl[2])
            if zsz != store['slice_z']:
                store['slice_z'] = zsz
                zz = store['z']
                inside = next(((a, b) for a, b in segments(zz, zz['dzs'])
                               if a <= zsz <= b), None)
                for it in store['slice']:
                    p.removeUserDebugItem(it, physicsClientId=cid)
                store['slice'] = []
                if inside is not None and sl[1] >= 0.5:
                    for a, b in rect_path((zz['xlo'], zz['xhi']),
                                          (zz['ylo'], zz['yhi']), zsz):
                        store['slice'].append(
                            add_line(cid, a, b, SLICE_COLOR, 3.0))
                    mid = (zz['ylo'] + zz['yhi']) / 2
                    tag = np.array([zz['xhi'] + 0.30, mid, zsz])
                    store['slice'].append(
                        add_line(cid, [zz['xhi'] + 0.02, mid, zsz], tag,
                                 SLICE_COLOR, 3.0))
                    store['slice'].append(
                        add_line(cid, tag, tag + [0, 0.15, 0], SLICE_COLOR, 3.0))
            else:
                inside = next(((a, b) for a, b in segments(store['z'],
                                                           store['z']['dzs'])
                               if a <= zsz <= b), None)
            if args.selftest:
                print(f'  切片 z={zsz:.3f} 落在可达段内 = {inside is not None}')
                break
            p.stepSimulation(physicsClientId=cid)
            time.sleep(1.0 / 60.0)
    except KeyboardInterrupt:
        pass
    finally:
        if p.isConnected(cid):
            p.disconnect(physicsClientId=cid)


if __name__ == '__main__':
    main()
