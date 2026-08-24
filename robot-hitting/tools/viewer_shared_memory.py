#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Open3D 渲染弹窗(渲染侧, 只读共享内存, 不作为物理进程)。

订阅物理进程(state_publisher)发布到共享内存的最新状态, 用 Open3D(Filament PBR)
弹窗显示机器人挥拍/球的运动。渲染循环只做"读缓冲 + 更新网格", 不走物理步进。

注意: 本脚本会 import pybullet, 但只把它当 URDF 解析器(DIRECT 连接解析视觉几何后
立即断开), 不发任何物理指令、不渲染。

用法:
    终端 A(物理侧): python tools/playback_policy.py --ckpt <zip>
    终端 B(渲染侧): python tools/viewer_shared_memory.py

参数: --eye/--target/--fov 相机; --no-interp 关闭帧间插值; --probe 只打印结构退出。
依赖: open3d, trimesh(网格文件解析), pybullet(仅 URDF 解析)。
"""
import argparse
import os
import sys
import time

import numpy as np

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)
from state_publisher import SharedStateReader                 # noqa: E402

_SRC = os.path.abspath(os.path.join(_DIR, '..'))
ROBOT_URDF = os.path.join(_SRC, 'src', 'v2', 'assets', 'combined_robot_paddle',
                          'urdf', 'combined_robot_paddle.urdf')
TABLE_URDF = os.path.join(_SRC, 'src', 'v2', 'assets', 'table', 'pingpong_table5.urdf')
BALL_URDF = os.path.join(_SRC, 'src', 'v2', 'assets', 'ball', 'urdf', 'ball.urdf')
_DFLT_MAX_FACES = 3000          # 大网格先精简再上传(单色几何简化无观感损失)


def _pybullet_parse_visuals(urdf_path, max_faces=_DFLT_MAX_FACES):
    """用 pybullet 作 URDF 解析器(DIRECT, 不开渲染), 返回每 link 的 Open3D 网格。

    返回 (link_names, meshes, colors):
      link_names[i] 与 pybullet link 索引一致(0=base, i>=1=关节 i-1 的子 link),
      meshes[i] 为该 link 全部视觉几何合并后的 Open3D 网格(link 局部系),
      colors[i] 为合并后的顶点色 (N,3) float32。
    与发布侧 getLinkState(i) 的索引天然对齐, 无需名字映射。
    """
    import pybullet as p
    import pybullet_data
    import trimesh
    import open3d as o3d

    cid = p.connect(p.DIRECT)
    try:
        p.setAdditionalSearchPath(os.path.dirname(urdf_path))
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        body = p.loadURDF(urdf_path, useFixedBase=True)
        n_links = p.getNumJoints(body) + 1
        base_name = p.getBodyInfo(body)[0].decode()
        names = [base_name] + [p.getJointInfo(body, j)[12].decode()
                               for j in range(n_links - 1)]
        name2idx = {n: i for i, n in enumerate(names)}

        rows = p.getVisualShapeData(body)
        # 本机自编译 pybullet 的行首列不是 link 索引(全部恒 0), 统一按 URDF 声明序归因:
        # getVisualShapeData 的行序 == URDF 文件内 <visual> 声明顺序。
        visual_links = _visual_links_from_urdf(urdf_path)
        if len(visual_links) != len(rows):
            raise RuntimeError(
                f'visual 序不匹配: 引擎 {len(rows)} vs XML {len(visual_links)}({urdf_path})')

        per_link = {i: [] for i in range(n_links)}
        for row, link_name in zip(rows, visual_links):
            link = name2idx[link_name]
            _idx, gtype, dims, fname, lpos, lquat, rgba = row[1], row[2], row[3], \
                row[4], row[5], row[6], row[7]
            g = _visual_shape_to_trimesh(p, urdf_path, gtype, dims, fname,
                                         lpos, lquat, rgba)
            if g is not None:
                per_link[link].append(g)

        meshes, colors = [], []
        for i in range(n_links):
            o3dm, o3dc = None, None
            for g in per_link.get(i, []):
                m = _trimesh_to_o3d(g, max_faces)
                if o3dm is None:
                    o3dm, o3dc = m
                else:
                    o3dm += m[0]
                    o3dc = np.vstack([o3dc, m[1]])
            if o3dm is None:
                o3dm = o3d.geometry.TriangleMesh()
                o3dc = np.zeros((0, 3), dtype=np.float32)
            meshes.append(o3dm)
            colors.append(o3dc)
        return names, meshes, colors
    finally:
        p.disconnect(cid)


def _visual_links_from_urdf(urdf_path):
    """按 URDF 文件声明顺序返回每个 <visual> 所属的 link 名列表。"""
    import xml.etree.ElementTree as ET
    root = ET.parse(urdf_path).getroot()
    out = []
    for link in root.findall('link'):
        for _v in link.findall('visual'):
            out.append(link.get('name'))
    return out


def _visual_shape_to_trimesh(p, urdf_path, gtype, dims, fname, lpos, lquat, rgba):
    """pybullet 视觉形状 → trimesh 几何(link 局部系), 失败返回 None。"""
    import trimesh
    try:
        if gtype == p.GEOM_MESH:
            fname = fname.decode() if isinstance(fname, bytes) else str(fname)
            cands = [fname]
            if not os.path.isabs(fname):
                cands.insert(0, os.path.join(os.path.dirname(urdf_path), fname))
            path = next((c for c in cands if os.path.exists(c)), None)
            if path is None:
                return None
            g = trimesh.load(path)
            if len(dims) >= 4:                       # dims[1:4] = 缩放(本build)
                g = g.scale(np.asarray(dims, dtype=float)[:3])
        elif gtype == p.GEOM_BOX:
            g = trimesh.creation.box(extents=np.asarray(dims))
        elif gtype == p.GEOM_SPHERE:
            g = trimesh.creation.icosphere(subdivisions=3, radius=float(dims[0]))
        elif gtype == p.GEOM_CYLINDER:
            g = trimesh.creation.cylinder(radius=float(dims[0]), height=float(dims[1]),
                                          sections=32)
        elif gtype == p.GEOM_CAPSULE:
            import trimesh.creation
            g = trimesh.creation.capsule(radius=float(dims[0]),
                                         height=max(0.0, float(dims[1]) - 2 * float(dims[0])))
        else:
            return None
        g.apply_transform(trimesh.transformations.quaternion_matrix(
            [lquat[3], *lquat[:3]]))
        g.apply_translation(np.asarray(lpos))
        c = np.asarray(rgba[:3], dtype=np.float32)
        g.visual.vertex_colors = np.tile(c, (len(g.vertices), 1))
        return g
    except Exception:
        return None


def _trimesh_to_o3d(mesh, max_faces=0):
    import open3d as o3d
    verts = np.ascontiguousarray(np.asarray(mesh.vertices, dtype=np.float64))
    # 注意 trimesh 5.0 的 mesh.triangles 是 (N,3,3) 顶点坐标, 面索引要用 mesh.faces
    tris = np.ascontiguousarray(np.asarray(mesh.faces, dtype=np.int32))
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(verts),
                                  o3d.utility.Vector3iVector(tris))
    m.compute_vertex_normals()
    try:
        vc = np.asarray(mesh.visual.vertex_colors, dtype=np.float32)
    except Exception:
        vc = np.zeros((0, 4), dtype=np.float32)
    if vc.ndim == 2 and len(vc) == len(verts) and len(vc):
        vc3 = vc[:, :3].astype(np.float32)
        if vc3.max() > 1.5:                        # uint8 0-255 → 0-1
            vc3 = vc3 / 255.0
        m.vertex_colors = o3d.utility.Vector3dVector(vc3.astype(np.float64))
        cols = vc3
    else:
        m.paint_uniform_color([0.8, 0.8, 0.84])
        cols = np.full((len(verts), 3), 0.8, dtype=np.float32)
    if max_faces > 0 and len(tris) > max_faces:
        mean_c = cols.mean(axis=0)
        try:
            m = m.simplify_quadric_decimation(int(max_faces))
            m.paint_uniform_color(mean_c.astype(np.float64))   # 精简掉逐顶点色, 重涂均值
            m.compute_vertex_normals()
            cols = np.full((len(m.vertices), 3), mean_c, dtype=np.float32)
        except Exception:
            pass
    return m, cols


def _lookat_extrinsic(eye, target, up=(0., 0., 1.)):
    eye = np.asarray(eye, dtype=np.float64)
    f = np.asarray(target, dtype=np.float64) - eye
    f = f / (np.linalg.norm(f) or 1.0)
    up = np.asarray(up, dtype=np.float64)
    r = np.cross(f, up)
    r = r / (np.linalg.norm(r) or 1.0)
    u = np.cross(r, f)
    R = np.stack([r, u, -f], axis=1)
    t = -R @ eye
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, t
    return M


def _pose_to_matrix(pos, quat):
    q = np.asarray(quat, dtype=np.float64)
    nq = np.linalg.norm(q)
    if nq == 0:
        q = np.array([1.0, 0.0, 0.0, 0.0])
    else:
        q = q / nq
    w, x, y, z = q
    r = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    M = np.eye(4)
    M[:3, :3] = r
    M[:3, 3] = np.asarray(pos, dtype=np.float64)
    return M


def probe():
    for label, path in (('robot', ROBOT_URDF), ('table', TABLE_URDF), ('ball', BALL_URDF)):
        print(f'{label}: {path}')
        names, meshes, _ = _pybullet_parse_visuals(path)
        for i, (n, m) in enumerate(zip(names, meshes)):
            print(f'  [{i:2d}] {n:<26s} verts={len(m.vertices):6d} tris={len(m.triangles):6d}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shm-name', default='pp_viewer_state')
    ap.add_argument('--eye', nargs=3, type=float, default=[1.6, -3.2, 1.6])
    ap.add_argument('--target', nargs=3, type=float, default=[0.0, 0.3, 0.7])
    ap.add_argument('--fov', type=float, default=55.0)
    ap.add_argument('--max-faces', type=int, default=_DFLT_MAX_FACES,
                    help='大网格精简阈值(0=不精简)')
    ap.add_argument('--no-interp', action='store_true')
    ap.add_argument('--probe', action='store_true')
    args = ap.parse_args()

    if args.probe:
        probe()
        return

    import open3d as o3d
    link_names, link_meshes, _ = _pybullet_parse_visuals(ROBOT_URDF, args.max_faces)
    base_verts = [np.asarray(m.vertices, dtype=np.float32) for m in link_meshes]
    base_norms = [np.asarray(m.vertex_normals, dtype=np.float32) for m in link_meshes]
    n_links = len(link_meshes)

    ball_mesh = _pybullet_parse_visuals(BALL_URDF, args.max_faces)[1][0]
    ballV = np.asarray(ball_mesh.vertices, dtype=np.float32)
    ballN = np.asarray(ball_mesh.vertex_normals, dtype=np.float32)

    _, table_meshes, _ = _pybullet_parse_visuals(TABLE_URDF, args.max_faces)
    ground = _ground_plane()

    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(window_name='PyBullet x Open3D (shared-memory)',
                      width=1280, height=720)
    for m in link_meshes:
        if len(m.vertices):
            vis.add_geometry(m)
    if len(ball_mesh.vertices):
        vis.add_geometry(ball_mesh)
    for m in table_meshes:
        if len(m.vertices):
            vis.add_geometry(m)
    vis.add_geometry(ground)

    # 相机: fov → 针孔参数, extrinsic 由 eye/target 反推
    ctr = vis.get_view_control()
    cparams = ctr.convert_to_pinhole_camera_parameters()
    w, h = 1280, 720
    fy = (h / 2.0) / np.tan(np.deg2rad(args.fov) / 2.0)
    fx = fy
    cparams.intrinsic.set_intrinsics(w, h, fx, fy, w / 2.0, h / 2.0)
    cparams.extrinsic = _lookat_extrinsic(args.eye, args.target)
    ctr.convert_from_pinhole_camera_parameters(cparams)

    reader = SharedStateReader(name=args.shm_name,
                               on_retry=lambda m: print(m, end='\r', flush=True))
    assert n_links == reader.n_links, \
        f'link 数不匹配: 物理侧 {reader.n_links} vs 渲染侧 {n_links}'

    hist = [(0.0, None, None), (0.0, None, None)]   # [(t, fid, poses)]

    def apply_mesh(mesh, mat, base_v, base_n):
        if not len(base_v):
            return
        mesh.vertices = o3d.utility.Vector3dVector(
            (mat @ np.c_[base_v, np.ones(len(base_v))].T).T[:, :3])
        mesh.vertex_normals = o3d.utility.Vector3dVector((mat[:3, :3] @ base_n.T).T)
        vis.update_geometry(mesh)

    n_frames = 0
    t_last = time.monotonic()

    def frame_cb(v):
        nonlocal n_frames, t_last
        fid, step, poses = reader.snapshot()
        now = time.monotonic()
        if hist[1][1] != fid:
            hist[0], hist[1] = hist[1], (now, fid, poses)
        if args.no_interp or hist[0][1] is None:
            poses_use = poses
        else:
            (t0, f0, p0), (t1, f1, p1) = hist[0], hist[1]
            a = min(1.0, max(0.0, (now - t0) / max(1e-9, t1 - t0)))
            poses_use = [_lerp(a, a0, a1) for a0, a1 in zip(p0, p1)]

        for i in range(n_links):
            apply_mesh(link_meshes[i], _pose_to_matrix(*poses_use[i]),
                       base_verts[i], base_norms[i])
        apply_mesh(ball_mesh, _pose_to_matrix(*poses_use[-1]), ballV, ballN)

        vis.poll_events()
        vis.update_renderer()
        n_frames += 1
        if n_frames % 60 == 0:
            dt = now - t_last
            t_last = now
            sys.stdout.write(f'\rfps {60.0 / dt:5.1f} frames {n_frames:6d} step {step:6d}')
            sys.stdout.flush()
        return False

    vis.register_animation_callback(frame_cb)
    print(f'\n[viewer] {n_links} links 已订阅 {args.shm_name}; 左键旋转/滚轮缩放/中键平移; '
          f'关窗退出', flush=True)
    try:
        vis.run()
    finally:
        vis.destroy_window()
        reader.close()


def _ground_plane():
    import open3d as o3d
    g = o3d.geometry.TriangleMesh.create_box(width=8.0, height=8.0, depth=0.02)
    g.translate([-4.0, -4.9, -0.01])
    g.paint_uniform_color([0.42, 0.46, 0.5])
    g.compute_vertex_normals()
    return g


def _lerp(a, x0, x1):
    p0, q0 = x0
    p1, q1 = x1
    p = (1 - a) * np.asarray(p0) + a * np.asarray(p1)
    qa, qb = np.asarray(q0), np.asarray(q1)
    d = float(np.dot(qa, qb))
    if d < 0:
        qb = -qb
    q = (1 - a) * qa + a * qb
    nq = np.linalg.norm(q)
    return tuple(p), tuple(q / (nq or 1.0))


if __name__ == '__main__':
    main()