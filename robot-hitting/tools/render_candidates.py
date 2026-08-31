"""fig_3-1 候选机位渲染(诊断用): 换柔和配色 + 自动取景 + 4 机位对比。"""
import os
import numpy as np
import pybullet as p

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URDF = os.path.join(ROOT, 'archives', 'arch_v1_single_arm', 'urdf',
                    'combined_robot_paddle', 'urdf',
                    'combined_robot_paddle_fidelity.urdf')
OUT = os.path.join(ROOT, 'docs', 'q2_figs', '_cand')
os.makedirs(OUT, exist_ok=True)

GRAY_RAIL = (0.62, 0.66, 0.71, 1.0)
GRAY_BASE = (0.48, 0.53, 0.59, 1.0)
ARM_LIGHT = (0.84, 0.86, 0.89, 1.0)
RED_RUBBER = (0.76, 0.23, 0.13, 1.0)


def restyle(cid, body):
    names = {-1: 'BASE(root)'}
    for j in range(p.getNumJoints(body, physicsClientId=cid)):
        info = p.getJointInfo(body, j, physicsClientId=cid)
        names[info[0]] = info[12].decode('utf-8')  # link name
    for vs in p.getVisualShapeData(body, physicsClientId=cid):
        link = vs[1]
        name = names.get(link, '?')
        if any(k in name for k in ('rail', 'slide', 'base', 'BASE')):
            col = GRAY_RAIL if 'rail' in name or 'slide' in name else GRAY_BASE
        elif any(k in name for k in ('paddle', 'handle', 'rubber', 'face')):
            col = RED_RUBBER
        else:
            col = ARM_LIGHT
        p.changeVisualShape(body, link, -1, rgbaColor=col, physicsClientId=cid)
    print('links:', sorted(set(names.values())))


def aabb_center(cid, body, links=None):
    lo = np.array([1e9] * 3)
    hi = np.array([-1e9] * 3)
    rng = links if links is not None else range(-1, p.getNumJoints(body, physicsClientId=cid))
    for link in rng:
        a, b = p.getAABB(body, link, physicsClientId=cid)
        lo = np.minimum(lo, a)
        hi = np.maximum(hi, b)
    c = (lo + hi) / 2
    return c, float(np.max(hi - lo))


def arm_links(cid, body):
    names = {}
    for j in range(p.getNumJoints(body, physicsClientId=cid)):
        info = p.getJointInfo(body, j, physicsClientId=cid)
        names[info[0]] = info[12].decode('utf-8')
    return [ln for ln, nm in names.items()
            if any(k in nm for k in ('link', 'platform', 'face', 'handle',
                                     'rubber', 'ee'))]


def shot(cid, body, tag, eye_off, dist_scale=2.1):
    c, ext = aabb_center(cid, body, arm_links(cid, body))
    d = np.array(eye_off, dtype=float)
    d = d / np.linalg.norm(d)
    eye = c + d * ext * dist_scale
    view = p.computeViewMatrix(cameraEyePosition=eye.tolist(),
                               cameraTargetPosition=c.tolist(),
                               cameraUpVector=[0, 0, 1], physicsClientId=cid)
    proj = p.computeProjectionMatrixFOV(50, 4 / 3, 0.05, 30, physicsClientId=cid)
    _, _, rgba, _, _ = p.getCameraImage(1200, 900, viewMatrix=view,
                                        projectionMatrix=proj,
                                        renderer=p.ER_TINY_RENDERER,
                                        physicsClientId=cid)
    arr = np.asarray(rgba, dtype=np.uint8).reshape(900, 1200, 4)[:, :, :3]
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.imsave(os.path.join(OUT, f'cand_{tag}.png'), arr)
    print('saved', tag)


def main():
    cid = p.connect(p.DIRECT)
    p.setGravity(0, 0, -9.81, physicsClientId=cid)
    body = p.loadURDF(URDF, basePosition=[0, 0, 1.02], useFixedBase=True,
                      flags=p.URDF_USE_INERTIA_FROM_FILE, physicsClientId=cid)
    restyle(cid, body)
    for tag, off in [('A', (2.0, -2.0, 1.4)), ('B', (1.2, -1.8, 1.0)),
                     ('C', (0.5, -2.3, 1.7)), ('D', (-1.8, -1.8, 1.4))]:
        shot(cid, body, tag, off)
    p.disconnect(cid)


if __name__ == '__main__':
    main()
