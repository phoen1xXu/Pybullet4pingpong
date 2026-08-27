"""报告三 E1: 场景几何标定(表 3-1 素材), 2026-08-27。

测: 台面(两 table_link 台面尺寸/台高)、网(高/厚/宽)、球(r_eff)、拍面(胶面
半径/厚度/初始位形 P0 与法向 n)、机器人基座与初始位形; plane.urdf 地面。
输出: data/q3/assets.npz; 打印裸数值。
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import pybullet as p
from src.v2.ball import TABLE_TOP_Z

OUT = os.path.join(ROOT, 'data', 'q3')
os.makedirs(OUT, exist_ok=True)
ROBOT_URDF = os.path.join(
    ROOT, 'src/v2/assets/combined_robot_paddle/urdf/combined_robot_paddle.urdf')
BALL_URDF = os.path.join(ROOT, 'src/v2/assets/ball/urdf/ball.urdf')
TABLE_URDF = os.path.join(ROOT, 'src/v2/assets/table/pingpong_table5.urdf')
INIT = np.array([0.389, -0.295, -1.225, 1.092, -0.139, 0.211, -0.877, -0.220])


def link_names_of(id):
    """joint 名([1])与 link 名([12])两字典。"""
    js = {p.getJointInfo(id, i)[1].decode(): i for i in range(p.getNumJoints(id))}
    ls = {p.getJointInfo(id, i)[12].decode(): i for i in range(p.getNumJoints(id))}
    return js | ls


def aabb(id, link=-1):
    lo, hi = p.getAABB(id, link)
    return np.array(lo), np.array(hi)


def main():
    cid = p.connect(p.DIRECT)
    p.setTimeStep(0.001, physicsClientId=cid)

    robot = p.loadURDF(ROBOT_URDF, basePosition=[0, -2.5, 0], useFixedBase=True,
                       physicsClientId=cid)
    rn = link_names_of(robot)
    idx = np.array([rn['y_slide_joint'], rn['x_slide_joint'], rn['joint2'],
                    rn['joint3'], rn['joint4'], rn['joint5'], rn['joint6'],
                    rn['joint7']])
    for i, j in enumerate(idx):
        p.resetJointState(robot, int(j), float(INIT[i]), 0.0, physicsClientId=cid)
    st = p.getLinkState(robot, rn['red_rubber_link'], physicsClientId=cid)
    P0 = np.array(st[0])
    n = np.array(p.rotateVector(st[1], [0, 0, 1]), dtype=float)
    n /= np.linalg.norm(n)
    rl, rh = aabb(robot, rn['red_rubber_link'])
    rb_dia = np.array([rh[0] - rl[0], rh[1] - rl[1], rh[2] - rl[2]])
    rb_c = (rl + rh) / 2
    robot_pos = np.array(p.getBasePositionAndOrientation(
        robot, physicsClientId=cid)[0])

    table = p.loadURDF(TABLE_URDF, basePosition=[0, 0, 0], useFixedBase=True,
                       physicsClientId=cid)
    tn = link_names_of(table)
    t_links = [i for nm, i in tn.items() if nm.startswith('table_link')]
    tl = min(t_links)
    tlo, thi = aabb(table, tl)
    tC = (tlo + thi) / 2
    tdim = thi - tlo
    # 两块台面并集 = 完整台面
    tlos = [aabb(table, i)[0] for i in t_links]
    this_ = [aabb(table, i)[1] for i in t_links]
    tlo2 = np.min(np.array(tlos), axis=0)
    thi2 = np.max(np.array(this_), axis=0)
    net = tn['net_link']
    nlo, nhi = aabb(table, net)
    ndim = nhi - nlo
    nC = (nlo + nhi) / 2
    table_full = thi2 - tlo2

    ball = p.loadURDF(BALL_URDF, basePosition=[0, 3, 1], physicsClientId=cid)
    blo, bhi = aabb(ball)
    bdim = bhi - blo

    print('robot base(loadURDF) = [0 -2.5 0]  base-link measured COM =',
          np.round(robot_pos, 4))
    print('P0 (rubber)  =', np.round(P0, 4))
    print('face normal  =', np.round(n, 4))
    print('rubber dia   =', np.round(rb_dia, 4), ' center=', np.round(rb_c, 4))
    print('table_link rect (x,y,z) =', np.round(tdim, 4),
          ' center=', np.round(tC, 4))
    print('table full surface (x,y) =', np.round([thi2[0]-tlo2[0], thi2[1]-tlo2[1]], 4),
          ' top=', round(float(thi2[2]), 4))
    print('net size (x,y,z) =', np.round(ndim, 4), ' center=', np.round(nC, 4))
    print('net z range  =', np.round(nHi := nhi[2], 4), 'top-above-table=',
          round(float(nhi[2] - thi[2]), 4), 'thick=', round(float(ndim[1]), 4))
    print('ball dim     =', np.round(bdim, 4))
    print('TABLE_TOP_Z const =', TABLE_TOP_Z,
          ' measured table_top =', round(float(thi[2]), 4))
    np.savez(os.path.join(OUT, 'assets.npz'), robot_base=robot_pos,
             robot_base_cfg=np.array([0.0, -2.5, 0.0]), P0=P0, n=n,
             rubber_dia=rb_dia, rubber_center=rb_c,
             table_link_dim=tdim, table_link_center=tC,
             table_full_dim=table_full, table_full_lo=tlo2, table_full_hi=thi2,
             net_dim=ndim, net_center=nC, net_top=nhi[2],
             table_top=thi[2], ball_dim=bdim, init=INIT)
    print('saved', os.path.join(OUT, 'assets.npz'))


if __name__ == '__main__':
    main()
