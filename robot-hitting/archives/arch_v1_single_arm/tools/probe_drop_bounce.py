# tools/probe_drop_bounce.py
"""落球标定探针 —— 量 PyBullet 实际弹跳的两个常数, 喂给 serve_solver。

动机(SPEC_new_env.md §5.2 误差表 / §5.5): 发球求解器的弹跳传播用理想模型
v⁺ = (μ·vx, μ·vy, −e·vz⁻), 而 e/μ 不该抄 config 字面量 —— PyBullet 沿 Bullet 的
接触求解器对两刚体系数有自己的组合规则, 台面 URDF 又只带质量不带动力学
(系数全是 scene_setup.py:285 起的 changeDynamics 补的)。本探针在**阶段一口径**
(无气动, 球只受重力)下直接量:

  e   = −vz⁺/vz⁻   法向恢复比
  μ   = vy⁺/vy⁻     切向保留(发球在 yz 平面内, x 置零)
  z_c = 接触检测那一步的球心高度(理想判据 0.78, 差值 = 接触模型偏移)
  ω⁺  = 弹起角速度大小(摩擦耦合送进来的旋转, 印证"spin 未建模"的量级)

复刻的动力学(与 src/scene_setup.py 的装载逐项一致, 不 import 场景件):
  球   mass 0.0027 / restitution 0.93 / lateral 0.35 / spinning 0.035 / 阻尼 0
  台   每 link restitution 0.90 / lateral 0.35 / spinning 0.035 / 阻尼 0
       (net_link 例外, 本探针球不碰网)
  重力 默认 9.81(与 IK 层/求解器默认同); --gravity 9.8 出对照读数 ——
       旧基类环境用的是 -9.8(hitting_env_base.py:104), 两口径都要有数。

用法(在 archives/arch_v1_single_arm 下):
  ../../.venv311/Scripts/python.exe tools/probe_drop_bounce.py
  ../../.venv311/Scripts/python.exe tools/probe_drop_bounce.py --gravity 9.8
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import pybullet as p

TABLE_URDF = os.path.join(ROOT, 'urdf', 'table', 'pingpong_table5.urdf')

# src/config.py 口径(硬编码以保持本探针不依赖场景装载, 与 probe_rail_modes 同款)
BALL_MASS, BALL_R = 0.0027, 0.020
BALL_REST, BALL_LAT, BALL_SPIN = 0.93, 0.35, 0.035
TABLE_REST, TABLE_LAT, TABLE_SPIN = 0.90, 0.35, 0.035
DT = 1.0 / 240.0
IDEAL_CONTACT_Z = 0.78          # 台面 0.76 + 球半径 0.02


def build_world(gravity):
    cid = p.connect(p.DIRECT)
    p.setGravity(0, 0, -gravity, physicsClientId=cid)
    p.setTimeStep(DT, physicsClientId=cid)
    # 不设 physicsEngineParameter —— scene_setup 也没设, 口径一致
    table = p.loadURDF(TABLE_URDF, basePosition=[0, 0, 0], useFixedBase=True,
                       physicsClientId=cid)
    for i in range(-1, p.getNumJoints(table, physicsClientId=cid)):
        p.changeDynamics(table, i, restitution=TABLE_REST,
                         lateralFriction=TABLE_LAT, spinningFriction=TABLE_SPIN,
                         linearDamping=0.0, angularDamping=0.0,
                         physicsClientId=cid)
    ball = p.createMultiBody(
        baseMass=BALL_MASS,
        baseCollisionShapeIndex=p.createCollisionShape(
            p.GEOM_SPHERE, radius=BALL_R, physicsClientId=cid),
        basePosition=[0.0, 0.5, 1.0], physicsClientId=cid)
    p.changeDynamics(ball, -1, restitution=BALL_REST, lateralFriction=BALL_LAT,
                     spinningFriction=BALL_SPIN, linearDamping=0.0,
                     angularDamping=0.0, physicsClientId=cid)
    return cid, table, ball


def one_drop(cid, table, ball, h, vh, max_steps=2400):
    """一次落球: 返回 (e, mu, z_contact, omega_post)。

    落点 (0, 0.8): 在台面半边 table_link_1(y∈[0,1.37]) 上、离网 0.8 m;
    最远组合 h=2.0/vh=4 的水平行程 ≈2.0 m 仍落在台内(端线 y=−1.37), 且球过
    网带(y≈0)时高度 >1.4 m 碰不到网。台是两个 link 各半边(实测 AABB),
    接触按 link 过滤掉网。
    """
    p.resetBasePositionAndOrientation(ball, [0.0, 0.8, h], [0, 0, 0, 1],
                                      physicsClientId=cid)
    p.resetBaseVelocity(ball, [0.0, -vh, 0.0], [0, 0, 0], physicsClientId=cid)

    prev_v = np.array([0.0, -vh, 0.0])
    for _ in range(max_steps):
        p.stepSimulation(cid)
        v, _ = p.getBaseVelocity(ball, physicsClientId=cid)
        v = np.asarray(v)
        cps = p.getContactPoints(ball, table, physicsClientId=cid)
        on_table = [c for c in cps if c[4] in (0, 1)]   # c[4]=linkIndexB: 0/1=台面, 2=网
        if on_table:
            xyz, _ = p.getBasePositionAndOrientation(ball, physicsClientId=cid)
            _, w = p.getBaseVelocity(ball, physicsClientId=cid)
            e = -v[2] / prev_v[2]                       # prev_v[2] < 0
            mu = v[1] / prev_v[1] if prev_v[1] != 0.0 else float('nan')
            return float(e), float(mu), float(xyz[2]), float(np.linalg.norm(w))
        prev_v = v
    raise RuntimeError(f'h={h} vh={vh}: {max_steps} 步内未触台')


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument('--gravity', type=float, default=9.81)
    args = ap.parse_args()

    cid, table, ball = build_world(args.gravity)
    tops = [p.getAABB(table, i, physicsClientId=cid)[1][2]
            for i in (0, 1)]                            # 两个台面 link 的顶
    print(f'gravity={args.gravity:.2f}  table_top_z={max(tops):.4f}'
          f'  (两个台面 link 实测, 网顶 0.9125)')

    heights = [1.0, 1.5, 2.0]          # 触台 vz ≈ 2.7 / 4.3 / 5.7 m/s
    speeds = [0.0, 2.0, 4.0]           # 来球水平速度档
    rows = []
    print(f'{"h":>4} {"vh":>4} | {"e":>7} {"mu":>7} {"z_c":>7} {"|w+|":>7}'
          f' | {"vz-":>6} {"vz+":>6}')
    for h in heights:
        for vh in speeds:
            e, mu, z_c, w = one_drop(cid, table, ball, h, vh)
            vz_in = -np.sqrt(2 * args.gravity * max(h - IDEAL_CONTACT_Z, 0.0))
            vz_out = e * abs(vz_in)
            rows.append((e, mu, z_c, w))
            print(f'{h:4.1f} {vh:4.1f} | {e:7.4f} {mu:7.4f} {z_c:7.4f}'
                  f' {w:7.3f} | {-vz_in:6.2f} {vz_out:6.2f}')

    es = [r[0] for r in rows]
    mus = [r[1] for r in rows if not np.isnan(r[1])]
    zcs = [r[2] for r in rows]
    print(f'\nmedian e  = {np.median(es):.4f}   '
          f'(serve_solver: bounce_restitution)')
    print(f'median mu = {np.median(mus):.4f}   '
          f'(serve_solver: tangential_retention)')
    print(f'z_contact = [{min(zcs):.4f}, {max(zcs):.4f}]  '
          f'(理想判据 {IDEAL_CONTACT_Z}; 偏移量并入求解器常数或如实标注)')
    p.disconnect(cid)


if __name__ == '__main__':
    main()
