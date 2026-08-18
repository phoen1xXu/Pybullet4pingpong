# tools/diagnose_v4b.py
"""区分『球不可达』(需改 hit box) vs 『策略瞄不准』(RL 可自愈)。"""
import os
import sys
from collections import Counter

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from src.hitting_env_v4_selfplay import HittingEnvV4SelfPlay
from src.scene_setup import BallisticBallLauncher

MODEL   = os.path.join(PROJECT_ROOT, 'runs/sac_stage3_target_random/final_model.zip')
VECNORM = os.path.join(PROJECT_ROOT, 'runs/sac_stage3_target_random/vec_normalize.pkl')
N_EPISODES = 60

from src.config import TABLE_GEOMETRY
TABLE_W, TABLE_L = TABLE_GEOMETRY.width, TABLE_GEOMETRY.length
LAUNCH_X_RANGE = (-0.48 * TABLE_W,  0.48 * TABLE_W)
LAUNCH_Y_RANGE = (-0.45 * TABLE_L, -0.20 * TABLE_L)


def to_local(traj_world, agent):
    """世界轨迹 → 当前 agent 局部系（B 绕 Z 转 180°）。"""
    t = np.asarray(traj_world, dtype=np.float64).reshape(-1, 3).copy()
    if agent == 'B':
        t[:, 0] *= -1.0
        t[:, 1] *= -1.0
    return t


def box_gap(traj_local, low, high):
    """轨迹到 hit box 的最小距离。0 = 有轨迹点落在盒内（可达）。"""
    if traj_local is None or len(traj_local) == 0:
        return np.nan
    over = np.maximum(traj_local - high, 0.0)
    under = np.maximum(low - traj_local, 0.0)
    return float(np.min(np.linalg.norm(over + under, axis=1)))


def q(name, arr, unit='m'):
    a = np.asarray([v for v in arr if np.isfinite(v)], dtype=float)
    if a.size == 0:
        print(f'    {name:22s} (无样本)')
        return
    print(f'    {name:22s} n={a.size:3d}  '
          f'中位数={np.median(a):.3f}{unit}  '
          f'p90={np.percentile(a, 90):.3f}{unit}  '
          f'max={a.max():.3f}{unit}')


def check_mirror_symmetry(env, hit_point_local=(0.1, -1.2, 1.0),
                          normal_local=(0.05, 0.9, 0.3)):
    """给 A 和 B 喂『镜像等价』的同一个局部动作，对比世界姿态与 IK 解。

    通过标准：
      1) q_B_world ≈ Q_Z180 ⊗ q_A_world  （姿态镜像等价）
      2) max|qA - qB| < 0.05 rad          （关节构型一致）
    原为 HittingEnvV4SelfPlay 类方法，重构后移为独立诊断函数。
    """
    import pybullet as p
    out = {}
    for agent in ('A', 'B'):
        ctrl = env._get_controller(agent)
        hp = env._local_to_world(agent, np.array(hit_point_local), is_vec=False)
        nl = np.array(normal_local, dtype=np.float64)
        nl = nl / np.linalg.norm(nl)
        orn = env._make_target_orientation(agent, ctrl, nl)
        q = ctrl.solve_ik(hp, orn)
        out[agent] = {'hit': np.round(hp, 3),
                      'orn': np.round(np.array(orn), 4),
                      'q': np.round(np.array(q), 3)}

    _, expected_b = p.multiplyTransforms(
        [0, 0, 0], list(env.Q_Z180),
        [0, 0, 0], [float(v) for v in out['A']['orn']])
    expected_b = np.array(expected_b)

    print("=== Mirror symmetry check ===")
    for a in ('A', 'B'):
        print(f"  {a}: hit={out[a]['hit']}  orn={out[a]['orn']}")
        print(f"      q = {out[a]['q']}")
    print(f"  期望 q_B_world (= Q_Z180 ⊗ q_A) = {np.round(expected_b, 4)}")
    d_orn = min(np.linalg.norm(np.array(out['B']['orn']) - expected_b),
                np.linalg.norm(np.array(out['B']['orn']) + expected_b))
    dq = np.abs(np.array(out['A']['q']) - np.array(out['B']['q']))
    print(f"  姿态误差 |Δorn| = {d_orn:.5f}   （应 < 1e-5）")
    print(f"  |qA - qB| = {np.round(dq, 4)}   max = {dq.max():.5f}  "
          f"（应 < 0.05）")
    print("  → " + ("PASS ✓" if (d_orn < 1e-4 and dq.max() < 0.05)
                    else "FAIL ✗"))
    return out


def main():
    for pth in (MODEL, VECNORM):
        if not os.path.exists(pth):
            raise FileNotFoundError(f'找不到 {pth}')

    BallisticBallLauncher.TARGET_X_RANGE = LAUNCH_X_RANGE
    BallisticBallLauncher.TARGET_Y_RANGE = LAUNCH_Y_RANGE

    base = HittingEnvV4SelfPlay(render_mode=None, verbose=False)
    box_low = base._hit_box_low.copy()
    box_high = base._hit_box_high.copy()
    obs_low = base._obs_low.copy()
    obs_high = base._obs_high.copy()

    venv = DummyVecEnv([lambda: base])
    venv = VecNormalize.load(VECNORM, venv)
    venv.training = False
    venv.norm_reward = False
    model = SAC.load(MODEL, env=venv)

    recs = []
    obs = venv.reset()
    ep = 0
    swing = 0
    guard = 0
    while ep < N_EPISODES and guard < 6000:
        guard += 1
        agent = base.current_agent
        traj = base.predicted_trajectory
        tl = to_local(traj, agent) if traj else None
        gap = box_gap(tl, box_low, box_high)

        # 轨迹在局部系里的跨度（诊断球飞到哪儿去了）
        if tl is not None and len(tl):
            ty = (float(tl[:, 1].min()), float(tl[:, 1].max()))
            tz = (float(tl[:, 2].min()), float(tl[:, 2].max()))
        else:
            ty = tz = (np.nan, np.nan)

        raw = venv.get_original_obs()[0].copy()
        action, _ = model.predict(obs, deterministic=True)
        act = np.asarray(action).reshape(-1)[:9].copy()
        obs, _, dones, infos = venv.step(action)
        info = infos[0]

        recs.append(dict(
            swing=swing, outcome=info.get('outcome', '?'),
            gap=gap, dpath=float(info.get('distance_to_path', np.nan)),
            raw=raw, act=act, ty=ty, tz=tz,
        ))
        swing += 1
        if dones[0]:
            ep += 1
            swing = 0

    n = len(recs)
    print(f'\n================ {ep} 局 / {n} 次挥拍 ================')

    # ---- 1. 逐拍条件成功率 ----
    print('\n[1] 逐拍条件成功率（分布偏移的直接证据）')
    for k in range(6):
        sub = [r for r in recs if r['swing'] == k]
        if not sub:
            break
        ok = sum(r['outcome'] == 'hit_and_land_opponent' for r in sub)
        print(f'    第{k+1}拍  尝试{len(sub):3d}  成功{ok:3d}  '
              f'{ok/len(sub)*100:5.1f}%')

    # ---- 2. 可达性：核心判据 ----
    print('\n[2] 球是否落在 hit box 内（gap=0 即可达）')
    print(f'    hit box  y∈[{box_low[1]:.2f},{box_high[1]:.2f}]  '
          f'z∈[{box_low[2]:.2f},{box_high[2]:.2f}]')
    miss = [r for r in recs if r['outcome'] == 'missed']
    succ = [r for r in recs if r['outcome'] == 'hit_and_land_opponent']
    unreach = [r for r in recs if np.isfinite(r['gap']) and r['gap'] > 0.02]
    print(f'    不可达占比 = {len(unreach)/max(n,1)*100:.1f}%  ({len(unreach)}/{n})')
    if unreach:
        c = Counter(r['outcome'] for r in unreach)
        print(f'    不可达时的 outcome = {dict(c)}')
    q('gap (missed)', [r['gap'] for r in miss])
    q('gap (success)', [r['gap'] for r in succ])

    print('\n[3] 实际选点离轨迹多远（distance_to_path）')
    q('dpath (missed)', [r['dpath'] for r in miss])
    q('dpath (success)', [r['dpath'] for r in succ])

    # ---- 4. 轨迹跨度 vs box ----
    print('\n[4] 预测轨迹在局部系的跨度（看球飞去哪了）')
    for tag, sub in (('missed', miss), ('success', succ)):
        if not sub:
            continue
        ymin = np.median([r['ty'][0] for r in sub])
        ymax = np.median([r['ty'][1] for r in sub])
        zmin = np.median([r['tz'][0] for r in sub])
        zmax = np.median([r['tz'][1] for r in sub])
        print(f'    {tag:8s} y中位跨度=[{ymin:+.2f},{ymax:+.2f}]  '
              f'z中位跨度=[{zmin:+.2f},{zmax:+.2f}]')

    # ---- 5. 动作是否顶到 box 边界 ----
    print('\n[5] 动作 hit_pos 贴边率（>10% 说明 box 限制了策略）')
    for i, nm in enumerate(['hit_x', 'hit_y', 'hit_z']):
        v = np.array([r['act'][i] for r in recs])
        span = box_high[i] - box_low[i]
        hi = np.mean(v > box_high[i] - 0.05 * span) * 100
        lo = np.mean(v < box_low[i] + 0.05 * span) * 100
        flag = '  <<<' if max(hi, lo) > 10 else ''
        print(f'    {nm:6s} 贴上界{hi:5.1f}%  贴下界{lo:5.1f}%  '
              f'实测[{v.min():+.2f},{v.max():+.2f}]{flag}')

    # ---- 6. obs[2] 裁剪 ----
    print('\n[6] max_height 撞界率（按 outcome 拆分）')
    for tag, sub in (('missed', miss), ('success', succ)):
        if not sub:
            continue
        r2 = np.array([r['raw'][2] for r in sub])
        print(f'    {tag:8s} 撞上界 {np.mean(r2 >= obs_high[2]-1e-5)*100:5.1f}%')

    print('\n--- outcome 总览 ---')
    for k, v in Counter(r['outcome'] for r in recs).most_common():
        print(f'    {k:28s} {v/n*100:5.1f}%  ({v})')

    venv.close()


if __name__ == '__main__':
    main()
