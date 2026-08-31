"""报告四批 C: 动作空间利用审计(2026-08-27)。

C1 动作空间统计: 2a(单臂, 训练分布)与 4b(双臂自对弈, 当前最强)
    各自策略实际输出的 9D 动作分布: 每维 mean/std/min/max + 边界触达率
    —— vy 饱和(std≈0) 的正式证据, 图 6-6 数据。
C2 意图→落点单轴灵敏度: 固定来球(训练点)/固定目标, 基准动作逐轴扰动
    (hit_xyz / swing_xyz × ±0.02/0.05/0.10), 每条 3 个全局 seed,
    统计各轴落点响应 slope 与成功率 —— 图 7-2 数据。
输出: data/q5/action_audit.npz (audit2a, audit4b, sens)。
"""
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.abspath('archives/arch_v1_single_arm'))
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from src.hitting_env_v3 import HittingEnvV3
from src.hitting_env_v4_selfplay import HittingEnvV4SelfPlay
from src.training.launch_config import LaunchConfig
from src.config import TABLE_GEOMETRY

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   'data', 'q4')
os.makedirs(OUT, exist_ok=True)
W, L = TABLE_GEOMETRY.width, TABLE_GEOMETRY.length
AXES = ['hit_x', 'hit_y', 'hit_z', 'n_x', 'n_y', 'n_z',
        'swing_x', 'swing_y', 'swing_z']
R2A = 'archives/arch_v1_single_arm/runs/sac_stage2a_wide'
R4B = 'archives/arch_v1_single_arm/runs/sac_stage4b_spread'


def load_v3(model_dir):
    cfg = LaunchConfig(serve_x_range=(-0.48 * W, 0.48 * W),
                       serve_y_range=(-0.45 * L, -0.20 * L))
    venv = DummyVecEnv([lambda: HittingEnvV3(render_mode=None,
                                             launch_config=cfg)])
    venv = VecNormalize.load(os.path.join(model_dir, 'vec_normalize.pkl'), venv)
    venv.training = False
    model = SAC.load(os.path.join(model_dir, 'final_model.zip'), env=venv)
    return model, venv


def load_v4(model_dir):
    cfg = LaunchConfig(serve_x_range=(-0.48 * W, 0.48 * W),
                       serve_y_range=(-0.45 * L, -0.20 * L),
                       return_target_x_range=(-0.5, 0.5),
                       return_target_y_range=(0.45, 1.05),
                       r_landing_precision_decay=3.5,
                       r_landing_precision_scale=35.0)
    venv = DummyVecEnv([lambda: HittingEnvV4SelfPlay(render_mode=None,
                                                     launch_config=cfg)])
    venv = VecNormalize.load(os.path.join(model_dir, 'vec_normalize.pkl'), venv)
    venv.training = False
    model = SAC.load(os.path.join(model_dir, 'final_model.zip'), env=venv)
    return model, venv


def act_stats(acts):
    """acts: (N, 9) 实际输出动作; 返回每维统计 + 边界触达率(占 Box 宽度 1%)。"""
    lo = np.array([-1.0, -1.8, 0.85] + [-1.0, 0.1, 0.0] + [-3.0, 1.0, -1.0])
    hi = np.array([1.0, -0.5, 1.5] + [1.0, 1.0, 1.0] + [3.0, 6.0, 3.0])
    stats = []
    for j in range(9):
        a = acts[:, j]
        w = (hi[j] - lo[j]) * 0.01
        at_lo = np.mean(a <= lo[j] + w) * 100
        at_hi = np.mean(a >= hi[j] - w) * 100
        stats.append(dict(mean=float(a.mean()), std=float(a.std()),
                          min=float(a.min()), max=float(a.max()),
                          at_lo_pct=float(at_lo), at_hi_pct=float(at_hi)))
    return dict(stats=stats, n=len(acts), axes=AXES)


def collect_v3(model, venv, n_ep):
    acts, outs = [], []
    for _ in range(n_ep):
        obs = venv.reset()
        action, _ = model.predict(obs, deterministic=True)
        _, _, _, info = venv.step(action)
        acts.append(action[0])
        outs.append(info[0].get('outcome', '?'))
    return np.array(acts), Counter(outs)


def collect_v4(model, venv, n_ep):
    acts, outs = [], []
    for _ in range(n_ep):
        obs = venv.reset()
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, done, info = venv.step(action)
            acts.append(action[0])
            outs.append(info[0].get('outcome', '?'))
    return np.array(acts), Counter(outs)


# ---------------- C2 灵敏度 ----------------
AX_JITTER = {0: (0.02, 0.05, 0.10), 1: (0.02, 0.05, 0.10),
             2: (0.02, 0.05, 0.10),       # hit xyz (m)
             6: (0.05, 0.15, 0.30), 7: (0.05, 0.15, 0.30),
             8: (0.05, 0.15, 0.30)}       # swing xyz (m/s)


def sens_run(model, venv, base_seed=20260827):
    """C2: 固定来球(训练点), 每 seed 内 predict 得局部动作 a, 逐轴加 delta,
    每 (axis, delta) 3 个起点 seed; 另跑 base 组(不扰动)作对照。
    返回 (base_hits, hits)。"""
    import numpy as _np
    fixed_land = [0.25417, -0.91333]          # 训练点之一(2/12 W)

    def one(seed, axis=None, delta=0.0):
        _np.random.seed(seed)
        obs = venv.env_method('reset', options={'serve_landing_point_2d': fixed_land})[0][0]
        raw = _np.asarray(obs, dtype=_np.float32)[None]
        obs = venv.normalize_obs(raw)
        action, _ = model.predict(obs, deterministic=True)
        if axis is not None:
            action[0, axis] += delta
        _, _, _, info = venv.step(action)
        return dict(seed=seed, axis=axis, delta=delta,
                    outcome=info[0].get('outcome'),
                    land=(list(info[0].get('landing_pos', [])) or None))

    base_hits = [one(base_seed + k) for k in range(3)]
    print(f'  base: ' + ' '.join(f"{h['outcome']}@{list(map(lambda x: round(x,3), h['land'][:2])) if h['land'] else '-'}"
                                 for h in base_hits))
    hits = []
    for axis in AX_JITTER:
        for delta in AX_JITTER[axis]:
            for k in range(3):
                seed = base_seed + 1000 * axis + 100 * int(delta * 100) + k
                h = one(seed, axis=axis, delta=delta)
                hits.append(h)
    return base_hits, hits


def main():
    np.random.seed(20260827)          # 固定全局随机(launcher 起点采样), 保证可复现
    only_c2 = len(sys.argv) > 1 and sys.argv[1] == 'c2'
    print('=== C1 动作空间统计 ===')
    m2, v2 = load_v3(R2A)
    if only_c2:
        s2a = s4b = None
        outs2a = outs4b = {}
    else:
        acts2a, outs2a = collect_v3(m2, v2, 200)
        s2a = act_stats(acts2a)
        print(f'2a: n={s2a["n"]}  outcomes={dict(outs2a)}')
        for ax, st in zip(AXES, s2a['stats']):
            print(f'  {ax:8s} mean={st["mean"]:+.3f} std={st["std"]:.3f} '
                  f'[{st["min"]:+.3f},{st["max"]:+.3f}] '
                  f'lo={st["at_lo_pct"]:.0f}% hi={st["at_hi_pct"]:.0f}%')

        m4, v4 = load_v4(R4B)
        acts4b, outs4b = collect_v4(m4, v4, 6)
        s4b = act_stats(acts4b)
        print(f'4b: n={s4b["n"]}  outcomes={dict(outs4b)}')
        for ax, st in zip(AXES, s4b['stats']):
            print(f'  {ax:8s} mean={st["mean"]:+.3f} std={st["std"]:.3f} '
                  f'[{st["min"]:+.3f},{st["max"]:+.3f}] '
                  f'lo={st["at_lo_pct"]:.0f}% hi={st["at_hi_pct"]:.0f}%')

    print('\n=== C2 单轴灵敏度(2a, 训练点来球, 目标(0,1.0)) ===')
    base_hits, hits = sens_run(m2, v2)
    n_succ = sum(1 for h in hits if h['outcome'] == 'hit_and_land_opponent')
    print(f'  扰动回合 {len(hits)} 个, 其中成功(落对方台) {n_succ} 个')
    for h in hits:
        if h['outcome'] == 'hit_and_land_opponent':
            print(f'  axis={AXES[h["axis"]]:8s} d={h["delta"]:+.2f} '
                  f'land=({h["land"][0]:+.3f},{h["land"][1]:+.3f})')

    np.savez(os.path.join(OUT, 'action_audit.npz'),
             audit2a=s2a, audit4b=s4b, sens=base_hits,
             hits=hits, outcomes2a=dict(outs2a), outcomes4b=dict(outs4b))
    print('saved data/q5/action_audit.npz')


if __name__ == '__main__':
    main()
