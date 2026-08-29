# train_v5_selfplay.py
"""V5 P2 训练: 快照池自对弈 + 零门控热启动(V5_PLAN §6)。

薄启动器: 业务逻辑复用 src/training/sb3_training.py 公共件; 本文件只保留
V5 课程配置与快照池逻辑。

用法:
  .venv311/Scripts/python.exe train_v5_selfplay.py --name v5smoke --timesteps 2000 --n-envs 1 --single-process
  .venv311/Scripts/python.exe train_v5_selfplay.py --name run1   # 默认 3 种子同批? 否: 每进程 1 种子, 多跑 3 次
"""
import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from src.envs.competitive_rally_env import make_env
from src.policies.snapshot_pool import SnapshotPolicy, SnapshotPool, BALL_DIM
from src.policies.zero_gated import ZeroGatedSACPolicy
from src.training.launch_config import LaunchConfig
from src.training.sb3_training import (
    OutcomeLogger, build_callbacks, make_vec_env, resume_sac, run_dir,
    save_artifacts, save_replay_buffer, seed_vec_env, setup_vecnormalize,
    write_run_manifest,
)

WARMSTART_DIR = 'runs/v5_warmstart'
MODEL_4B = 'runs/sac_stage4b_spread/final_model.zip'
VECNORM_4B = 'runs/sac_stage4b_spread/vec_normalize.pkl'

TOTAL_TIMESTEPS = 1_500_000
N_ENVS = 4
LEARNING_RATE = 1e-4        # 热启动忌猛(V5_PLAN §8)
BUFFER_SIZE = 300_000
BATCH_SIZE = 256
LEARNING_STARTS = 1_000
NET_ARCH = [256, 256]
GAP_NET_ARCH = [128]
CHECKPOINT_EVERY = 50_000
SNAP_EVAL_EVERY = 50_000     # 快照评估周期(步)
SNAP_FIRST_CAP = 100_000     # 首个快照的固定步数上限(对 4B 胜率 0.8 或此上限, 先到为准)
SNAP_MAX = 8                 # 池深上限(V5_PLAN §12.3)
SNAP_EVAL_EPS = 20           # 入池评估每对手集数
FIRST_SNAP_WINRATE = 0.8

CFG = LaunchConfig(
    serve_x_range=(-0.48 * 1.526, 0.48 * 1.526),
    serve_y_range=(-0.45 * 2.74, -0.20 * 2.74),
    return_target_x_range=(-0.50, 0.50),
    return_target_y_range=(0.45, 1.05),
    r_landing_precision_decay=3.5, r_landing_precision_scale=35.0,
)

SAC_KWARGS = dict(
    learning_rate=LEARNING_RATE, buffer_size=BUFFER_SIZE, batch_size=BATCH_SIZE,
    learning_starts=LEARNING_STARTS, policy_kwargs=dict(
        net_arch=NET_ARCH, ball_dim=BALL_DIM, gap_net_arch=GAP_NET_ARCH),
    ent_coef='auto',
)


def discover_snapshots(snapshot_dir):
    """扫描快照目录, 与 4B 组成当前池成员(全量保留至 8)。"""
    return [SnapshotPolicy(MODEL_4B, VECNORM_4B, vn_dim=BALL_DIM, name='4B')] \
        + SnapshotPool._scan_snapshots(snapshot_dir)


def eval_vs_opponents(model, env, members, n_eps=20, seed=0):
    """主策略 vs 每个对手的评估: 返回 [(name, winrate, rally_mean)]。

    种子经 seed_vec_env 播种发球分布(env.np_random, 与训练侧口径一致),
    每对手独立; 评估各集用无参 env.reset() 延续同一种子流。
    """
    out = []
    for i, opp in enumerate(members):
        wins = rally = 0
        seed_vec_env(env, seed + i)
        for _ in range(n_eps):
            obs = env.reset()  # VecEnv.reset 返回单个 obs(SB3 约定)
            done, steps, ep_rally = False, 0, 0
            while not done and steps < 60:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, dones, infos = env.step(action)  # VecEnv 4 元组
                done = bool(dones[0])
                steps += 1
                info = infos[0]
                ep_rally = info.get('rally', ep_rally)
                if done and info.get('winner') is not None:
                    wins += (info.get('winner') == 'A')
            rally += ep_rally
        out.append((opp.name, wins / n_eps, rally / n_eps))
    return out


class SnapshotCallback(BaseCallback):
    """快照评估与入池(训练父进程内运行)。

    首个快照: 对 4B 胜率 > 0.8 或 SNAP_FIRST_CAP 步, 先到为准;
    之后每 SNAP_EVAL_EVERY 步评估 vs 全池, 对池内最弱对手也有显著胜率
    (min_wr >= 0.55)则入池。入池 = 保存主策略 zip + vn pkl 到 snapshot_dir;
    worker 内池实例(`pool`)在采样轮换点重扫该目录自发现新快照(进程隔离下
    无需同步消息), 单进程模式回调保存后直接 refresh 同一对象立即生效。
    评估前把训练侧 VecNormalize 统计同步给评估环境, 保证入池阈值量出的
    胜率落在训练实际输入分布上(评审 §2.3)。
    """

    def __init__(self, env, snapshot_dir, pool=None, train_vn=None):
        super().__init__()
        self.env = env
        self.snapshot_dir = snapshot_dir
        self.pool = pool
        self.train_vn = train_vn
        self.last_eval = -1  # 初始不触发(step 0 差 < SNAP_EVAL_EVERY)
        self.first_done = False

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        step = self.num_timesteps
        due = (step - self.last_eval >= SNAP_EVAL_EVERY) or \
            (not self.first_done and step >= SNAP_FIRST_CAP)
        if not due:
            return True
        self.last_eval = step
        self._sync_eval_stats()
        members = discover_snapshots(self.snapshot_dir)
        results = eval_vs_opponents(self.model, self.env, members,
                                    n_eps=SNAP_EVAL_EPS, seed=step)
        print('snapcheck ' + ' '.join(f'{n}:{wr:.2f}'
                                      for n, wr, _ in results))
        if not self.first_done:
            wr_4b = next((wr for n, wr, _ in results if n == '4B'), 0.0)
            if wr_4b > FIRST_SNAP_WINRATE or step >= SNAP_FIRST_CAP:
                self._save_snapshot(self.model, step)
                self.first_done = True
        elif min(wr for _, wr, _ in results) >= 0.55:
            self._save_snapshot(self.model, step)
        return True

    def _sync_eval_stats(self):
        """拷训练侧 obs_rms 快照进评估环境, 两侧共用同一归一化口径。

        训练侧 VecNormalize 统计随训练持续更新, 评估侧若冻结在热启动时刻,
        评估越久输入分布越偏离训练分布、阈值读数系统性失真; 评估侧
        training=False 保证统计不被评估样本污染, 每次评估前重拷即可。
        """
        ev, tv = self.env, self.train_vn
        if ev is None or tv is None:
            return
        if not hasattr(ev, 'obs_rms') or not hasattr(tv, 'obs_rms'):
            return
        ev.obs_rms.mean[:] = tv.obs_rms.mean[:]
        ev.obs_rms.var[:] = tv.obs_rms.var[:]
        ev.obs_rms.count = tv.obs_rms.count

    def _save_snapshot(self, model, step):
        os.makedirs(self.snapshot_dir, exist_ok=True)
        base = os.path.join(self.snapshot_dir, f'snap_{step}')
        model.save(base + '.zip')
        vn = model.get_vec_normalize_env()  # type: ignore[attr-defined]
        if vn is not None:
            vn.save(base + '.vn.pkl')
        print(f'[snapshot] {base}')
        if self.pool is not None:
            self.pool.refresh()      # 单进程模式: 池与 env 同对象, 立即生效
        # 池深上限: 删除更旧快照
        for zp in sorted(glob.glob(os.path.join(self.snapshot_dir,
                                                'snap_*.zip')))[:-SNAP_MAX]:
            for suffix in ('.zip', '.vn.pkl'):
                cand = zp[:-4] + suffix
                if os.path.exists(cand):
                    os.remove(cand)


def run_train(seed, name, total_timesteps, n_envs, single_process):
    from datetime import datetime
    log_dir = run_dir(f'v5_selfplay_{datetime.now():%Y%m%d}_{name}')
    snapshot_dir = os.path.join(log_dir, 'snapshots')

    # 池以 4B 起步, 自身可调用, 直接注入 env; snapshot_dir 供 worker 轮换点
    # 重扫自发现新快照(多进程模式跨进程同步通道, 评审 §2.2)。
    opp_pool = SnapshotPool(
        [SnapshotPolicy(MODEL_4B, VECNORM_4B, vn_dim=BALL_DIM, name='4B')],
        snapshot_dir=snapshot_dir)
    opponent = opp_pool
    vec_env = make_vec_env(
        [make_env(seed=seed + i, opponent_policy=opponent,
                  launch_config=CFG) for i in range(n_envs)],
        n_envs, single_process=single_process)
    vec_env = setup_vecnormalize(
        vec_env, resume_vecnorm=os.path.join(WARMSTART_DIR, 'vec_normalize.pkl'))
    vn = vec_env

    import torch as th
    th.manual_seed(seed)
    np.random.seed(seed)

    model, reset_ts = resume_sac(
        os.path.join(WARMSTART_DIR, 'warmstart_model.zip'), vn, log_dir,
        reset_timesteps=True, policy_class=ZeroGatedSACPolicy,
        sac_kwargs=SAC_KWARGS)
    write_run_manifest(
        log_dir, run_name=os.path.basename(log_dir),
        resume_from=os.path.join(WARMSTART_DIR, 'warmstart_model.zip'),
        resume_vecnorm=os.path.join(WARMSTART_DIR, 'vec_normalize.pkl'),
        total_timesteps=total_timesteps, n_envs=n_envs, config=CFG,
        notes=f'policy=ZeroGatedSACPolicy seed={seed} '
              f'warmstart={WARMSTART_DIR} snapshot_pool=on')

    # ---------- 开训前纯评估: 确认热启动行为与 4B 一致(V5_PLAN §6.2 硬规矩) ----------
    eval_env = DummyVecEnv([make_env(seed=999, opponent_policy=opponent,
                                     launch_config=CFG)])
    eval_env = setup_vecnormalize(
        eval_env, resume_vecnorm=os.path.join(WARMSTART_DIR, 'vec_normalize.pkl'))
    eval_env.training = False  # 评估期冻结观测统计, 不污染对照
    results = eval_vs_opponents(model, eval_env,
                                discover_snapshots(snapshot_dir),
                                n_eps=30, seed=1234)
    for name_, wr, rally in results:
        print(f'pre-train eval vs {name_}: winrate={wr:.3f} rally={rally:.2f}')
    if results[0][0] == '4B':
        r4b = results[0][2]
        print(f'[gateB-reference] 4B self-play rally_mean=1.53; '
              f'warmstart vs 4B rally_mean={r4b:.2f}')

    callbacks = build_callbacks(log_dir, CHECKPOINT_EVERY, n_envs,
                                OutcomeLogger(), name_prefix='v5')
    callbacks.append(SnapshotCallback(eval_env, snapshot_dir, pool=opp_pool,
                                      train_vn=vn))

    print(f'[train] v5 selfplay start: {os.path.basename(log_dir)} '
          f'seed={seed} pool={[p.name for p in discover_snapshots(snapshot_dir)]}')
    model.learn(total_timesteps=total_timesteps, callback=callbacks,
                reset_num_timesteps=True, log_interval=4)
    save_artifacts(model, vn, log_dir)
    save_replay_buffer(model, log_dir)
    print(f'TRAIN_DONE {log_dir}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default='run1')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--timesteps', type=int, default=TOTAL_TIMESTEPS)
    ap.add_argument('--n-envs', type=int, default=N_ENVS)
    ap.add_argument('--single-process', action='store_true',
                    help='DummyVecEnv(冒烟/调试用)')
    args = ap.parse_args()
    run_train(args.seed, args.name, args.timesteps, args.n_envs,
              args.single_process)


if __name__ == '__main__':
    main()