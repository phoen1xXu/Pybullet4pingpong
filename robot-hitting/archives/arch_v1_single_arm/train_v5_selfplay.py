# train_v5_selfplay.py
"""V5 P2 训练: 快照池自对弈 + 零门控热启动(V5_PLAN §6)。

薄启动器: 业务逻辑复用 src/training/sb3_training.py 公共件; 本文件只保留
V5 课程配置、快照池逻辑与断点续训/监管。

三条主线:
  开始训练     —— 从 runs/v5_warmstart_p3 零门控热启动, 开训前跑一次纯评估确认行为
                 与 4B 一致(V5_PLAN §6.2 硬规矩), 再进 learn 循环。
  定期 checkpoint —— 模型 + VecNormalize 每 CHECKPOINT_EVERY 步; replay buffer
                 按更低频单独落盘(它序列化整个预分配数组, 300k 容量约 94MB, 见
                 tools/v5_p2_carry_over.py 的容量注)。只保留最新 --keep-ckpts 份。
                 被 Ctrl-C / 异常打断时另补一份当前步数的存档, 于是续训不必回退
                 到上一个周期边界(见 sb3_training.save_interrupt_checkpoint)。
  断点续训     —— --resume 从 checkpoint 原地续写同一 run 目录: 按"先挂
                 VecNormalize 再 SAC.load"的顺序还原, 载回 replay buffer 使 critic
                 不冷启动, reset_num_timesteps=False 接着旧步数计。默认由监管父进程
                 包一层, 子进程异常退出且未完成时自动带 --resume 重启。

用法(从 archives/arch_v1_single_arm/ 下, 与 V5_PLAN §10 记录的命令一致):
  .venv311/Scripts/python.exe train_v5_selfplay.py --name s0 --seed 0 --timesteps 1500000 --n-envs 4
  .venv311/Scripts/python.exe train_v5_selfplay.py --resume s0
  .venv311/Scripts/python.exe train_v5_selfplay.py --name smoke --timesteps 400 --n-envs 1 --single-process --no-supervise

3 种子协议 = 第一条命令按 --name s0/s1/s2 与 --seed 0/1/2 跑三次(每进程一个种子), 不是
一条命令跑 3 个种子; 顺序跑, 并发会互相抢核而吃掉限线程的收益。把种子写进 --name 是硬
要求而非风格偏好——同名同日会复用同一目录并覆盖 manifest/ckpts(见 _fresh_run_dir)。
--resume 也接受 run 名, 于是续训不必等目录日期已知。
"""
import argparse
import glob
import json
import os
import subprocess
import sys
from datetime import datetime

# torch 算子线程超额认购防御: 主进程的梯度更新与 n_envs 个 worker 的对手策略推理各起
# 一个 intra-op 线程池, 默认取物理核数(本机 24), 合计上百条线程抢 24 核。实测单线程化使
# 步速 13.4 -> 34.5 steps/s(2.6 倍; 正反两种运行顺序各测一次, 同配置复测差 0.9-3.6%)。
# 必须在 import numpy/torch 之前设置; setdefault 保留命令行显式覆盖。
# 数据与口径: docs/baselines/2026-09-12_v5_p2_perf.md。
# V2 线有同款设置(那边是为 torch/OpenBLAS 双 OpenMP 冲突导致的 exit 139)。
os.environ.setdefault('OMP_NUM_THREADS', '1')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from src.envs.competitive_rally_env import make_env
from src.policies.snapshot_pool import SnapshotPolicy, SnapshotPool, BALL_DIM
from src.policies.zero_gated import GateMagnitudeCallback, ZeroGatedSACPolicy
from src.training.launch_config import LaunchConfig
from src.training.sb3_training import (
    ActorWarmupCallback,
    OutcomeLogger, _git_sha, build_callbacks, find_latest_checkpoint, make_vec_env,
    resume_sac, run_dir, save_artifacts, save_interrupt_checkpoint,
    save_replay_buffer, seed_vec_env,
    setup_vecnormalize, try_load_replay_buffer, write_run_manifest,
)

WARMSTART_DIR = 'runs/v5_warmstart_p3'
WARMSTART_MODEL = os.path.join(WARMSTART_DIR, 'warmstart_model.zip')
WARMSTART_VECNORM = os.path.join(WARMSTART_DIR, 'vec_normalize.pkl')
MODEL_4B = 'runs/sac_stage4b_spread/final_model.zip'
VECNORM_4B = 'runs/sac_stage4b_spread/vec_normalize.pkl'

CKPT_PREFIX = 'v5'
TOTAL_TIMESTEPS = 1_500_000
N_ENVS = 4
SEED_DEFAULT = 0
LEARNING_RATE = 1e-4        # 热启动忌猛(V5_PLAN §8)
# 仅在从零构造时生效: 热启动走 SAC.load, buffer 容量取自被加载 zip 的超参,
# 而 runs/v5_warmstart_p3 由 tools/v5_p2_carry_over.py 按本值生成(对齐 V5_PLAN §8)。
BUFFER_SIZE = 300_000
BATCH_SIZE = 256
LEARNING_STARTS = 1_000
NET_ARCH = [256, 256]
GAP_NET_ARCH = [128]
CHECKPOINT_EVERY = 50_000
BUFFER_CKPT_EVERY = 150_000  # replay buffer 落盘周期(体积大, 与模型 checkpoint 解耦)
KEEP_CKPTS = 3               # 保留的最新 checkpoint 份数
MAX_RESTARTS = 5             # 监管自动续训上限
CHILD_GRACE = 120            # Ctrl-C 后等子进程写中断存档的秒数
SNAP_EVAL_EVERY = 50_000     # 快照评估周期(步)
SNAP_FIRST_CAP = 100_000     # 首个快照的固定步数上限(对 4B 胜率 0.8 或此上限, 先到为准)
SNAP_MAX = 8                 # 池深上限(V5_PLAN §12.3)
SNAP_EVAL_EPS = 20           # 入池评估每对手集数
FIRST_SNAP_WINRATE = 0.8
# actor 预热: 前 FREEZE_STEPS 步冻结策略网(只训 critic), 再用 RAMP_STEPS 步线性放开。
# 0 = 关闭(行为与无预热完全一致)。诊断目的: 热启动 actor 一上来就追一个还没收敛的
# Q, 冻结期把 critic_loss 降到多少, 决定"放开后还会不会退化"这件事值不值得继续。
FREEZE_STEPS = 0
RAMP_STEPS = 0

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

    入池状态以磁盘为准: 快照目录里已有 snap_* 即"首个快照已入池", 续训重启后
    不必外部传状态; last_eval 由 resume_step 对齐到当前步数, 使下一次评估落在
    SNAP_EVAL_EVERY 之后(否则续训会立刻触发一次评估)。
    """

    def __init__(self, env, snapshot_dir, pool=None, train_vn=None, resume_step=None):
        super().__init__()
        self.env = env
        self.snapshot_dir = snapshot_dir
        self.pool = pool
        self.train_vn = train_vn
        self.first_done = bool(glob.glob(os.path.join(snapshot_dir, 'snap_*.zip')))
        self.last_eval = -1 if resume_step is None else int(resume_step)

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


# ---------------------------------------------------------------- 断点续训参数解析
def load_manifest(log_dir):
    path = os.path.join(log_dir, 'run_manifest.json')
    if not os.path.exists(path):
        return {}
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def _fresh_run_dir(name):
    """全新开训的输出目录; 目标已存在且非空时报错, 不静默复用。

    run_dir() 用 makedirs(exist_ok=True), 同名同日会直接复用已有目录, 而
    write_run_manifest 以 'w' 无条件覆盖。于是"复制一份配置只改 --seed"的写法会把
    第二个 run 落进第一个的目录: manifest 与 final_model 被覆盖、ckpts 混在一起
    (续训时 find_latest_checkpoint 会挑到别的 run 的 checkpoint)、SnapshotCallback
    还会从磁盘上的 snap_*.zip 误判首个快照已入池。把种子写进 --name(如 --name s1),
    或改走 --resume, 即可避开。
    """
    run_name = f'v5_selfplay_{datetime.now():%Y%m%d}_{name}'
    path = os.path.join('runs', run_name)
    if os.path.isdir(path) and os.listdir(path):
        raise SystemExit(
            f'{path} 已存在且非空, 拒绝覆盖。全新开训请换 --name'
            f'(建议把种子写进名字, 如 --name s1); 若本意是接着它继续训, '
            f'用 --resume {name}')
    return run_dir(run_name)


def _resolve_run_name(name):
    """按 run 名匹配 runs/v5_selfplay_*_<名>, 取日期最新的一份。

    让运行配置不必写死带日期的目录(日期要到启动当天才知道), 于是"续训某个种子"的
    配置可以长期不改。多个日期同名时取最新并打印选了哪个。
    """
    hits = sorted(glob.glob(os.path.join('runs', f'v5_selfplay_*_{name}')))
    if not hits:
        raise SystemExit(
            f'--resume 找不到 {name!r}: 既不是存在的目录, 也不匹配 '
            f'runs/v5_selfplay_*_{name}')
    if len(hits) > 1:
        print(f'[resume] {name!r} 匹配到 {len(hits)} 个 run, 取最新的 '
              f'{os.path.basename(hits[-1])}')
    return os.path.abspath(hits[-1])


def resolve_resume_target(resume_arg):
    """把 --resume 的入参解析成 (run_dir, checkpoint zip 路径)。

    接受三种形式: run 目录 / <run>/ckpts/*.zip / run 名(第三种见 _resolve_run_name)。
    """
    path = os.path.abspath(resume_arg)
    if path.lower().endswith('.zip'):
        ckpt_dir = os.path.dirname(path)
        if os.path.basename(ckpt_dir) != 'ckpts':
            raise SystemExit(f'--resume 的 zip 须位于 <run>/ckpts/ 下: {resume_arg}')
        return os.path.dirname(ckpt_dir), path
    if not os.path.isdir(path):
        path = _resolve_run_name(resume_arg)
    found = find_latest_checkpoint(os.path.join(path, 'ckpts'), CKPT_PREFIX)
    if found is None:
        raise SystemExit(f'{path}/ckpts 下没有可续训的 checkpoint'
                         f'(需要 {CKPT_PREFIX}_<步数>_steps.zip)')
    return path, found[1]


def _pick(flag, cli_val, saved, default, *, allow_change):
    """续训参数取值: 命令行 > 原 manifest > 常量默认。

    原 run 已记录且命令行给了不同的值时, 除 allow_change 外一律报错 —— 种子或
    环境数变了就不再是同一个实验(且环境数与 replay buffer 数组形状绑定, 变了解
    析都会失败), 静默接受只会产出不可比的 run。
    """
    if cli_val is None:
        return saved if saved is not None else default
    if saved is not None and cli_val != saved and not allow_change:
        raise SystemExit(f'{flag} {cli_val} 与原 run 记录的 {saved} 不一致; '
                         f'续训须沿用原值(省略该参数即自动沿用)')
    return cli_val


def resolve_run_args(args):
    """解析成 (log_dir, ckpt|None, seed, total_timesteps, n_envs)。"""
    if args.resume is None:
        # args.run_dir 由监管父进程算好传入, 只有顶层进程做全新开训的判断
        log_dir = args.run_dir or _fresh_run_dir(args.name)
        return (os.path.abspath(log_dir), None,
                SEED_DEFAULT if args.seed is None else args.seed,
                TOTAL_TIMESTEPS if args.timesteps is None else args.timesteps,
                N_ENVS if args.n_envs is None else args.n_envs)

    log_dir, ckpt = resolve_resume_target(args.resume)
    log_dir = os.path.abspath(args.run_dir or log_dir)
    manifest = load_manifest(log_dir)
    return (
        log_dir, ckpt,
        _pick('--seed', args.seed, manifest.get('seed'), SEED_DEFAULT,
              allow_change=False),
        _pick('--timesteps', args.timesteps, manifest.get('total_timesteps'),
              TOTAL_TIMESTEPS, allow_change=True),
        _pick('--n-envs', args.n_envs, manifest.get('n_envs'), N_ENVS,
              allow_change=False),
    )


def resolve_warmup(args, log_dir):
    """actor 预热排期: 命令行 > 原 run 的 manifest > 常量默认。

    续训时省略这两个参数会退回"无预热" —— 那等于在续训瞬间把刚冻上的策略又放开,
    正是这个开关要防的事, 所以必须从 manifest 继承而不是取常量默认。
    """
    saved = load_manifest(log_dir).get('actor_warmup') or {}
    freeze = (saved.get('freeze', FREEZE_STEPS) if args.freeze_steps is None
              else args.freeze_steps)
    ramp = (saved.get('ramp', RAMP_STEPS) if args.ramp_steps is None
            else args.ramp_steps)
    return int(freeze), int(ramp)


def append_resume_history(log_dir, from_ckpt, num_timesteps, total_timesteps, seed):
    """续训血缘: append-only, 不覆盖原 run_manifest.json。"""
    entry = {
        'timestamp': datetime.now().isoformat(timespec='seconds'),
        'from_ckpt': os.path.basename(from_ckpt),
        'num_timesteps': int(num_timesteps),
        'total_timesteps': int(total_timesteps),
        'seed': seed,
        'git_sha': _git_sha(),
        'argv': sys.argv[1:],
    }
    with open(os.path.join(log_dir, 'resume_history.jsonl'), 'a',
              encoding='utf-8') as f:
        f.write(json.dumps(entry, ensure_ascii=False) + '\n')


def _mark_done(log_dir, model):
    """写完成标记: 监管父进程据此判定"跑完了"而非"崩了, 该续训"。"""
    with open(os.path.join(log_dir, 'DONE.txt'), 'w', encoding='utf-8') as f:
        f.write(f'{datetime.now().isoformat(timespec="seconds")} '
                f'num_timesteps={model.num_timesteps}\n')


# ---------------------------------------------------------------- 训练本体
def run_train(seed, name, total_timesteps, n_envs, single_process,
              log_dir=None, resume_ckpt=None, keep_ckpts=KEEP_CKPTS,
              checkpoint_every=CHECKPOINT_EVERY,
              buffer_ckpt_every=BUFFER_CKPT_EVERY,
              freeze_steps=FREEZE_STEPS, ramp_steps=RAMP_STEPS):
    # log_dir 恒由 resolve_run_args 传入; 这处回退走同一条护栏, 免得绕过同名目录检查
    log_dir = os.path.abspath(log_dir or _fresh_run_dir(name))
    os.makedirs(log_dir, exist_ok=True)
    snapshot_dir = os.path.join(log_dir, 'snapshots')
    ckpt_dir = os.path.join(log_dir, 'ckpts')
    resuming = resume_ckpt is not None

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

    if resuming:
        done_marker = os.path.join(log_dir, 'DONE.txt')
        if os.path.exists(done_marker):      # 重开时不留下"已完成"的假标记
            os.remove(done_marker)
        found = find_latest_checkpoint(ckpt_dir, CKPT_PREFIX)
        if found is None:
            raise SystemExit(f'{ckpt_dir} 下没有可续训的 checkpoint')
        steps, _, vn_path, buf_path = found
        if vn_path is None:
            # 缺配对归一化会让观测统计静默归零, 属于数据完整性事故, 不做降级。
            raise SystemExit(f'{ckpt_dir} 缺少步数 {steps} 配对的 vecnormalize pkl')
        vec_env = setup_vecnormalize(vec_env, resume_vecnorm=vn_path)
    else:
        vec_env = setup_vecnormalize(vec_env, resume_vecnorm=WARMSTART_VECNORM)
    vn = vec_env

    import torch as th
    th.manual_seed(seed)
    np.random.seed(seed)

    if resuming:
        print(f'[train] resuming from checkpoint {resume_ckpt}')
        model = SAC.load(resume_ckpt, env=vn, tensorboard_log=log_dir,
                         custom_objects={'policy_class': ZeroGatedSACPolicy})
        start_step = int(model.num_timesteps)
        print(f'[train] 载入 checkpoint 步数 num_timesteps={start_step}')
        try_load_replay_buffer(model, buf_path)
        append_resume_history(log_dir, resume_ckpt, start_step, total_timesteps,
                              seed)
        # SB3 在 reset_num_timesteps=False 时把入参当增量(_setup_learn 里
        # `total_timesteps += self.num_timesteps`), 故续训传剩余步数,
        # 换算回绝对目标 = 原 manifest 的 total_timesteps。
        remaining = total_timesteps - start_step
        if remaining <= 0:
            print(f'[train] 已达目标步数({start_step} >= {total_timesteps}), 无需续训')
            _mark_done(log_dir, model)
            return log_dir
    else:
        model, _ = resume_sac(
            WARMSTART_MODEL, vn, log_dir, reset_timesteps=True,
            policy_class=ZeroGatedSACPolicy, sac_kwargs=SAC_KWARGS)
        remaining = total_timesteps   # reset_num_timesteps=True → 入参即绝对目标
        write_run_manifest(
            log_dir, run_name=os.path.basename(log_dir),
            resume_from=WARMSTART_MODEL, resume_vecnorm=WARMSTART_VECNORM,
            total_timesteps=total_timesteps, n_envs=n_envs, config=CFG,
            seed=seed,
            notes=f'policy=ZeroGatedSACPolicy seed={seed} '
                  f'warmstart={WARMSTART_DIR} snapshot_pool=on',
            actor_warmup={'freeze': freeze_steps, 'ramp': ramp_steps})

    # 评估环境: 快照入池回调与(全新开训时的)热启动门禁共用。
    # 续训时取 checkpoint 的配对统计, 免得日志里出现一行"从热启动权重加载"的误导。
    eval_env = DummyVecEnv([make_env(seed=999, opponent_policy=opponent,
                                     launch_config=CFG)])
    eval_env = setup_vecnormalize(
        eval_env, resume_vecnorm=vn_path if resuming else WARMSTART_VECNORM)
    eval_env.training = False  # 评估期冻结观测统计, 不污染对照

    if not resuming:
        # ---------- 开训前纯评估: 确认热启动行为与 4B 一致(V5_PLAN §6.2 硬规矩) ----------
        results = eval_vs_opponents(model, eval_env,
                                    discover_snapshots(snapshot_dir),
                                    n_eps=30, seed=1234)
        for name_, wr, rally in results:
            print(f'pre-train eval vs {name_}: winrate={wr:.3f} rally={rally:.2f}')
        if results[0][0] == '4B':
            r4b = results[0][2]
            print(f'[gateB-reference] 4B self-play rally_mean=1.53; '
                  f'warmstart vs 4B rally_mean={r4b:.2f}')

    callbacks = build_callbacks(
        log_dir, checkpoint_every, n_envs, OutcomeLogger(), name_prefix=CKPT_PREFIX,
        save_replay_buffer_every=buffer_ckpt_every, keep_checkpoints=keep_ckpts)
    callbacks.append(GateMagnitudeCallback())
    if freeze_steps > 0:
        callbacks.append(ActorWarmupCallback(freeze_steps, ramp_steps))
        print(f'[train] actor 预热: 冻结 {freeze_steps} 步 + 放开 {ramp_steps} 步')
    callbacks.append(SnapshotCallback(
        eval_env, snapshot_dir, pool=opp_pool, train_vn=vn,
        resume_step=int(model.num_timesteps) if resuming else None))

    print(f'[train] v5 selfplay {"resume" if resuming else "start"}: '
          f'{os.path.basename(log_dir)} seed={seed} '
          f'pool={[p.name for p in discover_snapshots(snapshot_dir)]}')
    if resuming:
        print(f'[train] 目标 {total_timesteps} 步, 本次还需 {remaining} 步')
    try:
        model.learn(total_timesteps=remaining, callback=callbacks,
                    reset_num_timesteps=not resuming, log_interval=4)
    except BaseException:
        # 中断(Ctrl-C/异常)时补一份当前步数的存档: 否则只能回退到上一个周期边界
        save_interrupt_checkpoint(model, vn, ckpt_dir, CKPT_PREFIX)
        raise
    save_artifacts(model, vn, log_dir)
    save_replay_buffer(model, log_dir)
    _mark_done(log_dir, model)
    print(f'TRAIN_DONE {log_dir}')
    return log_dir


# ---------------------------------------------------------------- 监管父进程
def _set_resume_flag(child_args, ckpt):
    if '--resume' in child_args:
        child_args[child_args.index('--resume') + 1] = ckpt
    else:
        child_args += ['--resume', ckpt]


def supervise(child_args, log_dir, max_restarts=MAX_RESTARTS,
              child_grace=CHILD_GRACE):
    """拉起子进程训练; 异常退出且未完成时按最新 checkpoint 自动续训。

    语义对齐 train_ppo_supervised.py: 目录不换(TensorBoard 曲线与快照池连续),
    子进程写 DONE.txt 即完成; 监管自身收到 Ctrl-C 则停止重启并留档。

    Ctrl-C 是发给整个控制台的, 子进程同时收到并开始写中断存档, 所以这里收到信号
    后要再用带超时的 wait 等它落盘, 而不是立刻退出 —— 父进程先走会把子进程撇下
    (被上层进程树清理时连带杀掉)。超时才强杀, 免得写盘卡死把父进程也拖住。
    """
    ckpt_dir = os.path.join(log_dir, 'ckpts')
    restarts = 0
    while True:
        proc = subprocess.Popen(child_args)
        try:
            code = proc.wait()
        except KeyboardInterrupt:
            print(f'\n[supervise] 收到 Ctrl-C, 停止自动续训; '
                  f'等待子进程写中断存档(至多 {child_grace}s)...')
            try:
                proc.wait(timeout=child_grace)
            except subprocess.TimeoutExpired:
                proc.kill()
                print('[supervise] 子进程超时未退出, 已强制结束')
            print(f'[supervise] checkpoint 保留在 {ckpt_dir}, 可手动 --resume')
            return 130
        if code == 0 and os.path.exists(os.path.join(log_dir, 'DONE.txt')):
            print(f'[supervise] 训练完成: {log_dir}')
            return 0
        found = find_latest_checkpoint(ckpt_dir, CKPT_PREFIX)
        if found is None:
            print(f'[supervise] 子进程退出码 {code} 且没有可用 checkpoint, '
                  f'无法自动续训; 停止。')
            return code or 1
        if restarts >= max_restarts:
            print(f'[supervise] 子进程连续异常退出, 已达重启上限 {max_restarts}; '
                  f'停止。最新 checkpoint: {found[1]}')
            return code or 1
        restarts += 1
        print(f'[supervise] 子进程退出码 {code}, 自动续训 '
              f'(第 {restarts}/{max_restarts} 次) 自 {os.path.basename(found[1])}')
        _set_resume_flag(child_args, found[1])


def main():
    ap = argparse.ArgumentParser(
        description='V5 快照池自对弈训练(默认带监管父进程自动续训)')
    ap.add_argument('--name', default='run1',
                    help='run 目录名的一部分(目录形如 runs/v5_selfplay_<日期>_<名>); '
                         '三种子协议建议把种子写进名字, 如 --name s1')
    ap.add_argument('--seed', type=int, default=None,
                    help='省略则全新开训用 0、续训沿用原 run 的种子')
    ap.add_argument('--timesteps', type=int, default=None,
                    help='总步数(绝对目标); 续训省略则沿用原 run')
    ap.add_argument('--n-envs', type=int, default=None,
                    help='省略则全新开训用 %d、续训沿用原 run' % N_ENVS)
    ap.add_argument('--resume', default=None,
                    help='续训: run 目录、<run>/ckpts/*.zip, 或 run 名'
                         '(按名匹配 runs/v5_selfplay_*_<名>, 取最新日期)')
    ap.add_argument('--single-process', action='store_true',
                    help='DummyVecEnv(冒烟/调试用)')
    ap.add_argument('--no-supervise', action='store_true',
                    help='不开监管父进程, 本进程直接训练')
    ap.add_argument('--max-restarts', type=int, default=MAX_RESTARTS,
                    help='监管自动续训次数上限')
    ap.add_argument('--keep-ckpts', type=int, default=KEEP_CKPTS,
                    help='保留的最新 checkpoint 份数(更旧的连同配对文件删除)')
    ap.add_argument('--checkpoint-every', type=int, default=CHECKPOINT_EVERY,
                    help='模型+归一化的 checkpoint 周期(步); 冒烟时可调小')
    ap.add_argument('--buffer-ckpt-every', type=int, default=BUFFER_CKPT_EVERY,
                    help='replay buffer 落盘周期(步); 冒烟时可调小')
    ap.add_argument('--freeze-steps', type=int, default=None,
                    help='actor 预热: 前 N 步冻结策略网只训 critic(默认 0=关闭; '
                         '续训省略则沿用原 run 记录的排期)')
    ap.add_argument('--ramp-steps', type=int, default=None,
                    help='冻结结束后用 N 步把 actor 学习率线性放回满值'
                         '(默认 0=立刻放开; 续训省略则沿用原 run 记录的排期)')
    ap.add_argument('--run-dir', default=None, help=argparse.SUPPRESS)
    ap.add_argument('--_child', action='store_true', help=argparse.SUPPRESS)
    args = ap.parse_args()

    log_dir, ckpt, seed, total_timesteps, n_envs = resolve_run_args(args)
    freeze_steps, ramp_steps = resolve_warmup(args, log_dir)

    if args._child or args.no_supervise:
        run_train(seed, args.name, total_timesteps, n_envs, args.single_process,
                  log_dir=log_dir, resume_ckpt=ckpt, keep_ckpts=args.keep_ckpts,
                  checkpoint_every=args.checkpoint_every,
                  buffer_ckpt_every=args.buffer_ckpt_every,
                  freeze_steps=freeze_steps, ramp_steps=ramp_steps)
        return

    child_args = [sys.executable, os.path.abspath(__file__), '--_child',
                  '--run-dir', log_dir, '--name', args.name,
                  '--seed', str(seed), '--timesteps', str(total_timesteps),
                  '--n-envs', str(n_envs), '--keep-ckpts', str(args.keep_ckpts),
                  '--checkpoint-every', str(args.checkpoint_every),
                  '--buffer-ckpt-every', str(args.buffer_ckpt_every),
                  '--freeze-steps', str(freeze_steps),
                  '--ramp-steps', str(ramp_steps)]
    if args.single_process:
        child_args.append('--single-process')
    if ckpt:
        child_args += ['--resume', ckpt]
    print(f'[supervise] run_dir={log_dir} seed={seed} '
          f'timesteps={total_timesteps} n_envs={n_envs}')
    sys.exit(supervise(child_args, log_dir, args.max_restarts))


if __name__ == '__main__':
    main()
