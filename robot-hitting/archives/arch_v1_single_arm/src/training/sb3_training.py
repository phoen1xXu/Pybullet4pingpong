"""训练骨架共享(REFACTOR_PLAN §3.5): 各 train_*.py 薄启动器的公共底座。

收敛内容: OUTCOME 词表、OutcomeLogger/RallyLogger 基座、vec env 组装、
VecNormalize 装载、SAC 热启动(统一硬失败)、回调、结果保存、血缘 manifest。
目标是把 4 个训练脚本里 3 份复制的骨架与 4 份复制的词表收敛到一处。
"""
import os
import sys
import json
import subprocess
import zipfile
from collections import Counter, deque
from datetime import datetime

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

# ---------------------------------------------------------------- outcome 词表
# 单一来源(各脚本曾经的重复列表全部指向这里)。8 键 = v3/v4 环境的全部 outcome。
OUTCOME_KEYS = [
    'hit_and_land_opponent',
    'hit_but_out',
    'hit_but_net',
    'hit_but_land_self',
    'hit_but_no_land',
    'missed',
    'missed_far_from_traj',
    'missed_insufficient_time',
]
SUCCESS_KEY = 'hit_and_land_opponent'


# ---------------------------------------------------------------- 血缘 manifest
def _git_sha():
    try:
        out = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'],
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() if out.returncode == 0 else None
    except Exception:
        return None


def write_run_manifest(log_dir, *, run_name, resume_from=None, resume_vecnorm=None,
                       total_timesteps=None, n_envs=None, config=None, notes=None,
                       seed=None, actor_warmup=None):
    """记录一次训练的血缘: git SHA / 启动脚本 / RESUME 源 / LaunchConfig / 种子。

    供 fresh-clone 复现与审计; 返回 manifest dict(启动打印血缘链用)。
    seed 供断点续训时校验"续的是同一个 run"(种子变了就不是同一个实验)。
    actor_warmup 记 {'freeze': 步数, 'ramp': 步数} —— 续训省略这两个参数时必须
    从这里继承, 否则预热会静默失效。
    """
    manifest = {
        'run_name': run_name,
        'script': os.path.basename(sys.argv[0]) if sys.argv and sys.argv[0] else None,
        'git_sha': _git_sha(),
        'timestamp': datetime.now().isoformat(timespec='seconds'),
        'resume_from': resume_from,
        'resume_vecnorm': resume_vecnorm,
        'total_timesteps': total_timesteps,
        'n_envs': n_envs,
        'seed': seed,
        'config': _serialize_config(config),
        'actor_warmup': actor_warmup,
        'notes': notes,
    }
    with open(os.path.join(log_dir, 'run_manifest.json'), 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2, default=str)
    return manifest


def _serialize_config(config):
    if config is None:
        return None
    if hasattr(config, '__dataclass_fields__'):  # dataclass 实例
        return {k: getattr(config, k) for k in config.__dataclass_fields__}
    if isinstance(config, dict):
        return {k: str(v) for k, v in config.items()}
    return str(config)


# ---------------------------------------------------------------- vec env 组装
def make_vec_env(env_fns, n_envs, single_process=False):
    """Dummy(subprocess 不可用时) / Subproc(spawn) 开关统一。"""
    if single_process or n_envs == 1:
        return DummyVecEnv(env_fns)
    return SubprocVecEnv(env_fns, start_method='spawn')


def setup_vecnormalize(vec_env, resume_vecnorm=None, clip_obs=10.0, required=False):
    """续训载入统计量,否则新建; 统一 training=True / norm_reward=False。

    required=True 时缺失直接抛错(对齐 Stage 3 的硬性依赖语义)。
    """
    if resume_vecnorm and os.path.exists(resume_vecnorm):
        print(f"[train] loading VecNormalize stats from {resume_vecnorm}")
        vec_env = VecNormalize.load(resume_vecnorm, vec_env)
    elif required:
        raise FileNotFoundError(f"本阶段需要 RESUME_VECNORM: {resume_vecnorm}")
    else:
        print("[train] creating new VecNormalize (no stats to load)")
        vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=False, clip_obs=clip_obs)
    vec_env.training = True
    vec_env.norm_reward = False
    return vec_env


def seed_vec_env(env, seed):
    """重播种 VectorEnv 底部 gym env 的 RNG(发球等环境内采样受控)。

    SB3 2.3.2 的 VecNormalize.reset 不接受 seed 参数, 无法经外层播种,
    故下钻到 envs[0](可经 Monitor.reset 透传), 播种其 np_random。
    """
    core = getattr(env, 'venv', env)
    envs = getattr(core, 'envs', None)
    if envs:
        envs[0].reset(seed=seed)
    else:
        core.reset(seed=seed)


# ---------------------------------------------------------------- SAC 热启动
# 默认超参与历史各脚本一致(MlpPolicy/双 256/ent auto); 薄启动器按需覆盖。
_DEFAULT_SAC_KWARGS = dict(
    learning_rate=3e-4, buffer_size=200_000, batch_size=256,
    gamma=0.99, tau=0.005, train_freq=1, gradient_steps=1,
    learning_starts=1_000, ent_coef='auto', policy_kwargs=dict(net_arch=[256, 256]),
    verbose=1, device='auto',
)


def resume_sac(model_path, env, log_dir, *, fresh_start=False,
               custom_objects=None, reset_timesteps=None, sac_kwargs=None,
               policy_class='MlpPolicy', **overrides):
    """统一课程式热启动语义: RESUME 存在必加载; 缺失且未显式 FRESH_START 抛错。

    Args:
        custom_objects: 传给 SAC.load(用于热启动时覆盖 learning_rate 等)。
        reset_timesteps: 仅热启动路径生效。None = 续训接着旧计步(False);
            独立阶段(如 Stage 2a 想从 0 看曲线)显式传 True。
        sac_kwargs / overrides: 仅 fresh_start 从零构造时使用。
        policy_class: fresh_start 用的策略类(V5 零门控传 ZeroGatedSACPolicy;
            此时另需 policy_kwargs 经 sac_kwargs 透传)。

    Returns:
        (model, reset_timesteps): True 表示需重计步。
    """
    if model_path and os.path.exists(model_path):
        print(f"[train] resuming model from {model_path}")
        model = SAC.load(model_path, env=env, tensorboard_log=log_dir,
                         custom_objects=custom_objects)
        return model, bool(reset_timesteps)
    if fresh_start:
        print("[train] FRESH_START=True: 从零初始化新策略")
        kwargs = dict(_DEFAULT_SAC_KWARGS)
        if sac_kwargs:
            kwargs.update(sac_kwargs)
        kwargs.update(overrides)
        kwargs['tensorboard_log'] = log_dir
        return SAC(policy_class, env, **kwargs), True
    raise FileNotFoundError(
        f"找不到 RESUME_FROM: {model_path}。本脚本按课程式热启动设计,为避免"
        f"静默从零训练出不可比结果,请确认路径正确,或显式设 fresh_start=True "
        f"表达从零训练的意图。"
    )


# ---------------------------------------------------------------- 回调与保存
def _ckpt_steps(filename, name_prefix, kind):
    """从 SB3 checkpoint 文件名解析步数; 不匹配返回 None。

    命名规则(SB3 common/callbacks.py): {prefix}_{kind}{steps}_steps.{ext},
    kind 为空串即模型 zip, 'vecnormalize' / 'replay_buffer' 为 pkl。
    """
    ext = '.zip' if kind == '' else '.pkl'
    head = f'{name_prefix}_{kind}_' if kind else f'{name_prefix}_'
    tail = f'_steps{ext}'
    if not filename.startswith(head) or not filename.endswith(tail):
        return None
    mid = filename[len(head):-len(tail)]
    return int(mid) if mid.isdigit() else None


def _is_intact_checkpoint(path):
    """checkpoint zip 是否完整。

    写盘途中被杀会留下截断的 zip, 若不剔除, 自动续训会反复挑中同一个坏文件、
    加载失败、再重启, 直到重启上限 —— 恰好在最需要它的场景里失效。
    """
    try:
        return zipfile.is_zipfile(path)
    except OSError:
        return False


def find_latest_checkpoint(ckpt_dir, name_prefix):
    """定位可续训的最新 checkpoint 三件套。

    返回 (steps, model_path, vecnorm_path|None, buffer_path|None);
    目录不存在或无完整 checkpoint 时返回 None。截断的 zip 会被跳过。
    buffer 按更低频落盘, 故取步数不超过模型 checkpoint 的最新一份。
    """
    if not ckpt_dir or not os.path.isdir(ckpt_dir):
        return None
    models = [(s, os.path.join(ckpt_dir, fn)) for fn in os.listdir(ckpt_dir)
              if (s := _ckpt_steps(fn, name_prefix, '')) is not None
              and _is_intact_checkpoint(os.path.join(ckpt_dir, fn))]
    if not models:
        return None
    steps, model_path = max(models)
    vn_path = os.path.join(ckpt_dir, f'{name_prefix}_vecnormalize_{steps}_steps.pkl')
    buffers = [(s, os.path.join(ckpt_dir, fn)) for fn in os.listdir(ckpt_dir)
               if (s := _ckpt_steps(fn, name_prefix, 'replay_buffer')) is not None
               and s <= steps]
    return (steps, model_path,
            vn_path if os.path.exists(vn_path) else None,
            max(buffers)[1] if buffers else None)


def prune_checkpoints(ckpt_dir, keep, name_prefix):
    """只保留最新 keep 份 checkpoint, 删除更旧的模型/归一化/buffer 文件。

    返回被删除的文件路径列表。keep 为 None/<=0 或无需清理时返回空列表。
    """
    if not ckpt_dir or not keep or keep <= 0 or not os.path.isdir(ckpt_dir):
        return []
    models = sorted(((s, fn) for fn in os.listdir(ckpt_dir)
                     if (s := _ckpt_steps(fn, name_prefix, '')) is not None),
                    reverse=True)
    if len(models) <= keep:
        return []
    cutoff = models[keep - 1][0]        # 最旧的保留步数
    removed = []
    for steps, fn in models[keep:]:
        for cand in (os.path.join(ckpt_dir, fn),
                     os.path.join(ckpt_dir,
                                  f'{name_prefix}_vecnormalize_{steps}_steps.pkl')):
            if os.path.exists(cand):
                os.remove(cand)
                removed.append(cand)
    for fn in os.listdir(ckpt_dir):
        steps = _ckpt_steps(fn, name_prefix, 'replay_buffer')
        if steps is not None and steps < cutoff:
            cand = os.path.join(ckpt_dir, fn)
            os.remove(cand)
            removed.append(cand)
    return removed


def save_interrupt_checkpoint(model, vec_env, ckpt_dir, name_prefix):
    """中断即时存档: 按当前真实步数落一份, 与周期 checkpoint 同构。

    周期 checkpoint 只落在 save_freq 的整数倍上, 被 Ctrl-C / 异常打断时最多回退
    一整个周期(默认 50k 步)。这里在异常路径上补写当前步数的一份, 命名沿用
    {prefix}_{steps}_steps.zip 规则, 于是定位/清理/续训全部无需特判就能挑中它:
    find_latest_checkpoint 按步数取最大, 中断点即续训点。

    落盘顺序是先归一化后模型(与 CheckpointCallback 一致): 模型 zip 是"提交点",
    它有完整性校验而 pkl 没有。反过来写的话, 中途失败会留下一个没有配对统计的
    模型, 续训挑中它反而比挑中旧的完好 checkpoint 更糟。

    自身失败只告警不上抛: 调用点正在处理原始异常, 覆盖它会让根因更难查。
    """
    steps = int(model.num_timesteps)
    try:
        vec_env.save(os.path.join(
            ckpt_dir, f'{name_prefix}_vecnormalize_{steps}_steps.pkl'))
        model.save(os.path.join(ckpt_dir, f'{name_prefix}_{steps}_steps'))
    except Exception as exc:
        print(f'[ckpt] 中断存档失败({exc!r}); 已有 checkpoint 不受影响')
        return False
    print(f'[ckpt] 中断存档 -> {ckpt_dir}/{name_prefix}_{steps}_steps.zip')
    return True


class CheckpointHousekeepingCallback(BaseCallback):
    """checkpoint 家政: 低频落盘 replay buffer + 清理旧 checkpoint。

    与 SB3 的 CheckpointCallback 解耦的两点理由:
    - buffer 序列化的是整个预分配数组(实测 300k 容量约 94MB), 与模型 checkpoint
      同频落盘会让每次存盘多写两个数量级的数据, 故单独降频;
    - 触发按**绝对** num_timesteps 的"下一个应存步数"计, 而不是 n_calls 取模 ——
      n_calls 在每次 learn() 归零而 num_timesteps 接续旧值, 取模会让续训后周期错位。
    过期的多个周期只补存一次, 不追赶重放。
    """

    def __init__(self, save_path, name_prefix, *, save_replay_buffer_every=None,
                 prune_every=None, keep=None, verbose=0):
        super().__init__(verbose)
        self.save_path = save_path
        self.name_prefix = name_prefix
        self.buffer_every = save_replay_buffer_every
        self.prune_every = prune_every
        self.keep = keep
        self._next_buffer = None
        self._next_prune = None

    def _init_callback(self):
        os.makedirs(self.save_path, exist_ok=True)
        start = int(self.model.num_timesteps)
        if self.buffer_every:
            self._next_buffer = (start // self.buffer_every + 1) * self.buffer_every
        if self.keep and self.prune_every:
            self._next_prune = (start // self.prune_every + 1) * self.prune_every

    def _on_step(self):
        step = int(self.num_timesteps)
        if self._next_buffer is not None and step >= self._next_buffer:
            self._next_buffer = (step // self.buffer_every + 1) * self.buffer_every
            if getattr(self.model, 'replay_buffer', None) is not None:
                path = os.path.join(
                    self.save_path,
                    f'{self.name_prefix}_replay_buffer_{step}_steps.pkl')
                self.model.save_replay_buffer(path)  # type: ignore[attr-defined]
                print(f'[ckpt] replay buffer -> {path}')
        if self._next_prune is not None and step >= self._next_prune:
            self._next_prune = (step // self.prune_every + 1) * self.prune_every
            for gone in prune_checkpoints(self.save_path, self.keep,
                                          self.name_prefix):
                print(f'[ckpt] pruned {os.path.basename(gone)}')
        return True


def _update_learning_rate_with_actor_warmup(self, optimizers):
    """actor 预热钩子: 原学习率更新之后, 只给 actor 与熵系数乘预热系数。

    必须是模块级函数, 且预热参数只从实例上的普通数值属性读。SB3 的 `save()` 是
    `data = self.__dict__.copy()` 之后把整个字典交给 cloudpickle, 任何挂在模型
    实例上的闭包/绑定方法都会把 callback、logger 乃至日志后端的线程锁一并拖进
    序列化 —— 存 checkpoint 时报 "cannot pickle '_thread.lock' object"。
    装在类上就没有这个问题: 实例 `__dict__` 里只有两个 int。

    未设 `_actor_warmup_freeze` 的模型(如对手快照池)走原路径, 完全不受影响。
    """
    BaseAlgorithm._update_learning_rate(self, optimizers)
    freeze = getattr(self, '_actor_warmup_freeze', 0)
    if not freeze:
        return
    ramp = getattr(self, '_actor_warmup_ramp', 0)
    step = self.num_timesteps
    factor = (0.0 if step < freeze
              else 1.0 if ramp <= 0
              else min(1.0, (step - freeze) / ramp))
    for group in self.actor.optimizer.param_groups:
        group['lr'] *= factor
    if self.ent_coef_optimizer is not None:
        for group in self.ent_coef_optimizer.param_groups:
            group['lr'] *= factor
    self.logger.record('train/actor_lr_factor', factor)


class ActorWarmupCallback(BaseCallback):
    """两段式 actor 预热: 先冻结策略网, 再线性放开到满学习率。

    动机: 热启动策略一上来就在追一个还不值得信的 Q。s0 退化那次 critic_loss
    开局 3.66e4、一万步后仍有 83 —— actor 在这个窗口里被一个错得离谱的 Q 推着
    走。冻住 actor 让 critic 先在同一份数据分布上收敛, 再按斜坡放开。

    挂钩点必须是 `_update_learning_rate` 而不是 param_group: SB3 的
    `SAC.train()` 每次入口都用 lr_schedule 覆写**所有**优化器的 param_group,
    回调里直接改会在下一次 train() 被抹掉。钩子本体见模块级函数
    `_update_learning_rate_with_actor_warmup`(装在类上, 原因见其 docstring)。

    步数口径是模型绝对步数(`num_timesteps`), 因此续训天然接得上。
    """

    def __init__(self, freeze_steps, ramp_steps=0, verbose=0):
        super().__init__(verbose)
        self.freeze_steps = int(freeze_steps)
        self.ramp_steps = int(ramp_steps)

    def _on_step(self):
        return True

    def _init_callback(self):
        """装钩子(SB3 在 learn() 的 _setup_learn 里调它, 早于任何梯度步)。"""
        model = self.model
        model._actor_warmup_freeze = self.freeze_steps
        model._actor_warmup_ramp = self.ramp_steps
        if SAC._update_learning_rate is not _update_learning_rate_with_actor_warmup:
            SAC._update_learning_rate = _update_learning_rate_with_actor_warmup


def build_callbacks(log_dir, save_freq_total, n_envs, logger, name_prefix='sac',
                    save_replay_buffer_every=None, keep_checkpoints=None):
    """CheckpointCallback(save_vecnormalize=True) + outcome logger。

    save_replay_buffer_every: 传入总步数周期时额外按该周期落盘 replay buffer;
        默认 None = 不存 buffer(SB3 的 save_replay_buffer 会序列化整个预分配
        数组, 体积不随填充量缩小, 故默认关闭、按需开)。
    keep_checkpoints: 传入时只保留最新 N 份 checkpoint, 更旧的连同配对文件删除。
    两者都关时行为与旧版完全一致。
    """
    ckpt_dir = os.path.join(log_dir, 'ckpts')
    callbacks = [
        CheckpointCallback(
            save_freq=max(save_freq_total // n_envs, 1),
            save_path=ckpt_dir,
            name_prefix=name_prefix,
            save_vecnormalize=True,
        ),
        logger,
    ]
    if save_replay_buffer_every or keep_checkpoints:
        callbacks.append(CheckpointHousekeepingCallback(
            ckpt_dir, name_prefix,
            save_replay_buffer_every=save_replay_buffer_every,
            prune_every=save_freq_total,
            keep=keep_checkpoints,
        ))
    return callbacks


def run_dir(run_name, root='runs'):
    """按 RUN_NAME 建立(或复用)输出目录, 返回绝对-相对一致的路径。"""
    name = run_name or datetime.now().strftime('sac_%Y%m%d_%H%M%S')
    d = os.path.join(root, name)
    os.makedirs(d, exist_ok=True)
    return d


def save_artifacts(model, vec_env, log_dir):
    """保存 final_model.zip(所有续训脚本的 RESUME 入口一致)。"""
    model.save(os.path.join(log_dir, 'final_model'))
    vec_env.save(os.path.join(log_dir, 'vec_normalize.pkl'))


def try_load_replay_buffer(model, path):
    """可选 replay buffer(父阶段通常没存); 失败仅告警不阻断。"""
    if path and os.path.exists(path):
        print(f"[train] loading replay buffer from {path}")
        try:
            model.load_replay_buffer(path)
            print(f"[train] replay buffer size = {model.replay_buffer.size()}")
            return True
        except Exception as e:
            print(f"[train] failed to load replay buffer: {e}")
    else:
        print("[train] no replay buffer to load, starting fresh")
    return False


def save_replay_buffer(model, log_dir):
    """把当前 replay buffer 落盘, 供下一阶段可选续用。"""
    model.save_replay_buffer(os.path.join(log_dir, 'replay_buffer.pkl'))


# ---------------------------------------------------------------- outcome logger
class OutcomeStatsMixin:
    """滚动 outcome / landing 距离统计(OutcomeLogger 与 RallyLogger 共用)。"""

    def __init__(self, window=200):
        self.recent_outcomes = deque(maxlen=window)
        self.recent_landing_dist = deque(maxlen=window)

    def collect_outcomes(self, infos):
        for info in infos:
            if 'outcome' in info:
                self.recent_outcomes.append(info['outcome'])
            if 'landing_dist_to_target' in info:
                self.recent_landing_dist.append(float(info['landing_dist_to_target']))

    def record_outcome_rates(self):
        counts = Counter(self.recent_outcomes)
        total = max(len(self.recent_outcomes), 1)
        for key in OUTCOME_KEYS:
            self.logger.record(f'outcome/{key}', counts.get(key, 0) / total)
        self.logger.record('outcome/success_rate', counts.get(SUCCESS_KEY, 0) / total)
        if self.recent_landing_dist:
            self.logger.record('outcome/landing_dist_mean',
                               float(np.mean(self.recent_landing_dist)))
            self.logger.record('outcome/landing_dist_median',
                               float(np.median(self.recent_landing_dist)))


class OutcomeLogger(BaseCallback, OutcomeStatsMixin):
    """单臂守门(Stage 1/2a/3): outcome 分布 + 落点距离。"""

    def __init__(self, window=200, verbose=0):
        super().__init__(verbose)
        OutcomeStatsMixin.__init__(self, window)

    def _on_step(self):
        self.collect_outcomes(self.locals.get('infos', []))
        return True

    def _on_rollout_end(self):
        if not self.recent_outcomes:
            return
        self.record_outcome_rates()


class RallyLogger(OutcomeLogger):
    """双臂自对弈(Stage 4B): 在 outcome 基础上加 rally 长度、落点跟踪斜率。

    与旧 train_stage4_selfplay.RallyLogger 语义一致(lands/targets 来自
    info['land_xy']/info[return_target_2d], rally 长度取 info['rally_length'])。
    """

    def __init__(self, window=300, verbose=0):
        super().__init__(window=window, verbose=verbose)
        self.rallies = deque(maxlen=window)
        self.lands = deque(maxlen=window)
        self.targets = deque(maxlen=window)
        self.track_err = deque(maxlen=window)

    def _on_step(self):
        infos = self.locals.get('infos', [])
        dones = self.locals.get('dones', [])
        self.collect_outcomes(infos)
        for i, info in enumerate(infos):
            if 'land_xy' in info and 'return_target_2d' in info:
                self.lands.append(info['land_xy'])
                self.targets.append(info['return_target_2d'])
                self.track_err.append(float(np.linalg.norm(
                    np.asarray(info['land_xy']) - np.asarray(info['return_target_2d']))))
            if i < len(dones) and dones[i]:
                self.rallies.append(int(info.get('rally_length', 0)))
        return True

    def _on_rollout_end(self):
        if not self.recent_outcomes:
            return
        self.record_outcome_rates()
        if self.rallies:
            self.logger.record('rally/mean', float(np.mean(self.rallies)))
            self.logger.record('rally/max', int(np.max(self.rallies)))
            self.logger.record('rally/p90',
                               float(np.percentile(self.rallies, 90)))

        # 落点跟踪统计: 样本阈值沿用 train_stage4 旧逻辑(>20 / >30)
        arr = np.array(self.lands)
        if len(self.lands) > 20:
            self.logger.record('land/std_x', float(arr[:, 0].std()))
            self.logger.record('land/std_y', float(arr[:, 1].std()))
            self.logger.record('land/track_err', float(np.mean(self.track_err)))

            tgt = np.array(self.targets)
            if len(tgt) > 30:
                for j, ax in enumerate('xy'):
                    t, l = tgt[:, j], arr[:, j]
                    if t.std() > 1e-6:
                        self.logger.record(f'land/slope_{ax}', float(np.polyfit(t, l, 1)[0]))
                        self.logger.record(f'land/corr_{ax}', float(np.corrcoef(t, l)[0, 1]))