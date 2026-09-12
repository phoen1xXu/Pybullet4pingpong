"""V5 训练断点续训单测(V5_PLAN §10 P2)。

覆盖: checkpoint 三件套的命名解析/配对/清理、低频 buffer 回调的绝对步数排程、
续训参数解析(种子/步数/环境数须与原 run 一致)、快照回调的入池状态磁盘推断。
不建 pybullet 环境、不跑 learn 循环。

运行: archives 根下 `../../.venv311/Scripts/python.exe -m pytest src/tests/test_train_resume.py -q`
"""
import json
import os
import subprocess
import sys
import zipfile
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pytest

from src.training import sb3_training as st


def _touch(path):
    with open(path, 'w', encoding='utf-8') as f:
        f.write('x')
    return str(path)


def _make_ckpt(ckpt_dir, steps, *, vecnorm=True, buffer=False):
    """造一份 checkpoint 文件(内容无关紧要, 只测命名/配对/完整性)。"""
    with zipfile.ZipFile(os.path.join(ckpt_dir, f'v5_{steps}_steps.zip'), 'w') as z:
        z.writestr('data', '{}')
    if vecnorm:
        _touch(os.path.join(ckpt_dir, f'v5_vecnormalize_{steps}_steps.pkl'))
    if buffer:
        _touch(os.path.join(ckpt_dir, f'v5_replay_buffer_{steps}_steps.pkl'))


def _make_truncated_ckpt(ckpt_dir, steps):
    """半截 zip(写盘途中被杀的样子): 有文件名但无中央目录记录。"""
    path = os.path.join(ckpt_dir, f'v5_{steps}_steps.zip')
    with open(path, 'wb') as f:
        f.write(b'PK\x03\x04 truncated')
    return path


# ---------------------------------------------------------------- 命名解析
def test_ckpt_steps_parsing():
    assert st._ckpt_steps('v5_50000_steps.zip', 'v5', '') == 50000
    assert st._ckpt_steps('v5_vecnormalize_50000_steps.pkl', 'v5', 'vecnormalize') == 50000
    assert st._ckpt_steps('v5_replay_buffer_150000_steps.pkl', 'v5', 'replay_buffer') == 150000
    # 类型不匹配 / 非数字 / 别的前缀一律不认
    assert st._ckpt_steps('v5_vecnormalize_50000_steps.pkl', 'v5', '') is None
    assert st._ckpt_steps('v5_50000_steps.zip', 'v5', 'vecnormalize') is None
    assert st._ckpt_steps('v5_abc_steps.zip', 'v5', '') is None
    assert st._ckpt_steps('snap_50000.zip', 'v5', '') is None
    assert st._ckpt_steps('v5_50000_steps.pkl', 'v5', '') is None


# ---------------------------------------------------------------- 最新 checkpoint 定位
def test_find_latest_checkpoint_missing_or_empty(tmp_path):
    assert st.find_latest_checkpoint(str(tmp_path / 'nope'), 'v5') is None
    empty = tmp_path / 'ckpts'
    empty.mkdir()
    assert st.find_latest_checkpoint(str(empty), 'v5') is None


def test_find_latest_checkpoint_picks_max_steps(tmp_path):
    ckpts = tmp_path / 'ckpts'
    ckpts.mkdir()
    _make_ckpt(str(ckpts), 50000)
    _make_ckpt(str(ckpts), 150000, buffer=True)
    _make_ckpt(str(ckpts), 100000)

    steps, model, vecnorm, buffer = st.find_latest_checkpoint(str(ckpts), 'v5')
    assert steps == 150000
    assert os.path.basename(model) == 'v5_150000_steps.zip'
    assert os.path.basename(vecnorm) == 'v5_vecnormalize_150000_steps.pkl'
    assert os.path.basename(buffer) == 'v5_replay_buffer_150000_steps.pkl'


def test_find_latest_checkpoint_buffer_not_newer_than_model(tmp_path):
    """buffer 按更低频落盘, 取不超过模型步数的最新一份。"""
    ckpts = tmp_path / 'ckpts'
    ckpts.mkdir()
    _make_ckpt(str(ckpts), 100000, buffer=True)
    _make_ckpt(str(ckpts), 200000)          # 最新模型这一步没有 buffer
    _make_ckpt(str(ckpts), 300000)          # 更旧的模型, buffer 反而更新

    steps, _, _, buffer = st.find_latest_checkpoint(str(ckpts), 'v5')
    assert steps == 300000
    assert os.path.basename(buffer) == 'v5_replay_buffer_100000_steps.pkl'


def test_find_latest_checkpoint_without_paired_vecnorm(tmp_path):
    """缺配对归一化时 vecnorm 为 None(调用方据此报错, 不静默重置统计)。"""
    ckpts = tmp_path / 'ckpts'
    ckpts.mkdir()
    _make_ckpt(str(ckpts), 50000, vecnorm=False)
    steps, _, vecnorm, buffer = st.find_latest_checkpoint(str(ckpts), 'v5')
    assert steps == 50000 and vecnorm is None and buffer is None


def test_find_latest_checkpoint_skips_truncated_zip(tmp_path):
    """写盘途中被杀留下的半截 zip 要被跳过, 否则自动续训会反复挑中它。"""
    ckpts = tmp_path / 'ckpts'
    ckpts.mkdir()
    _make_ckpt(str(ckpts), 200)
    _make_truncated_ckpt(str(ckpts), 400)      # 更新的那一份是坏的

    steps, model, _, _ = st.find_latest_checkpoint(str(ckpts), 'v5')
    assert steps == 200
    assert os.path.basename(model) == 'v5_200_steps.zip'


def test_find_latest_checkpoint_all_truncated(tmp_path):
    ckpts = tmp_path / 'ckpts'
    ckpts.mkdir()
    _make_truncated_ckpt(str(ckpts), 400)
    assert st.find_latest_checkpoint(str(ckpts), 'v5') is None


# ---------------------------------------------------------------- 旧 checkpoint 清理
def test_prune_checkpoints_keeps_newest_and_pairs(tmp_path):
    ckpts = tmp_path / 'ckpts'
    ckpts.mkdir()
    for s in (10000, 20000, 30000):
        _make_ckpt(str(ckpts), s, buffer=True)
    _touch(str(ckpts / 'snap_5000.zip'))        # 快照不归 checkpoint 管
    _touch(str(ckpts / 'notes.txt'))

    removed = st.prune_checkpoints(str(ckpts), keep=2, name_prefix='v5')
    names = sorted(os.path.basename(p) for p in removed)
    assert names == ['v5_10000_steps.zip', 'v5_replay_buffer_10000_steps.pkl',
                     'v5_vecnormalize_10000_steps.pkl']
    assert st.find_latest_checkpoint(str(ckpts), 'v5')[0] == 30000
    assert os.path.exists(ckpts / 'v5_20000_steps.zip')
    assert os.path.exists(ckpts / 'v5_replay_buffer_20000_steps.pkl')
    assert os.path.exists(ckpts / 'snap_5000.zip')
    assert os.path.exists(ckpts / 'notes.txt')


def test_prune_checkpoints_noop_below_keep(tmp_path):
    ckpts = tmp_path / 'ckpts'
    ckpts.mkdir()
    _make_ckpt(str(ckpts), 10000)
    assert st.prune_checkpoints(str(ckpts), keep=3, name_prefix='v5') == []
    assert st.prune_checkpoints(str(ckpts), keep=None, name_prefix='v5') == []
    assert st.prune_checkpoints(str(tmp_path / 'nope'), keep=1, name_prefix='v5') == []


# ---------------------------------------------------------------- 中断即时存档
def _fake_model_save(path):
    """照 SB3 的 model.save 补 .zip 后缀, 并写一个能通过完整性校验的 zip。"""
    with zipfile.ZipFile(path + '.zip', 'w') as z:
        z.writestr('data', '{}')


def test_save_interrupt_checkpoint_lands_on_latest_step(tmp_path):
    """按当前真实步数命名, 于是 find_latest_checkpoint 直接挑中它 —— 断点即续训点。

    周期 checkpoint 只落在 save_freq 整数倍上, 没有这份时被打断最多回退 50k 步。
    """
    ckpts = tmp_path / 'ckpts'
    ckpts.mkdir()
    _make_ckpt(str(ckpts), 50_000)                 # 上一个周期边界
    model = SimpleNamespace(num_timesteps=68_432, save=_fake_model_save)
    vn = SimpleNamespace(save=_touch)

    assert st.save_interrupt_checkpoint(model, vn, str(ckpts), 'v5') is True
    steps, model_path, vn_path, _ = st.find_latest_checkpoint(str(ckpts), 'v5')
    assert steps == 68_432
    assert os.path.basename(model_path) == 'v5_68432_steps.zip'
    assert os.path.basename(vn_path) == 'v5_vecnormalize_68432_steps.pkl'


def test_save_interrupt_checkpoint_never_masks_original_error(tmp_path):
    """写盘失败只告警不上抛: 调用点正在处理原始异常, 覆盖它会让根因更难查。"""
    ckpts = tmp_path / 'ckpts'
    ckpts.mkdir()

    def boom(path):
        raise OSError('disk full')

    model = SimpleNamespace(num_timesteps=1234, save=boom)
    assert st.save_interrupt_checkpoint(
        model, SimpleNamespace(save=_touch), str(ckpts), 'v5') is False


def test_save_interrupt_checkpoint_normalizes_before_model(tmp_path):
    """模型最后落盘: 中途失败最坏留下无人认领的 pkl, 不会留下缺配对统计的模型 zip。

    后者会被 --resume 挑中, 而缺配对归一化是直接 SystemExit 的硬失败 —— 比回退到
    旧的完好 checkpoint 更糟。
    """
    ckpts = tmp_path / 'ckpts'
    ckpts.mkdir()
    _make_ckpt(str(ckpts), 50_000)

    def boom(path):
        raise OSError('disk full')

    model = SimpleNamespace(num_timesteps=68_000, save=boom)
    assert st.save_interrupt_checkpoint(
        model, SimpleNamespace(save=_touch), str(ckpts), 'v5') is False
    steps, _, vn_path, _ = st.find_latest_checkpoint(str(ckpts), 'v5')
    assert steps == 50_000                         # 仍指向完好那份
    assert vn_path is not None


# ---------------------------------------------------------------- 低频 buffer 回调
def _attach_housekeeping(cb, num_timesteps, tmp_path):
    """挂一个够用的假 model: 只提供 BaseCallback 会用到的字段。"""
    model = SimpleNamespace(num_timesteps=num_timesteps, logger=None,
                            replay_buffer=object(), saved=[])

    def save_replay_buffer(path):
        model.saved.append(os.path.basename(path))
        _touch(path)

    model.save_replay_buffer = save_replay_buffer
    cb.init_callback(model)
    return model


def test_housekeeping_schedule_is_absolute_not_relative(tmp_path):
    """续训时按绝对步数排程: 从 120k 起, 下一个到期点是 150k 而非 120k+周期。"""
    cb = st.CheckpointHousekeepingCallback(str(tmp_path), 'v5',
                                           save_replay_buffer_every=150_000)
    model = _attach_housekeeping(cb, 120_000, tmp_path)
    assert cb._next_buffer == 150_000

    cb.num_timesteps = 149_999
    cb._on_step()
    assert model.saved == []

    cb.num_timesteps = 150_000
    cb._on_step()
    assert model.saved == ['v5_replay_buffer_150000_steps.pkl']
    assert cb._next_buffer == 300_000


def test_housekeeping_does_not_catch_up_missed_periods(tmp_path):
    """跨过多个周期只补存一次, 不重放历史周期。"""
    cb = st.CheckpointHousekeepingCallback(str(tmp_path), 'v5',
                                           save_replay_buffer_every=150_000)
    model = _attach_housekeeping(cb, 0, tmp_path)
    cb.num_timesteps = 400_000
    cb._on_step()
    assert len(model.saved) == 1
    assert cb._next_buffer == 450_000


def test_housekeeping_prunes_on_model_cadence(tmp_path):
    cb = st.CheckpointHousekeepingCallback(str(tmp_path), 'v5',
                                           save_replay_buffer_every=150_000,
                                           prune_every=50_000, keep=2)
    _attach_housekeeping(cb, 0, tmp_path)
    for s in (50000, 100000, 150000):
        _make_ckpt(str(tmp_path), s)
    cb.num_timesteps = 150_000
    cb._on_step()
    assert not os.path.exists(tmp_path / 'v5_50000_steps.zip')
    assert os.path.exists(tmp_path / 'v5_150000_steps.zip')


# ---------------------------------------------------------------- 回调装配的向后兼容
def test_build_callbacks_default_leaves_other_scripts_untouched(tmp_path):
    """两个新开关默认关闭: 不产生 buffer 文件、不清理, 回调数不变。"""
    cbs = st.build_callbacks(str(tmp_path), 50_000, 4, st.OutcomeLogger())
    assert len(cbs) == 2
    assert not any(isinstance(c, st.CheckpointHousekeepingCallback) for c in cbs)


def test_build_callbacks_adds_housekeeping_when_requested(tmp_path):
    cbs = st.build_callbacks(str(tmp_path), 50_000, 4, st.OutcomeLogger(),
                             name_prefix='v5', save_replay_buffer_every=150_000,
                             keep_checkpoints=3)
    house = [c for c in cbs if isinstance(c, st.CheckpointHousekeepingCallback)]
    assert len(house) == 1
    assert house[0].buffer_every == 150_000
    assert house[0].keep == 3
    assert house[0].prune_every == 50_000     # 清理跟着模型 checkpoint 周期走


def test_write_run_manifest_records_seed(tmp_path):
    st.write_run_manifest(str(tmp_path), run_name='v5_seed', seed=2,
                          total_timesteps=10, n_envs=4)
    with open(tmp_path / 'run_manifest.json', encoding='utf-8') as f:
        assert json.load(f)['seed'] == 2


# ---------------------------------------------------------------- 续训参数解析
def _fake_run(tmp_path, *, manifest=None, ckpt_steps=50000, buffer=True):
    run = tmp_path / 'v5_selfplay_20260915_run1'
    ckpts = run / 'ckpts'
    ckpts.mkdir(parents=True)
    _make_ckpt(str(ckpts), ckpt_steps, buffer=buffer)
    if manifest is not None:
        with open(run / 'run_manifest.json', 'w', encoding='utf-8') as f:
            json.dump(manifest, f)
    return run


def test_resolve_resume_target_accepts_dir_and_zip(tmp_path):
    run = _fake_run(tmp_path)
    from train_v5_selfplay import resolve_resume_target

    log_dir, ckpt = resolve_resume_target(str(run))
    assert os.path.basename(log_dir) == run.name
    assert os.path.basename(ckpt) == 'v5_50000_steps.zip'

    log_dir2, ckpt2 = resolve_resume_target(ckpt)
    assert log_dir2 == log_dir and ckpt2 == ckpt


def test_resolve_resume_target_rejects_run_without_checkpoint(tmp_path):
    from train_v5_selfplay import resolve_resume_target

    empty = tmp_path / 'v5_empty'
    (empty / 'ckpts').mkdir(parents=True)
    with pytest.raises(SystemExit):
        resolve_resume_target(str(empty))


def test_resolve_run_args_takes_protocol_from_manifest(tmp_path):
    from train_v5_selfplay import resolve_run_args

    run = _fake_run(tmp_path, manifest={'seed': 2, 'total_timesteps': 1_500_000,
                                        'n_envs': 4})
    args = SimpleNamespace(resume=str(run), run_dir=None, name='ignored',
                           seed=None, timesteps=None, n_envs=None)
    log_dir, ckpt, seed, total, n_envs = resolve_run_args(args)
    assert (seed, total, n_envs) == (2, 1_500_000, 4)
    assert os.path.basename(ckpt) == 'v5_50000_steps.zip'


def test_resolve_run_args_rejects_seed_or_env_change(tmp_path):
    """种子/环境数变了就不是同一个 run: 报错而非静默接受。"""
    from train_v5_selfplay import resolve_run_args

    run = _fake_run(tmp_path, manifest={'seed': 2, 'total_timesteps': 1_500_000,
                                        'n_envs': 4})

    def _args(**kw):
        base = dict(resume=str(run), run_dir=None, name='ignored',
                    seed=None, timesteps=None, n_envs=None)
        base.update(kw)
        return SimpleNamespace(**base)

    with pytest.raises(SystemExit):
        resolve_run_args(_args(seed=1))
    with pytest.raises(SystemExit):
        resolve_run_args(_args(n_envs=2))
    # 总步数允许显式延长
    assert resolve_run_args(_args(timesteps=3_000_000))[3] == 3_000_000


# ---------------------------------------------------------------- 快照回调状态推断
def test_snapshot_callback_infers_state_from_disk(tmp_path):
    from train_v5_selfplay import SnapshotCallback

    snap_dir = tmp_path / 'snapshots'
    snap_dir.mkdir()
    # 全新开训: 目录为空 → 首个快照未入池, 评估计数从头开始
    fresh = SnapshotCallback(None, str(snap_dir))
    assert fresh.first_done is False and fresh.last_eval == -1

    # 续训: 目录已有快照 → 首个快照视为已入池, 评估对齐到当前步数
    _touch(str(snap_dir / 'snap_150000.zip'))
    resumed = SnapshotCallback(None, str(snap_dir), resume_step=300_000)
    assert resumed.first_done is True and resumed.last_eval == 300_000


# ---------------------------------------------------------------- 监管循环
def _sub(monkeypatch, log_dir, codes, done_at=None, interrupt_at=None,
         hang_at=None):
    """替掉 subprocess.Popen: 按 codes 依次返回退出码。

    done_at 那一次写 DONE.txt; interrupt_at 那一次的首次 wait() 抛
    KeyboardInterrupt(父进程收到 Ctrl-C); hang_at 那一次的带超时 wait() 抛
    TimeoutExpired(子进程卡住不退出)。events 记录 wait/kill 的调用次序与超时值。
    """
    import train_v5_selfplay as tvs

    calls = []
    events = []

    class _FakePopen:
        def __init__(self, argv, *a, **kw):
            calls.append(list(argv))
            self._i = len(calls) - 1
            self._code = codes[min(self._i, len(codes) - 1)]
            self._waits = 0
            if done_at is not None and self._i == done_at:
                _touch(str(log_dir / 'DONE.txt'))

        def wait(self, timeout=None):
            self._waits += 1
            events.append(('wait', self._i, timeout))
            if self._i == interrupt_at and self._waits == 1:
                raise KeyboardInterrupt
            if self._i == hang_at and timeout is not None:
                raise subprocess.TimeoutExpired(cmd='child', timeout=timeout)
            return self._code

        def kill(self):
            events.append(('kill', self._i))

    monkeypatch.setattr(tvs, 'subprocess', SimpleNamespace(
        Popen=_FakePopen, TimeoutExpired=subprocess.TimeoutExpired))
    return tvs, calls, events


def test_supervise_stops_when_child_completes(tmp_path, monkeypatch):
    log_dir = tmp_path / 'run'
    (log_dir / 'ckpts').mkdir(parents=True)
    tvs, calls, _ = _sub(monkeypatch, log_dir, [0], done_at=0)
    assert tvs.supervise(['child'], str(log_dir), max_restarts=3) == 0
    assert len(calls) == 1


def test_supervise_restarts_with_latest_checkpoint(tmp_path, monkeypatch):
    log_dir = tmp_path / 'run'
    ckpts = log_dir / 'ckpts'
    ckpts.mkdir(parents=True)
    _make_ckpt(str(ckpts), 200)
    _make_ckpt(str(ckpts), 400)          # 崩溃后应从这里续, 不是从 200
    tvs, calls, _ = _sub(monkeypatch, log_dir, [1, 0], done_at=1)

    assert tvs.supervise(['child'], str(log_dir), max_restarts=3) == 0
    assert len(calls) == 2
    assert '--resume' not in calls[0]     # 首次不带续训
    idx = calls[1].index('--resume')
    assert os.path.basename(calls[1][idx + 1]) == 'v5_400_steps.zip'


def test_supervise_replaces_existing_resume_flag(tmp_path, monkeypatch):
    """已是续训启动时, 重启只换 --resume 的值, 不重复追加。"""
    log_dir = tmp_path / 'run'
    ckpts = log_dir / 'ckpts'
    ckpts.mkdir(parents=True)
    _make_ckpt(str(ckpts), 400)
    tvs, calls, _ = _sub(monkeypatch, log_dir, [1, 0], done_at=1)

    tvs.supervise(['child', '--resume', 'stale.zip'], str(log_dir), max_restarts=3)
    assert calls[1].count('--resume') == 1
    assert os.path.basename(calls[1][calls[1].index('--resume') + 1]) == 'v5_400_steps.zip'


def test_supervise_gives_up_without_checkpoint(tmp_path, monkeypatch):
    log_dir = tmp_path / 'run'
    (log_dir / 'ckpts').mkdir(parents=True)
    tvs, calls, _ = _sub(monkeypatch, log_dir, [1])
    assert tvs.supervise(['child'], str(log_dir), max_restarts=3) != 0
    assert len(calls) == 1                # 没有 checkpoint 就不重启


def test_supervise_respects_max_restarts(tmp_path, monkeypatch):
    log_dir = tmp_path / 'run'
    ckpts = log_dir / 'ckpts'
    ckpts.mkdir(parents=True)
    _make_ckpt(str(ckpts), 200)
    tvs, calls, _ = _sub(monkeypatch, log_dir, [1])   # 永远崩溃, 永不写 DONE
    assert tvs.supervise(['child'], str(log_dir), max_restarts=2) != 0
    assert len(calls) == 3                # 首次 + 2 次重启


def test_supervise_waits_for_child_checkpoint_on_interrupt(tmp_path, monkeypatch):
    """Ctrl-C 后父进程要等子进程写完中断存档再退。

    信号发给整个控制台, 子进程同时收到并开始落盘; 父进程先退会把它撇在半路
    (被上层进程树清理时连带杀掉), 那份存档就永远写不完。
    """
    log_dir = tmp_path / 'run'
    ckpts = log_dir / 'ckpts'
    ckpts.mkdir(parents=True)
    _make_ckpt(str(ckpts), 200)
    tvs, calls, events = _sub(monkeypatch, log_dir, [130], interrupt_at=0)

    assert tvs.supervise(['child'], str(log_dir), child_grace=5) == 130
    assert len(calls) == 1                     # 不重启
    waits = [e for e in events if e[0] == 'wait']
    assert [w[2] for w in waits] == [None, 5]  # 首次无超时 + 补一次带超时的等
    assert not [e for e in events if e[0] == 'kill']


def test_supervise_kills_child_stuck_on_interrupt(tmp_path, monkeypatch):
    """子进程卡住不退出则强杀, 否则写盘卡死会把父进程一起拖住。"""
    log_dir = tmp_path / 'run'
    (log_dir / 'ckpts').mkdir(parents=True)
    tvs, _, events = _sub(monkeypatch, log_dir, [130], interrupt_at=0, hang_at=0)

    assert tvs.supervise(['child'], str(log_dir), child_grace=5) == 130
    assert [e for e in events if e[0] == 'kill'] == [('kill', 0)]


# ------------------------------------------------- 全新开训的同名目录护栏
def test_fresh_run_dir_reuses_empty_dir_but_refuses_non_empty(tmp_path, monkeypatch):
    """空目录(上次失败留下的)可复用; 有内容则报错而非静默覆盖。

    静默覆盖的代价: manifest 与 final_model 被改写、ckpts 混在一起使续训挑到别的
    run 的 checkpoint、SnapshotCallback 从磁盘上的 snap_*.zip 误判首个快照已入池。
    """
    monkeypatch.chdir(tmp_path)
    from train_v5_selfplay import _fresh_run_dir

    first = _fresh_run_dir('s0')
    assert os.path.isdir(first)
    assert _fresh_run_dir('s0') == first            # 空目录可复用
    _touch(os.path.join(first, 'run_manifest.json'))
    with pytest.raises(SystemExit):
        _fresh_run_dir('s0')


def test_resolve_run_args_fresh_start_refuses_existing_dir(tmp_path, monkeypatch):
    """用户面行为: 复制配置只改 --seed 的写法会在启动时就被拦下。"""
    monkeypatch.chdir(tmp_path)
    from train_v5_selfplay import _fresh_run_dir, resolve_run_args

    d = _fresh_run_dir('s0')
    _touch(os.path.join(d, 'run_manifest.json'))
    args = SimpleNamespace(resume=None, run_dir=None, name='s0',
                           seed=1, timesteps=None, n_envs=None)
    with pytest.raises(SystemExit):
        resolve_run_args(args)


def test_child_process_with_run_dir_is_not_blocked(tmp_path, monkeypatch):
    """监管子进程带 --run-dir 进场时目录已由父进程建好, 护栏不得误伤。"""
    monkeypatch.chdir(tmp_path)
    from train_v5_selfplay import resolve_run_args

    d = tmp_path / 'runs' / 'v5_selfplay_20260915_s0'
    d.mkdir(parents=True)
    _touch(str(d / 'run_manifest.json'))            # 非空: 父进程已写过 manifest
    args = SimpleNamespace(resume=None, run_dir=str(d), name='s0',
                           seed=0, timesteps=None, n_envs=None)
    log_dir, ckpt, seed, _total, _n_envs = resolve_run_args(args)
    assert log_dir == str(d) and ckpt is None and seed == 0


# ------------------------------------------------- --resume 按 run 名解析
def test_resolve_run_name_picks_latest_date(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from train_v5_selfplay import _resolve_run_name

    for date in ('20260910', '20260913', '20260912'):
        (tmp_path / 'runs' / f'v5_selfplay_{date}_s0').mkdir(parents=True)
    (tmp_path / 'runs' / 'v5_selfplay_20260914_s1').mkdir()   # 别的种子, 不匹配
    assert os.path.basename(_resolve_run_name('s0')) == \
        'v5_selfplay_20260913_s0'


def test_resolve_run_name_unknown(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from train_v5_selfplay import _resolve_run_name

    (tmp_path / 'runs').mkdir()
    with pytest.raises(SystemExit):
        _resolve_run_name('nope')


def test_resolve_resume_target_accepts_run_name(tmp_path, monkeypatch):
    """--resume s1 走通全链, 于是运行配置不必写死带日期的目录。"""
    monkeypatch.chdir(tmp_path)
    from train_v5_selfplay import resolve_resume_target

    ckpts = tmp_path / 'runs' / 'v5_selfplay_20260915_s1' / 'ckpts'
    ckpts.mkdir(parents=True)
    _make_ckpt(str(ckpts), 50000)
    log_dir, ckpt = resolve_resume_target('s1')
    assert os.path.basename(log_dir) == 'v5_selfplay_20260915_s1'
    assert os.path.basename(ckpt) == 'v5_50000_steps.zip'


def test_warmup_schedule_inherited_on_resume(tmp_path):
    """续训省略 --freeze-steps 时从原 run 的 manifest 继承, 而不是取常量默认 0。

    回归隐患: 若退回 0, 续训的第一个梯度步就把刚冻住的 actor 放开, 且没有任何
    提示 —— 20k 的预热对照会在续训那一刻静默变成普通训练。
    """
    from train_v5_selfplay import resolve_warmup
    (tmp_path / 'run_manifest.json').write_text(
        json.dumps({'actor_warmup': {'freeze': 5000, 'ramp': 5000}}),
        encoding='utf-8')

    omitted = SimpleNamespace(freeze_steps=None, ramp_steps=None)
    assert resolve_warmup(omitted, str(tmp_path)) == (5000, 5000)
    # 显式给值可覆盖(想提前放开时用)
    override = SimpleNamespace(freeze_steps=0, ramp_steps=0)
    assert resolve_warmup(override, str(tmp_path)) == (0, 0)
    # 没有 manifest(全新开训/老 run)退回常量默认
    assert resolve_warmup(omitted, str(tmp_path / 'nope')) == (0, 0)
