# train_ppo_supervised.py — 监管式 PPO 训练: 崩溃/中断自动续跑
"""父进程监管循环, 子进程跑 src/v2/gym_env.py。

背景: round2/2b 训练曾在 40-70k 步概率性原生崩溃(SIGSEGV, 双 OpenMP 冲突,
gym_env.py 已内置单线程 env var 防御)。SIGSEGV 进程直接死亡、Python 捕不到,
故由**父进程**监控: 子进程非常退出(崩溃/手动中断/异常)且没有 DONE 标记时,
自动用最近周期存盘 checkpoints/latest.zip 以 --resume 重启, run 目录与
TensorBoard 保持一致(续跑不换目录)。Ctrl-C 监管进程本身 = 停止重启并留档。

用法(从 robot-hitting/ 下):
  .venv311/Scripts/python.exe train_ppo_supervised.py -- --timesteps 100000 --name round3
  (-- 之后的所有参数原样透传给 gym_env.py; 不支持 --resume/--run-dir, 由本脚本管理)

子进程完成全部步数后写 run_dir/DONE.txt 并退出; 监管看到标记即结束。
"""
import argparse
import datetime
import os
import subprocess
import sys
import time

_REPO = os.path.dirname(os.path.abspath(__file__))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from src.v2.clock import ENV_HZ   # noqa: E402   (run 目录命名缺省频率)

GYM_ENV = os.path.join(_REPO, 'src', 'v2', 'gym_env.py')


def _pick(child_args):
    """从透传参数里提取命名所需字段(--hz/--name), 与 gym_env 的缺省一致。"""
    hz, name = ENV_HZ, None
    it = iter(child_args)
    for tok in it:
        if tok == '--hz':
            try:
                hz = int(next(it))
            except StopIteration:
                pass
        elif tok == '--name' and name is None:
            try:
                name = next(it)
            except StopIteration:
                pass
    return hz, name


def main():
    ap = argparse.ArgumentParser(prog='train_ppo_supervised.py',
                                 description='崩溃自动续跑的 PPO 训练监管循环')
    ap.add_argument('child_args', nargs=argparse.REMAINDER,
                    help='透传给 src/v2/gym_env.py 的全部参数(建议用 -- 前缀分隔)')
    args = ap.parse_args()
    child = list(args.child_args)
    if child and child[0] == '--':          # argparse REMAINDER 会保留分隔符本身, 剥掉
        child = child[1:]
    if '--resume' in child or '--run-dir' in child:
        ap.error('--resume/--run-dir 由监管脚本管理, 请勿透传')

    hz, name = _pick(child)
    tag = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    suffix = f'_{name}' if name else ''
    run_dir = os.path.join('runs', f'googlev1_ppo_{hz}hz_{tag}{suffix}')
    os.makedirs(run_dir, exist_ok=True)
    done_marker = os.path.join(run_dir, 'DONE.txt')

    attempt = 0
    while True:
        attempt += 1
        resume = None
        for cand in (os.path.join(run_dir, 'checkpoints', 'latest.zip'),
                     os.path.join(run_dir, 'ppo.zip')):
            if os.path.exists(cand):
                resume = cand
                break
        cmd = [sys.executable, GYM_ENV]
        cmd += child
        cmd += ['--run-dir', run_dir]
        if resume:
            cmd += ['--resume', resume]
        print(f'\n[supervise] attempt#{attempt} '
              + (f'resume -> {resume}' if resume else 'fresh start')
              + f'\n[supervise] run_dir={run_dir}', flush=True)
        proc = subprocess.Popen(cmd, cwd=_REPO)
        print(f'[supervise] child pid={proc.pid}', flush=True)
        try:
            rc = proc.wait()
        except KeyboardInterrupt:
            print(f'\n[supervise] 监管终止(不再重启); latest={resume or "(无)"}; '
                  f'稍后手动: python src/v2/gym_env.py --run-dir {run_dir} --resume ...',
                  flush=True)
            return
        if os.path.exists(done_marker):
            print(f'[supervise] 训练完成(DONE), 共 {attempt} 次启动 → {run_dir}', flush=True)
            return
        print(f'[supervise] 子进程 rc={rc} 未完成, 2s 后自动重启...', flush=True)
        time.sleep(2)


if __name__ == '__main__':
    main()