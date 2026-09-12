#!/usr/bin/env python
# tools/v5_p2_perf_extract.py
"""V5 P2 训练吞吐对照数据的抽取器: 从 TensorBoard 事件文件重建可引用的机时表。

存在的理由: 报告引用的吞吐数字必须能追溯到磁盘上的原始记录。本脚本是那条路径——
给定 run 目录(或通配), 直接从 `<run>/SAC_1/events.out.tfevents.*` 读回
`time/fps` / `time/total_timesteps` / 门幅记录的条数与时间戳, 与 `run_manifest.json`
的 n_envs 一起算出"梯度更新/秒", 不依赖任何人工转录。

用法:
  .venv311/Scripts/python.exe tools/v5_p2_perf_extract.py runs/v5_selfplay_20260912_thr*
  .venv311/Scripts/python.exe tools/v5_p2_perf_extract.py --inspect runs/<单个 run>
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_scalars(run_dir):
    """读一个 run 的全部标量 → {tag: [(wall_time, step, value), ...]}。"""
    from tensorboard.backend.event_processing.event_accumulator import (
        EventAccumulator,
    )
    files = glob.glob(os.path.join(run_dir, '*', 'events.out.tfevents.*'))
    if not files:
        raise FileNotFoundError(os.path.join(run_dir, 'SAC_1/events.*'))
    # 同名 run 可能被续训拆成多个事件文件, 全读后按 wall_time 合并
    merged = {}
    for f in sorted(files):
        acc = EventAccumulator(f, size_guidance={'scalars': 0})
        acc.Reload()
        for tag in acc.Tags()['scalars']:
            merged.setdefault(tag, []).extend(
                [(e.wall_time, e.step, e.value)
                 for e in acc.Scalars(tag)])
    for tag in merged:
        merged[tag].sort(key=lambda r: r[0])
    return merged


def summarize(run_dir, scalars):
    """一个 run 的机时侧汇总。

    口径: SB3 的 time/total_timesteps 用 exclude="tensorboard" 落盘, 事件文件里
    没有, 故步数取标量事件自带的 step 字段(每次 dump 写入当时的 num_timesteps)。

    更新率由步数除以 n_envs 得到, 这是恒等关系而非近似: SB3 的 off-policy 循环每次
    collect_rollouts 推进一个向量步、做一次梯度更新, 故 env 步数 ≡ 步数 / n_envs。
    时间窗取训练期(首个 env step 到末个 env step); 其前的环境构造与热启动纯评估
    不计入, 故略小于进程总时长——引用时按"训练期墙钟"标注。
    """
    with open(os.path.join(run_dir, 'run_manifest.json'),
              encoding='utf-8') as fh:
        man = json.load(fh)
    n_envs = man['n_envs']
    gate_rows = scalars.get('gate/actor/w_norm', [])
    t0 = gate_rows[0][0]
    t1 = gate_rows[-1][0]
    wall = t1 - t0
    steps = max(r[1] for rows in scalars.values() for r in rows)
    env_steps = steps / n_envs
    return {
        'run': os.path.basename(run_dir),
        'n_envs': n_envs,
        'steps': steps,
        'env_steps': int(env_steps),
        'wall_s': wall,
        'steps_per_s': steps / wall if wall > 0 else float('nan'),
        'updates_per_s': env_steps / wall if wall > 0 else float('nan'),
        # 诊断量, 不入表: TB 的记录条数有零星缺口(日志 dump 与步进不同拍), 不是
        # env 步数。留此列是为了让缺口一目了然, 防止被误当成步数使用。
        'tb_records': len(gate_rows),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+', help='run 目录或通配')
    ap.add_argument('--inspect', action='store_true',
                    help='列出全部标量标签与条数, 不打印表')
    ap.add_argument('--csv', default=None,
                    help='把表写成 CSV(签名入库存档; runs/ 是 gitignore 的)')
    args = ap.parse_args()

    dirs = []
    for pat in args.runs:
        hit = sorted(glob.glob(pat))
        dirs.extend(h if os.path.isdir(h) else [pat] for h in (hit or [pat]))

    if args.inspect:
        for d in dirs:
            print(f'=== {d} ===')
            for tag, rows in sorted(load_scalars(d).items()):
                print(f'  {tag:32s} n={len(rows):6d} '
                      f'first={rows[0][2]:.6g} last={rows[-1][2]:.6g}')
        return

    rows = [summarize(d, load_scalars(d)) for d in dirs]
    hdr = ('| run | n_envs | 步数 | env 步数 | 训练期墙钟 s | steps/s '
           '| env 步/s(= 更新/s) |')
    print(hdr)
    print('|' + '---|' * 7)
    for r in rows:
        print(f"| {r['run'].replace('v5_selfplay_20260912_', '')} "
              f"| {r['n_envs']} | {r['steps']} | {r['env_steps']} "
              f"| {r['wall_s']:.1f} | {r['steps_per_s']:.2f} "
              f"| {r['updates_per_s']:.2f} |")

    if args.csv:
        import csv
        cols = ['run', 'n_envs', 'steps', 'env_steps', 'wall_s', 'steps_per_s',
                'updates_per_s', 'tb_records']
        with open(args.csv, 'w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore')
            w.writeheader()
            for r in rows:
                w.writerow({k: r[k] for k in cols})
        print(f'CSV_WRITTEN {args.csv}')


if __name__ == '__main__':
    main()
