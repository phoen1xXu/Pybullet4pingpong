#!/usr/bin/env python
# tools/v5_p2_perf_extract.py
"""V5 P2 训练数据的抽取器。两个模式, 都从 TensorBoard 事件文件重建, 不依赖人工转录。

    --curves  抽训练曲线族(outcome 占比 / 回报 / 熵 / 门幅)在若干步标上的取值,
              用于失败分析。runs/ 是 gitignore 的, 故抽出的 CSV 才是可引用的存档件。
    默认      机时侧汇总(吞吐表): time/fps 与门幅记录条数 + manifest 的 n_envs。

存在的理由: 报告引用的数字必须能追溯到磁盘上的原始记录。本脚本是那条路径——
给定 run 目录(或通配), 直接从 `<run>/SAC_1/events.out.tfevents.*` 读回标量。

用法:
  .venv311/Scripts/python.exe tools/v5_p2_perf_extract.py runs/v5_selfplay_20260912_thr*
  .venv311/Scripts/python.exe tools/v5_p2_perf_extract.py --inspect runs/<单个 run>
  .venv311/Scripts/python.exe tools/v5_p2_perf_extract.py --curves --marks 12 \
      --csv docs/baselines/2026-09-12_v5_failure_curves.csv \
      runs/v5_selfplay_20260912_s0_pre_p3 runs/v5_selfplay_20260912_s0 \
      runs/v5_selfplay_20260912_s0warm
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 失败分析关心的曲线。键=事件标签, 值=表头短名。
# 注意 outcome/success_rate 与 outcome/hit_and_land_opponent 在 V5 里**结构性恒为 0**
# (OUTCOME_KEYS 是 v3/v4 词表, V5 裁判只产 hit_but_*/no_return/double_bounce/volley),
# 仍列出以便读者看到"这两条是假曲线"。
CURVE_TAGS = {
    'outcome/missed_far_from_traj': 'far',
    'outcome/missed': 'missed',
    'outcome/missed_insufficient_time': 'no_time',
    'outcome/hit_but_out': 'but_out',
    'outcome/hit_but_land_self': 'land_self',
    'outcome/hit_but_net': 'but_net',
    'outcome/hit_and_land_opponent': 'land_opp',
    'outcome/success_rate': 'succ_rate',
    'rollout/ep_rew_mean': 'ep_rew',
    'train/ent_coef': 'ent_coef',
    'train/critic_loss': 'critic_loss',
    'gate/actor/w_rel': 'gate_w_rel',
    'train/actor_lr_factor': 'lr_factor',
}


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


def value_at(rows, step):
    """步 step 处的取值: 取 step 不大于给定值的最末一条; 全程都晚于它则返回 None。"""
    hit = None
    for _, s, v in rows:
        if s <= step:
            hit = v
        else:
            break
    return hit


def curve_table(run_dir, scalars, marks, tags):
    """→ [{tag_short, step, value}] 长表。逐 run 打印用。"""
    out = []
    for tag, short in tags.items():
        rows = scalars.get(tag)
        if not rows:
            continue
        for m in marks:
            v = value_at(rows, m)
            out.append((short, m, v))
    return out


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


def run_curves(dirs, args):
    """--curves: 逐 run 抽曲线族, 打印宽表并可选落 CSV(报告引用的存档件)。

    步标按**各 run 自己的最大步**等分, 不用全局网格 —— 被中途叫停的 run 若按全局
    网格取值, 超出它实际末端的那几行会被"取不大于该步的最末一条"兜住, 看着像跑平了。
    """
    loaded = [(d, load_scalars(d)) for d in dirs]
    end = {d: max(r[1] for rows in sc.values() for r in rows)
           for d, sc in loaded}
    present = {CURVE_TAGS[t] for _, sc in loaded for t in sc if t in CURVE_TAGS}
    cols = [s for s in CURVE_TAGS.values() if s in present]
    print('| run | 实际最大步 | ' + ' | '.join(
        c for c in cols) + ' |')
    print('|' + '---|' * (len(cols) + 2))
    csv_rows = []
    for d, sc in loaded:
        name = os.path.basename(d).replace('v5_selfplay_20260912_', '')
        top = end[d]
        if args.marks:
            marks = [int(x) for x in args.marks.split(',')]
            marks = [m for m in marks if m <= top] or [top]
        else:
            marks = [int(round(top * i / args.n_marks))
                     for i in range(1, args.n_marks + 1)]
        for m in marks:
            got = {}
            for tag, short in CURVE_TAGS.items():
                rows = sc.get(tag)
                if rows:
                    got[short] = value_at(rows, m)
            cells = []
            for c in cols:
                v = got.get(c)
                cells.append('' if v is None else f'{v:.3g}')
            print(f'| {name} | {m} | ' + ' | '.join(cells) + ' |')
            csv_rows.append({'run': name, 'step': m, **got})
    if args.csv:
        import csv
        os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
        with open(args.csv, 'w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=['run', 'step'] + cols,
                               extrasaction='ignore')
            w.writeheader()
            w.writerows(csv_rows)
        print(f'CSV_WRITTEN {args.csv}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+', help='run 目录或通配')
    ap.add_argument('--inspect', action='store_true',
                    help='列出全部标量标签与条数, 不打印表')
    ap.add_argument('--curves', action='store_true',
                    help='抽训练曲线族而非吞吐表')
    ap.add_argument('--marks', default=None,
                    help='曲线步标, 逗号分隔; 缺省用 --n-marks 等分')
    ap.add_argument('--n-marks', type=int, default=10,
                    help='等分步标个数(--curves 下生效)')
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

    if args.curves:
        run_curves(dirs, args)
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
