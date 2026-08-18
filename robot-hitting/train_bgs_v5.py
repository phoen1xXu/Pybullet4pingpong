# train_bgs_v5.py — BGS 主训练 CLI(SPEC §8.2 / P3d)
"""用法:
  python train_bgs_v5.py                          # 默认 configs/train_bgs_default.yaml
  python train_bgs_v5.py --workers 16 --n-iterations 500   # 覆盖超参(本地预算口径)
  python train_bgs_v5.py --resume runs/googlev1_bgs_xxx/ckpts/ckpt_00100.npz
"""
import argparse
import datetime
import os
import sys

import yaml

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src')
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from src.v2 import trainer as trainer_mod          # noqa: E402
from src.v2.trainer import BGSTrainer             # noqa: E402

DEFAULT_CFG = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           'src', 'v2', 'configs', 'train_bgs_default.yaml')


def main():
    ap = argparse.ArgumentParser(description='V2 BGS 回球任务主训练(REF §7, Table IV)')
    ap.add_argument('--config', default=DEFAULT_CFG)
    ap.add_argument('--workers', type=int, default=None)
    ap.add_argument('--n-iterations', type=int, default=None, help='本地预算折算(默认 10000)')
    ap.add_argument('--resume', default=None, help='续跑: ckpt npz 路径')
    ap.add_argument('--name', default=None, help='runs 目录名后缀')
    args = ap.parse_args()

    with open(args.config, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    if args.workers:
        cfg['workers'] = args.workers
    if args.n_iterations:
        cfg['n_iterations'] = args.n_iterations

    tag = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    suffix = f'_{args.name}' if args.name else ''
    run_dir = os.path.join('runs', f'googlev1_bgs_{tag}{suffix}')
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, 'config.yaml'), 'w', encoding='utf-8') as f:
        yaml.safe_dump(cfg, f)

    t = BGSTrainer(cfg, run_dir, workers=args.workers)
    try:
        if args.resume:
            t.load_checkpoint(args.resume)
        print(f'run_dir={run_dir}  dim={t.bgs.dim}  workers={t._pool._processes if t._pool else "toy"}',
              flush=True)
        t.train()
    finally:
        t.close()


if __name__ == '__main__':
    main()