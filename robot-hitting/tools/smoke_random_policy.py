# tools/smoke_random_policy.py
"""P1 验收冒烟: 随机策略 200 集全链路统计。

覆盖: 机器人 8 维速度控制(±1→限速缩放→VELOCITY_CONTROL) + 发球(Table VII) + 裁判
五类+ROBOT_BODY 事件 + 状态机终局, 全链无异常。

输出: 终局分布 / 命中拍事件率 / 身体接触率 / 事件直方 / 超时占比 / 均步数。
运行时间 ~5-10 分钟(DIRECT)。

用法(从 robot-hitting/ 下):
  .venv311/Scripts/python.exe tools/smoke_random_policy.py [--n 200] [--seed-base 0]
"""
import argparse
import os
import sys
import time
from collections import Counter

import numpy as np

sys.stdout.reconfigure(encoding='utf-8')

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.v2.env import GoogleV1Env


def main():
    ap = argparse.ArgumentParser(description='随机策略 200 集全链路冒烟统计')
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--seed-base', type=int, default=0)
    args = ap.parse_args()

    win = lose = timeout = paddle_hit = body_hit = 0
    events = Counter()
    steps_sum = 0.0
    mes = None                       # 最近一次 env 的超时步数(缺省 40Hz = 80)
    t0 = time.time()

    for ep in range(args.n):
        env = GoogleV1Env(render=False, with_robot=True)
        try:
            mes = env.max_episode_steps
            env.reset(seed=args.seed_base + ep)
            for _ in range(env.max_episode_steps):
                a = np.random.uniform(-1.0, 1.0, size=8)
                _, _, done, _, info = env.step(a)
                evs = [e for e in (info.get('events') or [])]
                events.update(evs)
                if 'PADDLE_ARM' in evs:
                    paddle_hit += 1
                if 'ROBOT_BODY' in evs:
                    body_hit += 1
                if done:
                    if info['outcome'] == 'DONE_P1_WINPOINT':
                        win += 1
                    else:
                        lose += 1
                    break
            steps_sum += env.step_count
            if env.step_count >= env.max_episode_steps:
                timeout += 1
        finally:
            env.close()
        if (ep + 1) % 50 == 0:
            print(f'  ... {ep + 1}/{args.n} 集, {time.time() - t0:.0f}s', flush=True)

    dt = time.time() - t0
    n = args.n
    print(f'\n=== 随机策略 {n} 集统计 ({dt:.0f}s, 平均 {dt / n:.2f}s/集) ===')
    print(f'WIN   : {win:4d} ({win / n * 100:5.1f}%)')
    print(f'LOSE  : {lose:4d} ({lose / n * 100:5.1f}%)')
    print(f'超时   : {timeout:4d} ({timeout / n * 100:5.1f}%)   [P2_TABLE 超时应计为 WIN]')
    print(f'命中拍 : {paddle_hit:4d} 集 ({paddle_hit / n * 100:5.1f}%)   [PADDLE_ARM 事件出现]')
    print(f'打身体 : {body_hit:4d} 集 ({body_hit / n * 100:5.1f}%)   [ROBOT_BODY 事件出现]')
    print(f'平均步数: {steps_sum / n:.1f} / {mes}')
    print(f'事件直方: ' + ', '.join(f'{k}={v}' for k, v in events.most_common()))


if __name__ == '__main__':
    main()