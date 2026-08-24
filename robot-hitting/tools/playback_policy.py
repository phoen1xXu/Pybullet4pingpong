#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""回放发布器(物理侧): 加载已训练 PPO 权重, DIRECT 模式 rollout,
每步把机器人各 link 与球的**世界位姿**写入共享内存(state_publisher),
Open3D 查看器(viewer_shared_memory.py)订阅后弹窗渲染。与训练零耦合。

用法:
    # 终端 A(物理侧): 播放已训练策略, 实时速率
    python tools/playback_policy.py --ckpt runs/googlev1_ppo_40hz_20260820_223157_round4/ppo.zip
    # 终端 B(渲染侧): tools/viewer_shared_memory.py

参数:
    --ckpt        权重 zip(sb3 PPO), 默认用上面 round4 的最终产物
    --dist        发球档(env 的 dist, 默认 fixed_reachable 单一可达到发球)
    --episodes    回放集数(默认 5)
    --seed        基础随机种子, 每集 +ep(固定复现)
    --slow        回放速率: 1.0=实时(40Hz 决策步), 0=全速(不 sleep)
    --no-publish  不写共享内存, 纯回放统计(验证发布零侵入)
"""
import argparse
import os
import sys
import time

import numpy as np

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

_SRC = os.path.abspath(os.path.join(_DIR, '..'))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

_DFLT_CKPT = os.path.join(
    _SRC, 'runs', 'googlev1_ppo_40hz_20260820_223157_round4', 'ppo.zip')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=_DFLT_CKPT)
    ap.add_argument('--dist', default='fixed_reachable')
    ap.add_argument('--episodes', type=int, default=5)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--slow', type=float, default=1.0)
    ap.add_argument('--no-publish', action='store_true')
    ap.add_argument('--shm-name', default='pp_viewer_state')
    args = ap.parse_args()

    ckpt = args.ckpt
    if not os.path.exists(ckpt):
        sys.exit(f'找不到权重: {ckpt!r}')

    from stable_baselines3 import PPO
    from src.v2.env import GoogleV1Env

    env = GoogleV1Env(render=False, with_robot=True, latency=False,
                      randomize=False, dist=args.dist)

    writer = None
    if not args.no_publish:
        from state_publisher import SharedStateWriter
        n_links = env.pb.getNumJoints(env.robot_id, physicsClientId=env.cid) + 1
        writer = SharedStateWriter(name=args.shm_name, n_links=n_links)
        print(f'[playback] 发布 {n_links} links -> 共享内存 {args.shm_name} '
              f'(Ctrl+C 退出清理)', flush=True)
    else:
        print('[playback] --no-publish: 纯回放统计', flush=True)

    print(f'[playback] ckpt={ckpt}\n         dist={args.dist} episodes={args.episodes} '
          f'seed={args.seed} slow={args.slow}x', flush=True)
    try:
        model = PPO.load(ckpt)
        for ep in range(1, args.episodes + 1):
            run_episode(env, model, writer, base_seed=args.seed + ep, slow=args.slow)
    finally:
        if writer is not None:
            writer.unlink()
            print('\n[playback] 共享内存已清理, 退出', flush=True)
        env.close()


def run_episode(env, model, writer, base_seed=0, slow=1.0):
    """回放一集并发布。事件得分取终步 info['event_reward'](RSS2023 评估口径 0-2.0)。"""
    obs, _ = env.reset(seed=base_seed)
    ep_r, step = 0.0, 0
    t0 = time.monotonic()
    done = trunc = False
    fps = 0.0
    while not done and not trunc:
        a, _ = model.predict(obs, deterministic=True)
        obs, r, done, trunc, info = env.step(a)
        ep_r += r
        step += 1
        if writer is not None:
            publish_frame(writer, env, step)
        if slow > 0:
            time.sleep(env.dt_step / slow)
        if step % 20 == 0 or done:
            now = time.monotonic()
            fps = 0.8 * fps + 0.2 * (20.0 / max(1e-9, now - t0))
            t0 = now
        sys.stdout.write(
            f'\rep {base_seed:d} step {step:d} r {ep_r:+.3f} fps {fps:4.1f}  ')
        sys.stdout.flush()
    ev = info.get('event_reward', 0.0)
    outcome = info.get('outcome', '?')
    print(f'\n=== ep{base_seed} event_score={ev:.2f}/2.0 r={ep_r:+.3f} '
          f'steps={step} outcome={outcome} ===', flush=True)


def publish_frame(writer, env, step):
    """采集当前世界位姿写入共享内存: [0]=base, [i>=1]=关节 i-1 的 link 原点帧。"""
    pb, cid = env.pb, env.cid
    robot = env.robot_id
    n = env.pb.getNumJoints(robot, physicsClientId=cid)
    # getLinkState: [4]=worldLinkFramePosition, [5]=worldLinkFrameOrientation(link 原点帧)
    for i in range(n + 1):
        if i == 0:
            pos, quat = pb.getBasePositionAndOrientation(robot, physicsClientId=cid)
        else:
            st = pb.getLinkState(robot, i - 1, physicsClientId=cid)
            pos, quat = st[4], st[5]
        writer.write_link(i, pos, quat)
    if env.ball_id is not None:
        pos, quat = pb.getBasePositionAndOrientation(env.ball_id, physicsClientId=cid)
        writer.write_ball(pos, quat)
    writer.bump(step)


if __name__ == '__main__':
    main()