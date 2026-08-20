# tools/debug_selfcollide_episodes.py — 重复跑集 + 自碰撞可视化诊断(ep_len 塌缩排查)
"""复现训练回合终结的"看戏"工具: GUI 模式下自动重复 N 集, 驱动源为随机策略
(近似 PPO 探索分布, 可调 std), 每帧叠加自碰撞标注(joint_velocity_gui 同款红字/
黄字), 碰撞终局时冻结画面 1.5s 并打印碰撞 link 名与深度——用于直观确认
"挥臂把拍/前臂叠进手臂本体"的失败模式(150 集统计: 26% 在 <=6 步被自碰终结)。

- 环境构造与 PPO 训练一致: latency=True, randomize=True, with_robot=True。
- 动作分布: a ~ N(0, std)^8 截断到 [-1,1] (--std 可调, 默认 1.0 ≈ 训练初始探索)。
- 每集结束打印: `ep=N done@step=k trigger=...`; 碰撞触发的打印新自碰对
  `link名A<->link名B d=+/-深度`, 并可 --freeze 秒冻结画面(默认 1.5)。
- 每帧 \r 刷新 `step/ep | 当前速度数组`(与训练 GUI 同偏好)。
- GUI 每帧碰撞红字(含深度) / 1cm 内接近黄字; 上升沿相机对准首个碰撞中点。

用法(从 robot-hitting/ 下):
  .venv311/Scripts/python.exe tools/debug_selfcollide_episodes.py [--episodes 20]
                                                              [--std 0.8] [--freeze 1.5]
                                                              [--pace 0.025|0]
关窗口/ESC/q 退出。
"""
import argparse
import os
import sys
import time

import numpy as np
import pybullet as p

sys.stdout.reconfigure(encoding='utf-8')

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.v2.env import GoogleV1Env           # noqa: E402

PROX_M = 0.01                                # 接近标注阈值(与 joint_velocity_gui 同口径)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=20)
    ap.add_argument('--std', type=float, default=1.0, help='动作噪声 std(近似 PPO 探索)')
    ap.add_argument('--freeze', type=float, default=1.5, help='碰撞终局冻结秒数')
    ap.add_argument('--pace', type=float, default=0.025,
                    help='每步挂钟秒数(默认 0.025=40Hz 训练节奏; 0=渲染最快)')
    args = ap.parse_args()

    env = GoogleV1Env(render=True, with_robot=True, latency=True, randomize=True)
    pb = env.pb
    cid = env.cid
    link_names = {i: pb.getJointInfo(env.robot_id, i, physicsClientId=cid)[12].decode()
                  for i in range(pb.getNumJoints(env.robot_id, cid))}
    idx = env._joint_idx

    print(f'[dbg] {args.episodes} 集, a~N(0,{args.std})^8, 冻结 {args.freeze}s; 关窗口/ESC/q 退出',
          flush=True)
    pool_lines, pool_texts = [], []
    prev_collide = False
    try:
        for ep in range(args.episodes):
            env.reset(seed=9000 + ep)
            obs = None
            done = False
            coll_notified = False
            for step in range(1, env.max_episode_steps + 1):
                a = np.clip(np.random.normal(0.0, args.std, 8), -1.0, 1.0)
                obs, _r, done, _tr, info = env.step(a)

                # ---- 标注块(同 joint_velocity_gui): 新自碰红字/近距黄字 ----
                detail = env._self_overlap_detail()
                new_detail = [(aa, bb, dd, pa, pb_) for aa, bb, dd, pa, pb_ in detail
                              if frozenset((aa, bb)) not in env._resting_pairs]
                cam = pb.getDebugVisualizerCamera(physicsClientId=cid)
                cam_pos = cam[4]
                entries = []
                focus = None
                for aa, bb, dd, pa, pb_ in new_detail:
                    an = link_names.get(aa, str(aa)); bn = link_names.get(bb, str(bb))
                    mid = ((pa[0] + pb_[0]) / 2, (pa[1] + pb_[1]) / 2, (pa[2] + pb_[2]) / 2)
                    eye = np.asarray(mid) - np.asarray(cam_pos)
                    eye = eye / np.linalg.norm(eye) if np.linalg.norm(eye) > 1e-9 \
                        else np.array([0.0, 0.0, 1.0])
                    label_pos = tuple(float(m + e * 0.07) for m, e in zip(mid, eye))
                    entries.append((f'自碰 {an}↔{bn} d={dd:+.3f}', label_pos, [1, 0, 0],
                                    1.5, pa, pb_, 4.0))
                    if focus is None:
                        focus = mid
                if not new_detail:
                    prox = pb.getClosestPoints(env.robot_id, env.robot_id, PROX_M,
                                               physicsClientId=cid)
                    seen = set()
                    for c in prox:
                        aa, bb, dd = c[3], c[4], c[8]
                        if aa == bb or dd < env._SELF_PEN_TOL:
                            continue
                        pair = frozenset((aa, bb))
                        if (aa in env._MANUAL_EXCLUDE_LINKS or bb in env._MANUAL_EXCLUDE_LINKS
                                or pair in env._adjacent or pair in seen):
                            continue
                        seen.add(pair)
                        an = link_names.get(aa, str(aa)); bn = link_names.get(bb, str(bb))
                        pa, pb_ = c[5], c[6]
                        mid = ((pa[0] + pb_[0]) / 2, (pa[1] + pb_[1]) / 2, (pa[2] + pb_[2]) / 2)
                        eye = np.asarray(mid) - np.asarray(cam_pos)
                        eye = eye / np.linalg.norm(eye) if np.linalg.norm(eye) > 1e-9 \
                            else np.array([0.0, 0.0, 1.0])
                        label_pos = tuple(float(m + e * 0.05) for m, e in zip(mid, eye))
                        entries.append((f'接近 {an}↔{bn} d={dd:+.3f}', label_pos,
                                        [1, 0.9, 0], 1.2, pa, pb_, 2.0))
                while len(pool_lines) < len(entries):
                    pool_lines.append(-1); pool_texts.append(-1)
                for k, (text, pos, color, size, pa, pb_, width) in enumerate(entries):
                    pool_lines[k] = pb.addUserDebugLine(
                        pa, pb_, color, lineWidth=width, physicsClientId=cid,
                        replaceItemUniqueId=pool_lines[k])
                    pool_texts[k] = pb.addUserDebugText(
                        text, pos, color, textSize=size, physicsClientId=cid,
                        replaceItemUniqueId=pool_texts[k])
                for uid in pool_lines[len(entries):]:
                    pb.removeUserDebugItem(uid, physicsClientId=cid)
                for uid in pool_texts[len(entries):]:
                    pb.removeUserDebugItem(uid, physicsClientId=cid)
                del pool_lines[len(entries):]
                del pool_texts[len(entries):]

                collided = bool(new_detail)
                if collided and not prev_collide and not coll_notified:
                    coll_notified = True
                    tags = []
                    for aa, bb, dd, _pa, _pb_ in new_detail:
                        an = link_names.get(aa, str(aa)); bn = link_names.get(bb, str(bb))
                        tags.append(f'{an}<->{bn} d={dd:+.3f}')
                    print(f'\n[碰撞 ep={ep} step={step}] 自碰: ' + ', '.join(tags), flush=True)
                    if focus is not None:
                        cam = pb.getDebugVisualizerCamera(physicsClientId=cid)
                        pb.resetDebugVisualizerCamera(1.0, cam[8], cam[9], focus,
                                                      physicsClientId=cid)
                prev_collide = collided

                cur = np.array([pb.getJointState(env.robot_id, j, physicsClientId=cid)[1]
                                for j in idx], dtype=float)
                print(f'\rep={ep}/{args.episodes-1} step={step:02d} vel=[' +
                      ', '.join(f'{v:+.3f}' for v in cur) + ']', end='', flush=True)

                if done:
                    break
                if args.pace > 0:
                    time.sleep(args.pace)        # 40Hz 节拍接近训练实时感; 0=满速渲染
            # ---- 集尾诊断: 谁终结了回合 ----
            if done:
                ev = info.get('events') or []
                oc = info.get('outcome', '?')
                # 复算即时碰撞状态(结合上一帧新碰集, 区别 collision/状态机)
                print(f'\n[集 {ep}] done@step={step} outcome={oc} events={ev}', flush=True)
                if coll_notified:
                    time.sleep(args.freeze)      # 冻结画面看碰撞姿态
                else:
                    cur = np.array([pb.getJointState(env.robot_id, j, physicsClientId=cid)[1]
                                    for j in idx], dtype=float)
                    print(f'[集 {ep}] 非碰撞终局, 末速=[' +
                          ', '.join(f'{v:+.3f}' for v in cur) + ']', flush=True)

            keys = pb.getKeyboardEvents(physicsClientId=cid)
            if 27 in keys or 113 in keys or 81 in keys:
                break
    finally:
        env.close()


if __name__ == '__main__':
    main()