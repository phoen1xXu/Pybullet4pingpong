# -*- coding: utf-8 -*-
"""发球采样轨迹可视化窗口(多进程加速): 主进程建 GUI 窗口+轨迹球链,
N 个 worker 进程并行积分各段轨迹, 回传球位置数组渲染。

加速来源: 24 条轨迹每条 ~600 物理步(0.55s × 240Hz 内 stepSimulation), 单进程
串行 24 条需 ~30s; 多进程 worker 只做 pybullet DIRECT 积分(无 GUI), 并行后
~2-4s。主进程只做可视化(球链渲染), 不受 worker 影响。

用法(从 robot-hitting/ 下):
  .venv311/Scripts/python.exe tools/view_serve_traj_mp.py --n 24 --workers 8
  # 可选: --seed 7  --no-bounce

操作: 鼠标左键拖 = 旋转视角, 滚轮 = 缩放, 右键拖 = 平移。
调整好视角后用系统截图(Win+Shift+S)截取 pybullet 窗口。
"""
import os
import sys
import time
import argparse
import multiprocessing as mp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

ap = argparse.ArgumentParser()
ap.add_argument('--n', type=int, default=24, help='轨迹条数')
ap.add_argument('--workers', type=int, default=8, help='worker 进程数(并行积分)')
ap.add_argument('--seed', type=int, default=7, help='采样随机种子')
ap.add_argument('--no-bounce', action='store_true', help='只画到首触台面')
ap.add_argument('--headless', action='store_true',
                help='无窗口模式: 只打印积分耗时(用于测试, 不弹 GUI)')
args = ap.parse_args()


# ================= worker 进程: 积分一条发球轨迹 =================
def integrate_traj(worker_id, seed, n_traj, paddle_y, no_bounce, result_q):
    """子进程: 创建自己的 DIRECT pybullet 实例, 积分 n_traj 条轨迹, 回传位置数组。
    轨迹切段: 按 seed 派生各条采样, 保证多进程与单进程结果一致。
    """
    import numpy as np
    import pybullet as p
    from src.v2.env import GoogleV1Env
    from src.v2.ball import sample_serve, step_aero, TABLE_TOP_Z

    env = GoogleV1Env(render=False, with_robot=True, dist='baseline',
                      shape='uniform', latency=False, randomize=False)
    cid = env.cid
    dt = env.physics_dt
    # ⚠ 必须先 reset: domain.apply() 只在 reset 里调用, 台面 restitution 落 1.0
    env.reset(seed=seed)

    # 每条轨迹独立派生种子: env.reset 内部 np.random.seed(seed), 若所有 worker
    # 用同一 seed 会采样完全相同轨迹; 按 (worker_id, i) 派生保证各条唯一且确定
    try:
        for i in range(n_traj):
            np.random.seed(seed * 1000 + worker_id * 100 + i)
            # 拒绝采样(env.reset 同口径): 只保留"过网 + 首触本侧台"的有效发球。
            # 直接 sample_serve 可能采到没过网的坏球(vel_z 低 → 落发球机侧,
            # 贴台滑行不弹跳 → 3s 满帧 3000 点, 图里多条贴地乱线)。
            for _ in range(10):
                start, vel = sample_serve(env._dist, shape='uniform')
                if env._serve_is_valid(start, vel):
                    break
            bid = env._spawn_ball(start, vel)
            pts = []
            prev_z = None
            bounced = False
            for _ in range(int(3.0 / dt)):
                step_aero(p, [bid], cid=cid)
                p.stepSimulation(physicsClientId=cid)
                pos, _ = p.getBasePositionAndOrientation(bid, physicsClientId=cid)
                z = float(pos[2])
                pts.append(np.asarray(pos, dtype=float))
                if not bounced:
                    if prev_z is not None and prev_z > TABLE_TOP_Z and z <= TABLE_TOP_Z:
                        bounced = True              # 首触 → 弹跳开始
                else:
                    if no_bounce:
                        break
                    if prev_z is not None and z < prev_z and z > TABLE_TOP_Z:
                        break                       # 弹跳峰顶
                    if z < TABLE_TOP_Z - 0.1:
                        break                       # 掉出台面(异常兜底)
                if pos[1] <= paddle_y:
                    break                           # 到达拍面 y → 截断
                prev_z = z
            p.removeBody(bid, physicsClientId=cid)
            result_q.put(np.array(pts))
    except Exception as e:
        print(f'[worker {worker_id}] 积分出错: {e}', flush=True)
    # 显式断开 pybullet, 避免子进程解释器退出时被 pybullet 线程清理阻塞
    try:
        p.disconnect(physicsClientId=cid)
    except Exception:
        pass
    result_q.put(None)   # 结束哨兵


# ================= 主进程 =================
if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)

    # 主进程: 建 GUI 窗口 + 读拍面位置
    import numpy as np
    import pybullet as p
    from src.v2.env import GoogleV1Env

    env = GoogleV1Env(render=not args.headless, with_robot=True, dist='baseline',
                      shape='uniform', latency=False, randomize=False)
    cid = env.cid
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=cid)
    p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1, physicsClientId=cid)
    dt = env.physics_dt
    env.reset(seed=args.seed)

    ls = p.getLinkState(env.robot_id, env._paddle_link_idx, physicsClientId=cid)
    paddle_y = float(ls[0][1])
    print(f'拍面位置 y={paddle_y:.3f}  (轨迹飞到拍面 y 即截断)')

    # 分发任务: 把 args.n 条轨迹切成 workers 份
    n_per = args.n // args.workers
    remainder = args.n % args.workers
    chunks = []
    idx = 0
    for w in range(args.workers):
        cnt = n_per + (1 if w < remainder else 0)
        chunks.append((w, cnt))
        idx += cnt

    result_q = mp.Queue()
    procs = []
    t0 = time.time()
    for w, cnt in chunks:
        if cnt <= 0:
            continue
        procs.append(mp.Process(target=integrate_traj,
                                args=(w, args.seed, cnt, paddle_y,
                                      args.no_bounce, result_q)))
    for pr in procs:
        pr.start()
    print(f'启动 {len(procs)} 个 worker, 共 {args.n} 条轨迹...')

    # 主进程: 收轨迹 → 渲染球链。
    # 注意: 每个 worker 发完自己的数据后 put 一个 None 哨兵, 须等**所有** worker
    # 都发过哨兵(或收满 args.n)才结束——收第一个 None 就 break 会丢其他 worker
    # 的数据(w0 先完成 → 队列里 [w0数据..., None, w1数据...] → 收到 None 即断)。
    received = 0
    sentinels = 0
    num_workers = len(procs)
    trajs = []
    deadline = time.time() + 120
    while received < args.n and sentinels < num_workers:
        if time.time() > deadline:
            print(f'超时: 只收到 {received}/{args.n} 条轨迹, 检查 worker 是否报错')
            break
        try:
            data = result_q.get(timeout=5)
        except Exception:
            continue
        if data is None:
            sentinels += 1
        else:
            trajs.append(data)
            received += 1
    for pr in procs:
        pr.join(timeout=10)

    t1 = time.time()
    print(f'积分完成: {received} 条轨迹, 耗时 {t1 - t0:.1f}s '
          f'(点数 {[len(t) for t in trajs[:4]]} ...)')

    # 渲染轨迹(线链): addUserDebugLine 一次调用画一段, 不创建 body —
    # 比逐球 createMultiBody(8600 次 body 注册)快一个数量级, 且视觉是
    # 连续光滑线(球链是离散点)。GUI 模式下线条带阴影, 效果更好。
    t_draw0 = time.time()
    n_lines = 0
    for traj in trajs:
        for i in range(0, len(traj) - 2, 2):     # 隔 1 点(≈2ms)画一段, 足够光滑
            p.addUserDebugLine(traj[i], traj[i + 2],
                               lineColorRGB=[0.95, 0.45, 0.10],
                               lineWidth=3, physicsClientId=cid)
            n_lines += 1
    print(f'已渲染 {n_lines} 条线段, 绘制耗时 {time.time() - t_draw0:.1f}s')

    if args.headless:
        print('headless 模式: 不弹窗口, 退出')
        env._close() if hasattr(env, '_close') else None
        sys.exit(0)

    # 初始视角 + 主循环
    p.resetDebugVisualizerCamera(cameraDistance=4.2, cameraYaw=-35, cameraPitch=-20,
                                 cameraTargetPosition=[0.0, 0.0, 0.7],
                                 physicsClientId=cid)
    print('=' * 50)
    print(' 鼠标左键拖 = 旋转视角   滚轮 = 缩放   右键拖 = 平移')
    print(' 调整好视角后用系统截图(Win+Shift+S)截取 pybullet 窗口')
    print(' 关闭窗口 = 退出')
    print('=' * 50)

    while p.isConnected():
        p.stepSimulation(physicsClientId=cid)
        time.sleep(0.03)

    print('窗口已关闭, 退出')
