# tools/probe_joint_mobility.py — 自碰撞开启下机械臂关节可动性 + 默认姿态误触发检测
"""探查(在 src/v2 自碰撞检测开启的前提下, DIRECT 模式无 GUI):

  1. 逐关节可动性 + 找"自碰撞卡关区": 对每个关节直接下发 VELOCITY_CONTROL
     (绕过 env 控制层/软限位), 以 0.9×限速分别朝正/负硬限位一路长程扫描,
     记录首个机器人-机器人非相邻自碰撞触发的**位姿位置**(卡关区入口),
     以及是否在到达硬限位前就被自碰撞/限位顶住(stall), 测量真实可达行程。
  2. 默认姿态误触发: 在 initial_joint_pos 下(理论无自碰撞)静态 + 零动作子步复查,
     确认 env._robot_collision() 不误报。

输出: 裸数值数组(见用户终端偏好)。
"""
import os
import sys

import numpy as np

_SRC = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from src.v2.env import GoogleV1Env

N_JOINTS = 8
DT = 1.0 / 1000.0            # 物理子步 1ms
HIGH_VEL = 0.9               # 长程扫描指令速度 = 0.9 × 关节限速


def robot_self_contact_fire(env):
    """env 视角是否判定自碰撞触发(含台面)。返回 (机器人-机器人非相邻接触数, 机器人-台面数)。"""
    p = env.pb
    rr = 0
    for c in p.getContactPoints(env.robot_id, env.robot_id, physicsClientId=env.cid):
        if frozenset((c[3], c[4])) not in env._adjacent:
            rr += 1
    rt = len(p.getContactPoints(env.robot_id, env.table_id, physicsClientId=env.cid))
    return rr, rt


def clear_motors(env):
    p = env.pb
    p.setJointMotorControlArray(env.robot_id, env._joint_idx, p.VELOCITY_CONTROL,
                                targetVelocities=[0.0] * N_JOINTS,
                                forces=[1e4] * N_JOINTS, physicsClientId=env.cid)
    for _ in range(3):
        p.stepSimulation(physicsClientId=env.cid)


def sweep_full(env, j, sign):
    """单关节向 sign 方向长程扫描, 返回 (可达终点pos, 首个自碰pos或None, 是否撞硬限位/自碰 stall)。

    驱动至 0.9×限速, 一直跑到: 到达硬限位 / 出现自碰撞卡住(速度≈0且被非相邻接触顶住) / 探测上限。
    """
    p = env.pb
    jid = env._joint_idx[j]
    clear_motors(env)
    start = p.getJointState(env.robot_id, jid, physicsClientId=env.cid)[0]
    vel_cmd = sign * HIGH_VEL * env._vel_limits[j]
    p.setJointMotorControlArray(env.robot_id, [jid], p.VELOCITY_CONTROL,
                                targetVelocities=[vel_cmd], forces=[1e4],
                                physicsClientId=env.cid)
    lo, hi = env._joint_ranges[j]
    limit = hi if sign > 0 else lo
    first_collide = None
    stall_at = None
    still = 0
    last_pos = start
    max_steps = 40000                       # 4s 物理时间, 足够穿越全部量程
    for _ in range(max_steps):
        p.stepSimulation(physicsClientId=env.cid)
        pos, v = p.getJointState(env.robot_id, jid, physicsClientId=env.cid)[:2]
        last_pos = pos
        # 首个自碰撞触发点
        if first_collide is None:
            rr, _ = robot_self_contact_fire(env)
            if rr > 0:
                first_collide = pos
        # 速度被压到 ≈0(仍被指令) 连续若干步 = 被硬限位或自碰撞顶住(stall)
        if abs(v) < 1e-4:
            still += 1
            if still >= 10:
                stall_at = pos
                break
        else:
            still = 0
    else:
        stall_at = last_pos
    return last_pos, first_collide, stall_at


def main():
    env = GoogleV1Env(render=False, with_robot=True)
    p = env.pb
    try:
        env.reset(seed=0)
        idx = env._joint_idx
        ranges = env._joint_ranges

        print('==#2 默认姿态(initial_joint_pos)自碰撞误触发检测==', flush=True)
        print('  initial_joint_pos:', np.round(env._initial_joint_pos, 3), flush=True)
        rr, rt = robot_self_contact_fire(env)
        print(f'  静态: robot-robot非相邻={rr}  robot-table={rt}  env判碰={env._robot_collision()}', flush=True)
        env.reset(seed=0)
        for _ in range(100):
            p.stepSimulation(physicsClientId=env.cid)
        rr, rt = robot_self_contact_fire(env)
        print(f'  零动作100子步后: robot-robot={rr}  robot-table={rt}  env判碰={env._robot_collision()}', flush=True)

        print('\n==#1 逐关节全量程扫描(找自碰撞卡关区)==', flush=True)
        print('  硬限位范围如下 (越低越受限):', flush=True)
        for j in range(N_JOINTS):
            lo, hi = ranges[j]
            name = env.pb.getJointInfo(env.robot_id, idx[j], physicsClientId=env.cid)[1].decode()
            print(f'  j{j} {name:16s} 硬限位 [{lo:+.2f}, {hi:+.2f}]', flush=True)

        p_rows, n_rows = [], []
        for j in range(N_JOINTS):
            env.reset(seed=0)
            end_p, fc_p, st_p = sweep_full(env, j, +1)
            env.reset(seed=0)
            end_n, fc_n, st_n = sweep_full(env, j, -1)
            p_rows.append((end_p, fc_p, st_p))
            n_rows.append((end_n, fc_n, st_n))

        print('\n==汇总(每关节: 起始->可达终点 | 首个自碰pos(若None=全程无自碰) | 卡住pos)==', flush=True)
        print('关节序:', [f'j{i}' for i in range(N_JOINTS)], flush=True)
        print('正扫可达终点 :', np.round([r[0] for r in p_rows], 3), flush=True)
        print('正扫首个自碰 :', ['None' if r[1] is None else round(r[1], 3) for r in p_rows], flush=True)
        print('正扫卡住pos :', np.round([r[2] for r in p_rows], 3), flush=True)
        print('负扫可达终点 :', np.round([r[0] for r in n_rows], 3), flush=True)
        print('负扫首个自碰 :', ['None' if r[1] is None else round(r[1], 3) for r in n_rows], flush=True)
        print('负扫卡住pos :', np.round([r[2] for r in n_rows], 3), flush=True)

        # ---------- 3. 全位姿空间随机采样: 找多关节组合下的自碰撞配置 ----------
        print('\n==#3 8维位姿空间随机采样(找自碰撞配置)==', flush=True)
        import numpy as _np
        rng = _np.random.default_rng(12345)
        N_SAMPLE = 3000
        margin = 0.05
        n_collide = 0
        collide_examples = []
        env.reset(seed=0)
        for s in range(N_SAMPLE):
            cfg = _np.array([rng.uniform(lo + margin, hi - margin)
                             for lo, hi in ranges], dtype=float)
            for i, jid in enumerate(idx):
                p.resetJointState(env.robot_id, jid, cfg[i], physicsClientId=env.cid)
            # 物理步若干, 让接触稳定注册
            for _ in range(5):
                p.stepSimulation(physicsClientId=env.cid)
            rr, _ = robot_self_contact_fire(env)
            if rr > 0:
                n_collide += 1
                if len(collide_examples) < 5:
                    collide_examples.append(cfg.copy())
        rate = n_collide / N_SAMPLE
        print(f'采样 {N_SAMPLE} 个随机位姿: 自碰撞配置率={rate:.4f} ({n_collide}个)', flush=True)
        print(f'前 {len(collide_examples)} 个自碰撞示例关节值(8维):', flush=True)
        for c in collide_examples:
            print('  ', _np.round(c, 3), flush=True)

        # ---------- 4. 八关节动态挥舞(乱动)探测: 自碰撞率 + 是否有关节卡住 ----------
        print('\n==#4 八关节同时乱动(动态挥舞)探测==', flush=True)
        N_FLAIL_EP = 200
        FLAIL_STEPS = 300         # 每集挥 300ms
        rng2 = _np.random.default_rng(777)
        tot_collide_steps = 0
        tot_steps = 0
        joint_stalls = _np.zeros(N_JOINTS)
        for ep in range(N_FLAIL_EP):
            env.reset(seed=0)
            clear_motors(env)
            for _ in range(FLAIL_STEPS):
                # 随机速度指令(全量程大挥), 只作用于 8 轴本身(velocity control 各轴独立)
                cmd = rng2.uniform(-1.0, 1.0, size=N_JOINTS) * env._vel_limits
                p.setJointMotorControlArray(env.robot_id, idx, p.VELOCITY_CONTROL,
                                            targetVelocities=cmd.tolist(),
                                            forces=[1e4] * N_JOINTS,
                                            physicsClientId=env.cid)
                p.stepSimulation(physicsClientId=env.cid)
                rr, _ = robot_self_contact_fire(env)
                tot_steps += 1
                if rr > 0:
                    tot_collide_steps += 1
                # 关节"卡住": |v|≈0 但指令速度非零(被顶住)
                for i, jid in enumerate(idx):
                    if abs(cmd[i]) > 1e-6 and abs(p.getJointState(env.robot_id, jid,
                                                                  physicsClientId=env.cid)[1]) < 1e-4:
                        joint_stalls[i] += 1
        print(f'动态挥舞: 自碰撞步占比={tot_collide_steps / max(tot_steps,1):.4f} '
              f'({tot_collide_steps}/{tot_steps}步)', flush=True)
        print('各关节被顶住(卡住)步数:', joint_stalls.astype(int), flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    main()
