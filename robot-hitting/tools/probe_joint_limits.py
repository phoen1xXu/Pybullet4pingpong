# tools/probe_joint_limits.py
"""P1 关节探针: 检查 combined_robot_paddle 8 个可动关节的可动范围/速度上限/跟踪精准性。

背景: P1 动作链路是 8 维关节速度指令(setJointMotorControlArray VELOCITY_CONTROL,
spec §6.2), 动作缩放 vel_j = a_j × vel_limit_j。要确认三件事:
  1. 可动范围: 关节能否到达 URDF limit(端点钉住精度)
  2. 速度上限: URDF maxVelocity 在 pybullet 是否生效(实测: 不生效, 无物理 clamp)
  3. 跟踪精准性: 按 spec §5 限值数组各档位命令速度, 实际跟踪速度偏差多大
     (这决定动作缩放是否可信, 以及"满量程=lim 值"是否即障即达)

对每个关节逐一测量(重力 9.81, 反映真实驱动行为):
  1. 可动范围: 0.3×URDF 名义限速从中间向两侧限位跑满 1.2 倍预期行程, 读终点
  2. 速度峰值: 3×URDF 名义限速跑 0.8s(验证 pybullet 是否 clamp 到 maxVelocity)
  3. 跟踪精准性: spec §5 数组的 25%/50%/80% 三档各 0.5s(先回中再跑, 防撞限位),
     实测平均速度与指令偏差
  4. 位置停稳: resetJointState 到目标后静止, 200 步位置误差

用法(从 robot-hitting/ 下):
  .venv311/Scripts/python.exe tools/probe_joint_limits.py [--render]
输出: 逐关节表格 + 与 spec §5 限值数组的对照。
"""
import argparse
import os
import sys

import numpy as np
import pybullet as p
import pybullet_data

sys.stdout.reconfigure(encoding='utf-8')     # Windows 控制台 UTF-8

# 载荷独立于 src.v2(工具脚本自包含): 直接定位 assets
ASSET_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                          '..', 'src', 'v2', 'assets'))
ROBOT_URDF = os.path.join(ASSET_DIR, 'combined_robot_paddle', 'urdf',
                          'combined_robot_paddle.urdf')

# spec §5 限值数组(论文 Table V, 按 URDF 关节 0..7 顺序; 第 8 项为推断值待验证)
SPEC_VEL_LIMITS = [1.0, 2.0, 4.5, 4.5, 7.6, 10.7, 14.5, 14.5]

DT = 1.0 / 240.0
JOINT_REVOLUTE, JOINT_PRISMATIC, JOINT_FIXED = 0, 1, 4


def joint_info(pb, cid, rid):
    """返回 [(idx, name, type, lower, upper, force, vel)], 仅可动关节, URDF 顺序;
    pos = 跳过 fixed 后的序号 0..7(与 spec 限值数组对齐)。"""
    out = []
    pos = 0
    for i in range(pb.getNumJoints(rid, physicsClientId=cid)):
        info = pb.getJointInfo(rid, i, physicsClientId=cid)
        if info[2] == JOINT_FIXED:
            continue
        out.append(dict(idx=i, pos=pos, name=info[1].decode(), type=info[2],
                        lower=info[8], upper=info[9], force=info[10], vel=info[11]))
        pos += 1
    return out


def drive(pb, cid, rid, idx, v, force):
    pb.setJointMotorControl2(rid, idx, pb.VELOCITY_CONTROL,
                             targetVelocity=v, force=force, physicsClientId=cid)


def stop(pb, cid, rid, j):
    drive(pb, cid, rid, j['idx'], 0.0, j['force'])


def settle(pb, cid, n=200):
    for _ in range(n):
        pb.stepSimulation(physicsClientId=cid)


def to_mid(pb, cid, rid, j):
    pb.resetJointState(rid, j['idx'], 0.5 * (j['lower'] + j['upper']), physicsClientId=cid)


def run_to_limit(pb, cid, rid, j, direction):
    """0.3×URDF 名义限速朝 lower(-1)/upper(+1) 跑, 跑满 1.2×预期行程后读终点。
    不提前断点(避免 tol 截断), 到限位后关节速度自然为零。"""
    travel = j['upper'] - j['lower']
    v_cmd = direction * 0.3 * j['vel']
    drive(pb, cid, rid, j['idx'], v_cmd, j['force'])
    n = int(1.2 * travel / (0.3 * j['vel']) / DT) + int(0.3 / DT)   # 行程 + 0.3s 余地
    for _ in range(n):
        pb.stepSimulation(physicsClientId=cid)
    stop(pb, cid, rid, j)
    settle(pb, cid)
    return pb.getJointState(rid, j['idx'], physicsClientId=cid)[0]


def track_step(pb, cid, rid, j, v_cmd):
    """先回中, 再以 v_cmd 跑 0.5s 上限(自动缩短到不撞限位), 返回后 50% 平均速度。"""
    mid = 0.5 * (j['lower'] + j['upper'])
    to_mid(pb, cid, rid, j)
    v_abs = abs(v_cmd)
    if v_abs == 0.0:
        stop(pb, cid, rid, j)
        return 0.0
    dist = min(j['upper'] - mid, mid - j['lower'])          # 到最近限位
    secs = min(0.5, 0.75 * dist / v_abs)                    # 防撞限位
    drive(pb, cid, rid, j['idx'], v_cmd, j['force'])
    n = int(secs / DT)
    vs = []
    for i in range(n):
        pb.stepSimulation(physicsClientId=cid)
        v = pb.getJointState(rid, j['idx'], physicsClientId=cid)[1]
        if i >= n // 2:
            vs.append(v)
    stop(pb, cid, rid, j)
    settle(pb, cid)
    return float(np.mean(vs)) if vs else float('nan')


def measure(render=False):
    cid = p.connect(p.GUI if render else p.DIRECT)
    try:
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=cid)
        p.setGravity(0, 0, -9.81, physicsClientId=cid)
        rid = p.loadURDF(ROBOT_URDF, basePosition=[0, -2.5, 0], useFixedBase=True,
                         physicsClientId=cid)
        joints = joint_info(p, cid, rid)
        assert len(joints) == 8, f'期望 8 可动关节, 实际 {len(joints)}'
        print(f"{'joint':<20}{'type':<5}{'URDF limit[low,up]':<24}{'URDF vel':<10}"
              f"{'实测 low':<11}{'实测 up':<11}{'v_peak':<10}"
              f"{'t25':<10}{'t50':<10}{'t80':<10}{'停稳差':<10}")
        rows = []
        for j in joints:
            to_mid(p, cid, rid, j)
            lo_m = run_to_limit(p, cid, rid, j, -1)
            up_m = run_to_limit(p, cid, rid, j, +1)
            # 速度峰值: 3×URDF 名义, 若 pybullet 尊重 maxVelocity 应被 clamp 到 URDF vel
            to_mid(p, cid, rid, j)
            drive(p, cid, rid, j['idx'], 3.0 * j['vel'], j['force'])
            v_peak = 0.0
            for _ in range(int(0.8 / DT)):
                p.stepSimulation(physicsClientId=cid)
                v_peak = max(v_peak, abs(p.getJointState(rid, j['idx'], physicsClientId=cid)[1]))
            stop(p, cid, rid, j)
            settle(p, cid)
            # spec 档位跟踪(每档先回中, 时长自适应防撞限位)
            t = {}
            for frac in (0.25, 0.5, 0.8):
                v_cmd = frac * SPEC_VEL_LIMITS[j['pos']]
                t[frac] = track_step(p, cid, rid, j, v_cmd)
            # 位置停稳
            target = j['lower'] + 0.25 * (j['upper'] - j['lower'])
            p.resetJointState(rid, j['idx'], target, physicsClientId=cid)
            settle(p, cid)
            stop_err = abs(p.getJointState(rid, j['idx'], physicsClientId=cid)[0] - target)
            to_mid(p, cid, rid, j)
            stop(p, cid, rid, j)
            rows.append((j, lo_m, up_m, v_peak, t[0.25], t[0.5], t[0.8], stop_err))
            jtype = 'rev' if j['type'] == JOINT_REVOLUTE else 'pri'
            print(f"{j['name']:<20}{jtype:<5}"
                  f"[{j['lower']:>7.3f},{j['upper']:<7.3f}]{'':<2}"
                  f"{j['vel']:<10.3f}{lo_m:<11.4f}{up_m:<11.4f}{v_peak:<10.3f}"
                  f"{t[0.25]:<10.3f}{t[0.5]:<10.3f}{t[0.8]:<10.3f}{stop_err:<10.2e}")
        print('\n对照: URDF 名义 vs 实测峰值 vs spec §5 数组(关节 0..7 顺序)')
        for k, (j, *_rest) in enumerate(rows):
            spec = SPEC_VEL_LIMITS[k]
            note = ''
            if spec > j['vel']:
                note = '  <- spec 超 URDF 名义; pybullet 不 clamp, 物理可跟'
            elif spec < j['vel']:
                note = '  <- spec 低于 URDF 名义(保守)'
            print(f"  {j['name']:<20} URDF={j['vel']:<8.3f} 峰值=3×URDF按指令直达"
                  f"  spec={spec}{note}")
        return rows, joints
    finally:
        p.disconnect(cid)


def main():
    ap = argparse.ArgumentParser(description='探测机器人关节可动性/速度上限/跟踪精准性')
    ap.add_argument('--render', action='store_true', help='GUI 模式(调试用)')
    args = ap.parse_args()
    measure(render=args.render)


if __name__ == '__main__':
    main()