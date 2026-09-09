"""报告三 E4: 环境级行为实验(§6.2/§7.4), 2026-08-27。

(a) 冒烟三组 × 40 集(seed 0..39, with_robot=True, 发球 baseline):
    - 被动静止(INIT 位姿, 零动作): 触球率(复现仓库 18% 记录)/步数/结局;
    - 被动静止(全零位姿): 触球率(记录 0% — 可达域外对照组);
    - 随机策略(INIT, a~U(-1,1)^8): 步数分布/结局分布/触球率(SPEC 记录 ~45 步)。
(b) 域随机化弹跳前后对照: 同一固定发球, 世界A=URDF 原值(无任何动力学覆盖,
    球 3.31g/rest 0 语义), 世界C=论文调优(球/台 rest 0.9, [1]附录J表VIII),
    世界B=现行(球 2.7g+rest 1.0+台 rest 1.0+风阻),
    各自首次触台后球心 z 峰值(相对台面)——复现仓库"0.02→0.58 m"记录。
(c) 延迟读回: env(latency=True, 无机器人, 固定 seed)跑 30 步, 实测观测读回
    延迟 δ* = argmin|obs(t) − 真值(t−δ)| 与采样 τ_ball 对账。
(d) 同 seed 同结果: 单 env seed=7 连续两次整回合, 逐步奖励/事件/结局完全一致。
输出: data/q3/env_behavior.npz。
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import pybullet as p
from src.v2.ball import BALL_DYNAMICS, step_aero
from src.v2.env import GoogleV1Env, CONFIG_DIR

OUT = os.path.join(ROOT, 'data', 'q3')
os.makedirs(OUT, exist_ok=True)
DT = 1.0 / 1000.0
N_EP = 40
BALL_URDF = os.path.join(ROOT, 'src/v2/assets/ball/urdf/ball.urdf')
TABLE_URDF = os.path.join(ROOT, 'src/v2/assets/table/pingpong_table5.urdf')
TABLE_FIXED = dict(restitution=1.0, lateralFriction=0.1, rollingFriction=0.1,
                   spinningFriction=0.1)
SERVE = dict(start=np.array([0.355, 1.705, 0.58]),
             vel=np.array([0.0, -6.86, 0.11]))


def run_episode(env, seed, policy):
    """policy: 'zero' | 'rand' | callable(k) → action。返回 dict 统计。"""
    env.reset(seed=seed)
    steps, outcomes = 0, []
    touch, events_all = False, []
    rng = np.random.default_rng(seed)
    for k in range(env.max_episode_steps):
        a = (np.zeros(8) if policy == 'zero'
             else rng.uniform(-1.0, 1.0, 8) if policy == 'rand'
             else policy(k))
        obs, r, done, _, info = env.step(a)
        steps += 1
        ev = info.get('events') or []
        events_all += ev
        if 'PADDLE_ARM' in ev:
            touch = True
        if done:
            outcomes.append(info.get('outcome'))
            break
    return dict(steps=steps, outcome=outcomes[0] if outcomes else None,
                touch=touch, events=events_all)


def smoke():
    rec = {}
    env = GoogleV1Env(render=False, with_robot=True, latency=False,
                      randomize=True)
    for tag, policy, pose in [('init_zero', 'zero', None),
                              ('zeropose_zero', 'zero', np.zeros(8)),
                              ('init_rand', 'rand', None)]:
        if pose is not None:
            env._initial_joint_pos = np.asarray(pose, dtype=float)
        st, tc, oc = [], 0, {}
        for seed in range(N_EP):
            r = run_episode(env, seed, policy)
            st.append(r['steps'])
            tc += int(r['touch'])
            oc[r['outcome']] = oc.get(r['outcome'], 0) + 1
        st = np.array(st)
        rec[tag] = dict(steps=st, touch=tc, outcomes=oc)
        print('(a) %-16s steps mean=%.1f med=%.0f  touch=%d/%d  outcome=%s' %
              (tag, st.mean(), np.median(st), tc, N_EP, oc))
    env.close()
    return rec


def bounce_peak():
    cid = p.connect(p.DIRECT)
    p.setTimeStep(DT, physicsClientId=cid)
    p.setGravity(0, 0, -9.81, physicsClientId=cid)
    table = p.loadURDF(TABLE_URDF, basePosition=[0, 0, 0], useFixedBase=True,
                       physicsClientId=cid)
    peaks = {}
    # paper_tuned = 论文调优基线([1] 附录 J 表 VIII Tuned 列): 球/台恢复系数 0.9
    # (拍面 0.7 不参与首弹), 其余动力学与现行一致, 用于 §4.2 取值论证的对照世界
    for tag, ball_dyn, table_fixed, rest in [
            ('urdf_default', False, False, None),
            ('paper_tuned', True, True, 0.9),
            ('current', True, True, 1.0)]:
        tn = {p.getJointInfo(table, i)[12].decode(): i
              for i in range(p.getNumJoints(table))}
        tlinks = {i for nm, i in tn.items() if nm.startswith('table_link')}
        if table_fixed:
            for ln in tlinks:
                p.changeDynamics(table, ln, **{**TABLE_FIXED, 'restitution': rest},
                                 physicsClientId=cid)
        bid = p.loadURDF(BALL_URDF,
                         basePosition=[SERVE['start'][0], SERVE['start'][1],
                                       0.76 + SERVE['start'][2]],
                         physicsClientId=cid)
        p.resetBaseVelocity(bid, SERVE['vel'].tolist(), [0, 0, 0],
                            physicsClientId=cid)
        if ball_dyn:
            p.changeDynamics(bid, -1, **{**BALL_DYNAMICS, 'restitution': rest},
                             physicsClientId=cid)
            p.changeDynamics(bid, -1, ccdSweptSphereRadius=0.02,
                             physicsClientId=cid)
        zmax, hit = 0.0, False
        for k in range(int(2.0 / DT)):
            step_aero(p, [bid], cid=cid)
            p.stepSimulation(physicsClientId=cid)
            z = p.getBasePositionAndOrientation(bid, physicsClientId=cid)[0][2]
            cs = [c for c in p.getContactPoints(bid, table, physicsClientId=cid)
                  if c[2] in tlinks]
            if cs:
                hit = True
            elif hit:
                zmax = max(zmax, z - 0.76)
        p.removeBody(bid, physicsClientId=cid)
        peaks[tag] = zmax
        print('(b) %-14s first-bounce z peak above table = %.3f m' % (tag, zmax))
    p.disconnect(cid)
    return peaks


def delay_readback():
    env = GoogleV1Env(render=False, with_robot=False, latency=True)
    env.reset(seed=20260827)
    tau = dict(env.latency_delay.tau)
    truth, obs_tr, sim_ts = [], [], []
    for k in range(30):
        obs, *_, = env.step()
        t = env.sim_t
        # 真值: 从延迟历史取最新帧的"原值"(push_frame 存的就是真值)
        ball6 = env.latency_delay._obs_hist[-1][1]
        truth.append((t, ball6.copy()))
        # 观测 176 → 最新帧 ball 部分(第 7 帧, 8×22 布局)
        frame = obs[7 * 22: 7 * 22 + 6]
        obs_tr.append((t, frame.copy()))
        sim_ts.append(t)
    env.close()
    ts = [t for t, _ in truth]
    y = np.array([v for _, v in truth])
    # 对每步 obs 帧找 δ* ∈ [0, 90ms] 使 |obs − 真值(t−δ)| 最小(线性插值)
    dts = np.arange(0.0, 0.091, 0.005)
    ds = []
    for t, f in obs_tr:
        ds_ = []
        for d in dts:
            tq = t - d
            k = int(np.searchsorted(ts, tq)) - 1
            k = max(0, min(k, len(ts) - 2))
            a = (tq - ts[k]) / (ts[k + 1] - ts[k] + 1e-12)
            yi = (1 - a) * y[k] + a * y[k + 1]
            ds_.append(np.linalg.norm(f - yi[:6]))
        ds.append(dts[int(np.argmin(ds_))])
    ds = np.array(ds)
    print('(c) tau_ball=%.3f s  measured read-back delta=%.3f s (n=%d)'
          % (tau['ball'], np.median(ds), len(ds)))
    return dict(tau=tau, delta=np.median(ds), n=len(ds))


def repeatability():
    env = GoogleV1Env(render=False, with_robot=True, latency=False)
    runs = []
    for _ in range(2):
        env.reset(seed=7)
        rs, evs, done_info = [], [], None
        for k in range(env.max_episode_steps):
            _, r, done, _, info = env.step()      # 零动作
            rs.append(r)
            evs += info.get('events') or []
            if done:
                done_info = info.get('outcome')
                break
        runs.append((np.array(rs), evs, done_info))
    eq = (len(runs[0][0]) == len(runs[1][0]) and
          np.array_equal(runs[0][0], runs[1][0]) and
          runs[0][1] == runs[1][1] and runs[0][2] == runs[1][2])
    print('(d) same-seed identical = %s  (steps=%d, outcome=%s, rewards max|d|=%.6f)'
          % (eq, len(runs[0][0]), runs[0][2],
             np.max(np.abs(runs[0][0] - runs[1][0])) if len(runs[0][0]) == len(runs[1][0]) else -1))
    env.close()
    return dict(identical=eq, n_steps=len(runs[0][0]), outcome=runs[0][2])


if __name__ == '__main__':
    rec = smoke()
    peaks = bounce_peak()
    dl = delay_readback()
    rp = repeatability()
    np.savez(os.path.join(OUT, 'env_behavior.npz'),
             smoke={k: (v['steps'], v['touch'], v['outcomes']) for k, v in rec.items()},
             peaks=peaks, delay=dl, repeat=rp)
    print('saved', os.path.join(OUT, 'env_behavior.npz'))
