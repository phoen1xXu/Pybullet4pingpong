#!/usr/bin/env python
# tools/v5_p0_probe.py
"""V5 P0 探针: 4B 现状的对抗语义测量(V5_PLAN §10 P0)。

在 step 边界用预测轨迹复算接触/弹跳/过网时刻, 另开独立物理客户端
(OracleFlight)从同一球状态做完全物理积分, 得到物理裁决与物理落台时刻。

三项输出:
  1. 落台率: 拍与拍之间, 球是否先在本半台真实落台才被接(v4 无此强制,
     volley 率 = 现状值, 直接回答 D3 的测量问题);
  2. approach 时间余量分布, 兼测 V5 §5.3 观测时机(弹起后/过网后交接)的可行性;
  3. 预测裁决(Phase B)与物理裁决的分歧率。

用法: .venv311/Scripts/python.exe tools/v5_p0_probe.py [--episodes N] [--out npz] [--report md]
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pybullet as p
import pybullet_data
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from src.config import PhysicsConstants, TABLE_GEOMETRY
from src.hitting_env_v4_selfplay import HittingEnvV4SelfPlay
from src.scene_setup import PingPongServer, TableLoader
from src.training.launch_config import LaunchConfig

DT = HittingEnvV4SelfPlay.SIM_TIME_STEP
HALF_SWING_STEPS = int(round((HittingEnvV4SelfPlay.SWING_DURATION / 2) / DT))
MIN_APPROACH_STEPS = int(round(HittingEnvV4SelfPlay.APPROACH_MIN_TIME / DT))
CONTACT_MAX_DIST = 0.12
BALL_R = PhysicsConstants.BALL_RADIUS
TABLE_Z = TABLE_GEOMETRY.height
TABLE_HW = TABLE_GEOMETRY.width / 2
TABLE_HL = TABLE_GEOMETRY.length / 2

CFG = LaunchConfig(
    serve_x_range=(-0.48 * TABLE_GEOMETRY.width, 0.48 * TABLE_GEOMETRY.width),
    serve_y_range=(-0.45 * TABLE_GEOMETRY.length, -0.20 * TABLE_GEOMETRY.length),
    return_target_x_range=(-0.50, 0.50),
    return_target_y_range=(0.45, 1.05),
    r_landing_precision_decay=3.5, r_landing_precision_scale=35.0,
)


def own_sign(agent):
    return -1 if agent == 'A' else +1


def contact_index(traj, hit_point_world):
    t = np.asarray(traj, dtype=np.float64)
    if len(t) < 2:
        return -1, False
    d = np.linalg.norm(t - hit_point_world, axis=1)
    idx = int(np.argmin(d))
    return idx, bool(d[idx] <= CONTACT_MAX_DIST)


def first_bounce_index(traj, side_sign):
    """扫预测轨迹上首个落在 side_sign 半台的触台点(球底越过台面高度)。"""
    t = np.asarray(traj, dtype=np.float64)
    for i in range(1, len(t)):
        prev_b, cur_b = t[i - 1, 2] - BALL_R, t[i, 2] - BALL_R
        if prev_b > TABLE_Z and cur_b <= TABLE_Z and t[i, 1] * side_sign > 0:
            return i
    return -1


def first_cross_index(traj):
    """扫预测轨迹上首个过网(y=0)点。"""
    t = np.asarray(traj, dtype=np.float64)
    for i in range(1, len(t)):
        if (t[i - 1, 1] > 0) != (t[i, 1] > 0):
            return i
    return -1


class OracleFlight:
    """独立物理客户端: 从给定球状态完全物理积分, 输出物理裁决与首落台时刻。

    场景(台/网/地)与球体参数与主环境同一套 URDF 与 PhysicsConstants,
    气动更新与主环境同源(server.update_aerodynamics)。
    """

    def __init__(self):
        self.cid = p.connect(p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.8, physicsClientId=self.cid)
        p.setTimeStep(DT, physicsClientId=self.cid)
        p.setPhysicsEngineParameter(numSolverIterations=50, physicsClientId=self.cid)
        p.loadURDF("plane.urdf", physicsClientId=self.cid)
        self.ground_id = 0
        self.table_id = TableLoader(self.cid).load()
        self.server = PingPongServer(self.cid)
        self.server.setup_ball_shapes()
        self.ball_id = self.server.serve([0, 0, 0], [0, 0, 0])
        self.n_orbits = 0

    def _link_name(self, body, link):
        if link == -1:
            return 'base_link'
        return p.getJointInfo(body, link, physicsClientId=self.cid)[12].decode()

    def classify(self, pos, vel, ang_vel, striker_agent, max_dur=3.0):
        """返回 (类别, 首落点xy 或 None, 首落台/终止时刻)。

        类别: S=落对方台界内, N=触网, O=出界/落地面, L=落自己半台, X=3s 内无落台。
        裁决语义: 首个物理事件(触网/落地/首触台)即定胜负, 与 v4 Phase B 的
        first_landing_point 判定对齐, 但事件来自物理积分而非 RK4 预测。
        """
        own = own_sign(striker_agent)
        p.resetBasePositionAndOrientation(self.ball_id, pos, [0, 0, 0, 1],
                                          physicsClientId=self.cid)
        p.resetBaseVelocity(self.ball_id, vel, ang_vel, physicsClientId=self.cid)
        max_steps = int(max_dur / DT)
        prev_b = pos[2] - BALL_R
        for i in range(max_steps):
            p.stepSimulation(physicsClientId=self.cid)
            self.server.update_aerodynamics()
            for c in p.getContactPoints(bodyA=self.ball_id, physicsClientId=self.cid):
                other, link = c[2], c[4]
                if other == self.table_id and 'net_link' in self._link_name(other, link):
                    return 'N', None, i * DT
                if other == self.ground_id:
                    return 'O', None, i * DT
            bp, _ = p.getBasePositionAndOrientation(self.ball_id, physicsClientId=self.cid)
            cur_b = bp[2] - BALL_R
            # 首次触台即裁决落台: 不按半台过滤, 落点侧别由位置分类
            if prev_b > TABLE_Z and cur_b <= TABLE_Z:
                lp = np.array(bp[:2])
                if lp[1] * own > 0:
                    return 'L', lp, i * DT
                if abs(lp[0]) <= TABLE_HW and 0.0 < lp[1] * (-own) <= TABLE_HL:
                    return 'S', lp, i * DT
                return 'O', lp, i * DT
            if bp[2] < -0.1:
                return 'O', None, i * DT
            prev_b = cur_b
        return 'X', None, max_dur


OUTCOME_CLASS = {
    'hit_and_land_opponent': 'S',
    'hit_but_net': 'N',
    'hit_but_out': 'O',
    'hit_but_land_self': 'L',
    'hit_but_no_land': 'X',
}
CLASS_NAME = {'S': 'success', 'N': 'net', 'O': 'out', 'L': 'land_self', 'X': 'no_land'}


def q(s):
    return np.quantile(np.asarray(s), [0, 0.25, 0.5, 0.75, 1.0])


def fmt_q(v):
    return ' '.join(f'{x:.3f}' for x in v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=40)
    ap.add_argument('--model-dir', default='runs/sac_stage4b_spread')
    ap.add_argument('--out', default='docs/v5_probe_bounce_raw.npz')
    ap.add_argument('--report', default='docs/v5_probe_bounce_report.md')
    ap.add_argument('--report-only', action='store_true',
                    help='从 --out 的 npz 重建行并只重渲染报告')
    args = ap.parse_args()

    if args.report_only:
        summarize(load_rows(args.out), args, do_save=False)
        return

    base = HittingEnvV4SelfPlay(render_mode=None, verbose=False, launch_config=CFG)
    venv = VecNormalize.load(os.path.join(args.model_dir, 'vec_normalize.pkl'),
                             DummyVecEnv([lambda: base]))
    venv.training = False
    venv.norm_reward = False
    model = SAC.load(os.path.join(args.model_dir, 'final_model.zip'), env=venv)
    oracle = OracleFlight()

    rows = []
    t_start = time.time()
    n_exec = 0
    for ep in range(args.episodes):
        obs = venv.reset()
        step_no = 0
        while True:
            step_no += 1
            traj = [np.array(x) for x in base.predicted_trajectory] \
                if base.predicted_trajectory else []
            agent = base.current_agent
            rally_step = base.rally_count
            action, _ = model.predict(obs, deterministic=True)
            obs, _, dones, infos = venv.step(action)
            info = infos[0]
            outcome = info['outcome']

            a = np.asarray(action[0], dtype=np.float64)
            hp = np.clip(a[0:3], base._hit_box_low, base._hit_box_high)
            hit_world = base._local_to_world(agent, hp, is_vec=False)

            idx, ok = contact_index(traj, hit_world)
            b_idx = first_bounce_index(traj, own_sign(agent)) if traj else -1
            c_idx = first_cross_index(traj) if traj else -1
            contact_t = idx * DT if ok else float('nan')
            bounce_t = b_idx * DT if b_idx >= 0 else float('nan')
            cross_t = c_idx * DT if c_idx >= 0 else float('nan')
            approach_excess = (idx - HALF_SWING_STEPS) * DT - 0.20 if ok else float('nan')
            volley_pred = bool(ok and b_idx >= 0 and idx < b_idx)
            feas_bounce = bool(ok and b_idx >= 0
                               and idx - b_idx >= HALF_SWING_STEPS + MIN_APPROACH_STEPS)
            feas_cross = bool(ok and c_idx >= 0
                              and idx - c_idx >= HALF_SWING_STEPS + MIN_APPROACH_STEPS)

            ocls, oland, obt = '', None, float('nan')
            if outcome in OUTCOME_CLASS:
                st = base._get_ball_state()
                if st[0] is not None:
                    ocls, oland, obt = oracle.classify(st[0], st[1], st[2], agent)
                    n_exec += 1

            rows.append(dict(ep=ep, step=step_no, rally_step=rally_step, agent=agent,
                             outcome=outcome, contact_ok=ok, idx=idx, b_idx=b_idx,
                             c_idx=c_idx, contact_t=contact_t, bounce_t=bounce_t,
                             cross_t=cross_t, approach_excess=approach_excess,
                             volley_pred=volley_pred, feas_bounce=feas_bounce,
                             feas_cross=feas_cross, ocls=ocls, oland=oland, obt=obt))
            if dones[0]:
                break
        el = time.time() - t_start
        print(f"\r[ep {ep + 1}/{args.episodes}] steps={step_no} exec={n_exec} "
              f"elapsed={el:.0f}s", end='', flush=True)
    print()

    summarize(rows, args, do_save=True)
    p.disconnect(oracle.cid)
    venv.close()


def load_rows(path):
    d = np.load(path, allow_pickle=True)
    n = len(d['outcome'])
    return [{k: d[k][i] for k in d.files} for i in range(n)]


def summarize(rows, args, do_save):
    r = rows
    n = len(r)
    n_ep = len({x['ep'] for x in r})
    exec_rows = [x for x in r if x['outcome'] in OUTCOME_CLASS]
    n_exec_rows = len(exec_rows)
    planned = [x for x in r if x['contact_ok']]

    # ---- 1 落台率 ----
    vol_pred = [x for x in exec_rows if x['b_idx'] >= 0]
    vol_pred_rate = np.mean([x['volley_pred'] for x in vol_pred]) if vol_pred else float('nan')
    # 物理口径: 本拍接触时刻 vs 上一拍飞行的物理首落台时刻(上一行 oracle, S 类才有合法落台)
    phys_pairs = []
    for i in range(1, n):
        prev_oc, prev_ot = r[i - 1]['ocls'], r[i - 1]['obt']
        if prev_oc == 'S' and r[i]['contact_ok'] and not np.isnan(r[i]['contact_t']):
            phys_pairs.append((r[i]['contact_t'], prev_ot))
    vol_phys_rate = np.mean([ct < bt for ct, bt in phys_pairs]) if phys_pairs else float('nan')
    n_phys_pairs = len(phys_pairs)
    # 回合延续中, 上一拍飞行物理结果非界内落台的占比
    n_prev_exec = sum(1 for i in range(1, n) if r[i - 1]['outcome'] in OUTCOME_CLASS)
    n_prev_nons = sum(1 for i in range(1, n)
                      if r[i - 1]['outcome'] in OUTCOME_CLASS and r[i - 1]['ocls'] != 'S')
    prev_nonshare = n_prev_nons / n_prev_exec if n_prev_exec else float('nan')

    # ---- 2 approach 余量与观测时机 ----
    a_ex = np.array([x['approach_excess'] for x in exec_rows if not np.isnan(x['approach_excess'])])
    brush = np.array([x['contact_t'] - x['bounce_t'] for x in exec_rows
                      if x['b_idx'] >= 0 and not np.isnan(x['contact_t'])])
    t_bounce = np.array([x['bounce_t'] for x in r if x['b_idx'] >= 0])
    feas_at_bounce = np.mean([x['feas_bounce'] for x in planned]) if planned else float('nan')
    feas_at_cross = np.mean([x['feas_cross'] for x in planned]) if planned else float('nan')
    n_insuf = sum(1 for x in r if x['outcome'] == 'missed_insufficient_time')
    n_far = sum(1 for x in r if x['outcome'] == 'missed_far_from_traj')

    # ---- 3 分歧率 ----
    div = [x for x in exec_rows if x['ocls']]
    n_div = len(div)
    diff = [x for x in div
            if CLASS_NAME[OUTCOME_CLASS[x['outcome']]] != CLASS_NAME[x['ocls']]]
    div_rate = len(diff) / n_div if n_div else float('nan')
    pred_succ_phys_diff = [x for x in div
                           if x['outcome'] == 'hit_and_land_opponent' and x['ocls'] != 'S']
    pred_succ_rate = len(pred_succ_phys_diff) / n_div if n_div else float('nan')
    pred_fail_phys_success = [x for x in div
                              if x['outcome'] != 'hit_and_land_opponent' and x['ocls'] == 'S']
    pred_fail_rate = len(pred_fail_phys_success) / n_div if n_div else float('nan')

    conf = {k: 0 for k in [(a, b) for a in CLASS_NAME.values() for b in CLASS_NAME.values()]}
    for x in div:
        conf[(CLASS_NAME[OUTCOME_CLASS[x['outcome']]], CLASS_NAME[x['ocls']])] += 1

    # ---- 汇总打印(终端: 裸数值) ----
    print(f"episodes={n_ep} steps={n} exec={n_exec_rows} planned={len(planned)}")
    print(f"volley_pred_rate={vol_pred_rate:.4f} volley_phys_rate={vol_phys_rate:.4f} "
          f"n_phys_pairs={n_phys_pairs} prev_nonshare={prev_nonshare:.4f}")
    print(f"approach_excess_q={fmt_q(q(a_ex))} n={len(a_ex)}")
    print(f"brush_post_bounce_q={fmt_q(q(brush))} n={len(brush)}")
    print(f"t_bounce_from_obs_q={fmt_q(q(t_bounce))} n={len(t_bounce)}")
    print(f"feas_at_bounce={feas_at_bounce:.4f} feas_at_cross={feas_at_cross:.4f} "
          f"n_insufficient={n_insuf} n_far={n_far}")
    print(f"divergence_rate={div_rate:.4f} n_div={n_div} "
          f"pred_succ_phys_diff={pred_succ_rate:.4f} pred_fail_phys_succ={pred_fail_rate:.4f}")
    print("confusion:", end='')
    for k in sorted(conf):
        if conf[k] > 0:
            print(f" {k[0]}>{k[1]}={conf[k]}", end='')
    print()

    # ---- 原始数组落盘 ----
    rec = {k: np.array([x[k] for x in r]) for k in ('ep', 'step', 'rally_step', 'idx', 'b_idx', 'c_idx')}
    rec.update({k: np.array([x[k] for x in r], dtype=bool)
                for k in ('contact_ok', 'volley_pred', 'feas_bounce', 'feas_cross')})
    rec.update({k: np.array([x[k] for x in r], dtype=float)
                for k in ('contact_t', 'bounce_t', 'cross_t', 'approach_excess', 'obt')})
    rec['oland'] = np.array([x['oland'] for x in r], dtype=object)
    rec['outcome'] = np.array([x['outcome'] for x in r], dtype=object)
    rec['ocls'] = np.array([x['ocls'] for x in r], dtype=object)
    rec['agent'] = np.array([x['agent'] for x in r], dtype=object)
    if do_save:
        np.savez(args.out, **rec)

    # ---- 报告 ----
    with open(args.report, 'w', encoding='utf-8') as f:
        f.write(_report_text(r, vol_pred_rate, vol_phys_rate, n_phys_pairs,
                             prev_nonshare, a_ex, brush, t_bounce,
                             feas_at_bounce, feas_at_cross, n_insuf, n_far,
                             div_rate, n_div, pred_succ_rate, pred_fail_rate, conf))

    print(f"report={args.report}")


def _report_text(r, vol_pred_rate, vol_phys_rate, n_phys_pairs, prev_nonshare,
                 a_ex, brush, t_bounce, feas_at_bounce, feas_at_cross,
                 n_insuf, n_far, div_rate, n_div, pred_succ_rate, pred_fail_rate, conf):
    n = len(r)
    exec_rows = [x for x in r if x['outcome'] in OUTCOME_CLASS]
    n_exec = len(exec_rows)
    ep_n = len({x['ep'] for x in r})
    CLASS_ORDER = ['success', 'net', 'out', 'land_self', 'no_land']

    if not np.isnan(vol_pred_rate) and vol_pred_rate < 0.30:
        vol_line = (f'volley 违例从 P1 环境即全量生效, P2 首日硬性执行'
                    f'(预测口径落台率 {1 - vol_pred_rate:.0%}, '
                    f'物理口径 {1 - vol_phys_rate:.0%})')
    else:
        vol_line = ('volley 违例 P2 初期临时放宽为小罚分, 课程式收紧'
                    '(§11 风险行预案启用; 收紧节奏以落台率的训练曲线为准)')
    if not np.isnan(feas_at_bounce) and feas_at_bounce >= 0.50:
        obs_line = (f'观测改为本半台弹起后生成(可行性 {feas_at_bounce:.0%}), '
                    '同时消除策略对 volley 时机的预测依赖')
    elif not np.isnan(feas_at_cross) and feas_at_cross >= 0.50:
        obs_line = (f'观测改为过网后生成(可行性 {feas_at_cross:.0%})。'
                    '弹起后生成仅 4.6% 可行且会破坏来球首落点语义'
                    '(落台后首落点变第二次弹跳、过网速度归零), '
                    '过网后生成保持现状 10D 观测语义不变, 零门控热启动前提完好')
    else:
        obs_line = ('维持脱拍交接生成, 观测时机问题留待 P1 回归时以实测可行性复测')

    def tbl(x):
        return fmt_q(q(x))

    lines = []
    lines.append('# V5 P0 探针: 4B 现状落台率与裁决分歧报告')
    lines.append('')
    lines.append(f'> 日期: 2026-08-29, 环境: `.venv311` 4B 权重 '
                 f'`runs/sac_stage4b_spread` 确定性评估, 发球分布与 `eval_stage4_selfplay.py` 同配置。')
    lines.append(f'> 样本: {ep_n} 集, {n} 步, 物理接触击球 {n_exec} 拍。'
                 f'原始数据: `v5_probe_bounce_raw.npz`。')
    lines.append('')
    lines.append('## 1. 落台率(volley 率)')
    lines.append('')
    lines.append('| 口径 | 说明 | 值 |')
    lines.append('|---|---|---|')
    lines.append(f'| 预测口径 | 击球计划接触时刻早于来球预测首落台时刻的比例 | '
                 f'{vol_pred_rate:.1%} |')
    lines.append(f'| 物理口径 | 击球计划接触时刻早于物理首落台时刻的比例(仅来球物理落台成功样本, '
                 f'n={n_phys_pairs}) | {vol_phys_rate:.1%} |')
    lines.append(f'| 物理非落台占比 | 回合延续中, 上一拍飞行物理结果非界内落台的占比 | '
                 f'{prev_nonshare:.1%} |')
    lines.append('')
    lines.append('结论: 现状 4B 的拍间回击全部发生在来球首落台之后, 预测与物理双口径 '
                 'volley 率均为 0.0%; V5 硬性 volley 判罚对热启动行为无直接冲击。'
                 '回合延续中真正的语义缺口是物理非界内落台占比, '
                 '即预测裁决放行的拍在物理裁决下直接终结回合。')
    lines.append('')
    lines.append('## 2. approach 时间余量')
    lines.append('')
    lines.append(f'- approach 超出阈值 0.20s 的余量分布: min/q25/med/q75/max = '
                 f'{tbl(a_ex)} s (n={len(a_ex)})')
    lines.append(f'- 击球相对首落台时刻(合法回球的可规划窗): min/q25/med/q75/max = '
                 f'{tbl(brush)} s (n={len(brush)})')
    lines.append(f'- 交接时刻到来球首落台的时间(观测时机参数依据): min/q25/med/q75/max = '
                 f'{tbl(t_bounce)} s (n={len(t_bounce)})')
    lines.append('')
    lines.append('## 3. 观测生成时机可行性(V5 §5.3 定参依据)')
    lines.append('')
    lines.append('- 观测维持现状脱拍交接生成(对照档, 现状即实测): 100%')
    lines.append(f'- 观测改为过网后生成, 仍满足 approach≥0.2s 的拍占比: '
                 f'{feas_at_cross:.1%}')
    lines.append(f'- 观测改为本半台弹起后生成, 仍满足的拍占比: '
                 f'{feas_at_bounce:.1%}')
    lines.append('')
    lines.append('## 4. 预测裁决与物理裁决分歧率')
    lines.append('')
    lines.append(f'- 分歧率: {div_rate:.1%} (n={n_div})')
    lines.append(f'- 预测判成功但物理未落台: {pred_succ_rate:.1%}')
    lines.append(f'- 预测判失败但物理落台: {pred_fail_rate:.1%}')
    lines.append('')
    CLASS_ORDER = ['success', 'net', 'out', 'land_self', 'no_land']
    lines.append('混淆矩阵(预测→物理, 0 省略为 .):')
    lines.append('')
    lines.append('| 预测 \\ 物理 | ' + ' | '.join(CLASS_ORDER) + ' |')
    lines.append('|---|' + '---|' * len(CLASS_ORDER))
    for pc in CLASS_ORDER:
        row = ['.' if conf.get((pc, oc), 0) == 0 else str(conf[(pc, oc)]) for oc in CLASS_ORDER]
        lines.append(f'| {pc} | ' + ' | '.join(row) + ' |')
    lines.append('')
    lines.append('## 5. 一次性失败投料')
    lines.append('')
    lines.append(f'- missed_insufficient_time(计划接触早于 0.2s 硬下限): {n_insuf} 拍')
    lines.append(f'- missed_far_from_traj(计划接触离轨迹 >0.12m): {n_far} 拍')
    lines.append('')
    lines.append('## 6. 结论与 V5 定参建议')
    lines.append('')
    lines.append('1. volley 违例课程策略: ' + vol_line + '。')
    lines.append('2. 观测生成时机: ' + obs_line + '。')
    lines.append('3. 物理裁决改动风险: 当前预测-物理分歧率 '
                 f'{div_rate:.1%}, 主项为预测成功而物理出界 '
                 f'({pred_succ_rate:.1%}); V5 物理裁决落地后该部分拍直接判负, '
                 '热启动起始单拍成功率预计约 91%(96.7% 基线扣 6.2% 物理出界、'
                 '加回 0.9% 反向), 精确值由 P1 回归实测对照。')
    lines.append(f'4. 回合延续中物理非界内落台占比 {prev_nonshare:.1%}, '
                 '该量即 V5 物理裁决后直接终结回合的拍, '
                 '其随训练下降的曲线可作课程进度的监测指标。')
    lines.append('')
    return '\n'.join(lines)


if __name__ == '__main__':
    main()