"""Q2 报告 §6.3 腕链有效惯量核定与极限环修复复现(数据留档, v8)。

P1 解析核定(替代直接力矩探针: joint6 在外部力矩下出现求解器符号交替发散伪影,
   1/240 与 1 ms、有无阻尼均复现, 已留档于探针迭代记录, 故 joint6 不走动力学探针):
   对 joint6/joint7 分别按两口径计算腕链有效惯量:
   A) 仅本征张量口径 = Σ ûᵀ(R I_own Rᵀ)û   (引擎不对 fixed 链做平行轴合成时的口径)
   B) 完整刚体合成口径 = A + Σ m·|J_v,com|²  (物理真值, J_v,com 为质心点线速度雅可比列)
   两口径 × 基线/保真 URDF; B/A 比值即"平行轴贡献缺失"的量化。
P2 动力学锚点: joint7 零阻尼 ±τ0=0.005 N·m 外部力矩探针(1 ms, 干净无发散),
   J7_eff 实测值与 A 口径对照 → 检验"引擎按 A 口径动力学"假说。
P3 腕部力矩限幅位置环阶跃复现: 腕部力上限 5.0/5.0/2.9 N·m 参数档, joint6
   0.5 rad 阶跃(240 Hz): 基线 URDF(预期继电式极限环) vs 保真 URDF(预期收敛)。
P4 构件质量盘点 + 引擎回读/文件惯量对照。
输出: data/q2/inertia_probe.npz + 裸数组打印。
"""
import os
import re
import sys

import numpy as np
import pybullet as p

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARCH = os.path.join(ROOT, 'archives', 'arch_v1_single_arm')
URDF_DIR = os.path.join(ARCH, 'urdf', 'combined_robot_paddle', 'urdf')
URDF_BASE = os.path.join(URDF_DIR, 'combined_robot_paddle.urdf')
URDF_FID = os.path.join(URDF_DIR, 'combined_robot_paddle_fidelity.urdf')
OUT = os.path.join(ROOT, 'data', 'q2')
os.makedirs(OUT, exist_ok=True)
DT = 1.0 / 1000.0
JT_NAMES = ['y_slide_joint', 'x_slide_joint', 'joint2', 'joint3', 'joint4',
            'joint5', 'joint6', 'joint7']
WRIST_LINKS = ('handle_link', 'face_link', 'red_rubber_link', 'black_rubber_link',
               'ee_link')
DISTAL = {6: ['link6', 'ee_link', 'handle_link', 'face_link',
              'red_rubber_link', 'black_rubber_link'],
          7: ['ee_link', 'handle_link', 'face_link',
              'red_rubber_link', 'black_rubber_link']}
TAU0_J7 = 0.005
WPK = 20.0
WLO = 1.0


def quat_to_mat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def file_inertia(path):
    txt = open(path, encoding='utf-8').read()
    out = {}
    for nm in WRIST_LINKS:
        m = re.search(r'<link name="' + nm + r'">(.*?)</link>', txt, re.S)
        if not m:
            out[nm] = None
            continue
        mi = re.search(r'<inertia ([^/>]*)/?>', m.group(1))
        vals = {}
        if mi:
            for k, v in re.findall(r'(i[x-z][x-z])="([^"]+)"', mi.group(1)):
                vals[k] = float(v)
        mm = re.search(r'<mass value="([^"]+)"', m.group(1))
        vals['mass'] = float(mm.group(1)) if mm else float('nan')
        out[nm] = vals
    return out


def load_world(urdf, from_file, gravity=0.0):
    cid = p.connect(p.DIRECT)
    p.setGravity(0, 0, -gravity, physicsClientId=cid)
    p.setTimeStep(DT, physicsClientId=cid)
    flags = p.URDF_USE_INERTIA_FROM_FILE if from_file else 0
    body = p.loadURDF(urdf, basePosition=[0, -2.5, 0], useFixedBase=True,
                      flags=flags, physicsClientId=cid)
    names = {p.getJointInfo(body, i, physicsClientId=cid)[1].decode(): i
             for i in range(p.getNumJoints(body, physicsClientId=cid))}
    links = {p.getJointInfo(body, i, physicsClientId=cid)[12].decode(): i
             for i in range(p.getNumJoints(body, physicsClientId=cid))}
    idx = [names[n] for n in JT_NAMES]
    return cid, body, idx, links


def analytic_J(tag, body, cid, idx, names, jp):
    """A/B 两口径的腕链有效惯量(零位位形)。"""
    for i, j in enumerate(idx):
        p.resetJointState(body, int(j), 0.0, 0.0, physicsClientId=cid)
    q8 = [0.0] * 8
    probe_link = names[DISTAL[jp][0]]
    lin, ang = p.calculateJacobian(body, probe_link, [0.0, 0.0, 0.0],
                                   q8, [0.0] * 8, [0.0] * 8,
                                   physicsClientId=cid)
    u = np.array(ang)[:, jp]
    u = u / np.linalg.norm(u)
    A, B_add, detail = 0.0, 0.0, []
    for nm in DISTAL[jp]:
        L = names[nm]
        d = p.getDynamicsInfo(body, L, physicsClientId=cid)
        mass = d[0]
        I_diag = np.array(d[2])
        com_local = np.array(d[3])
        orn_local = np.array(d[4])
        st = p.getLinkState(body, L, physicsClientId=cid,
                            computeForwardKinematics=1)
        R_wl = quat_to_mat(np.array(st[5]))
        R = R_wl @ quat_to_mat(orn_local)
        I_own_axis = float(u @ (R @ np.diag(I_diag) @ R.T) @ u)
        lin_c, _ = p.calculateJacobian(body, L, com_local.tolist(),
                                       q8, [0.0] * 8, [0.0] * 8,
                                       physicsClientId=cid)
        jv = np.array(lin_c)[:, jp]
        par = float(mass) * float(jv @ jv)
        A += I_own_axis
        B_add += par
        detail.append((nm, round(mass, 4), round(I_own_axis, 8), round(par, 8)))
    print(tag, JT_NAMES[jp], 'A(own-only):', f'{A:.4e}',
          'B(full):', f'{A + B_add:.4e}', 'B/A:', round((A + B_add) / A, 1)
          if A > 0 else float('nan'))
    for row in detail:
        print('   ', row)
    return A, A + B_add, detail


def probe_j7(tag, body, cid, idx):
    """joint7 零阻尼 ±τ0 动力学探针(锚点)。"""
    for j in idx:
        p.changeDynamics(body, j, jointDamping=0.0, physicsClientId=cid)
    jp = 7
    others = [i for i in range(8) if i != jp]
    axes = [p.getJointInfo(body, i, physicsClientId=cid)[13] for i in idx]
    n = int(1.0 / DT)
    tt = np.arange(n) * DT
    alphas = {}
    oms = {}
    for sign in (+1, -1):
        for i, j in enumerate(idx):
            p.resetJointState(body, int(j), 0.0, 0.0, physicsClientId=cid)
        for i in range(8):
            p.setJointMotorControl2(body, idx[i], p.VELOCITY_CONTROL,
                                    targetVelocity=0.0, force=0.0,
                                    physicsClientId=cid)
        om = np.zeros(n)
        k_end = n
        for k in range(n):
            for i in others:
                p.resetJointState(body, idx[i], 0.0, 0.0, physicsClientId=cid)
            ax = axes[jp]
            tq = sign * TAU0_J7
            p.applyExternalTorque(body, idx[jp],
                                  (ax[0] * tq, ax[1] * tq, ax[2] * tq),
                                  flags=p.LINK_FRAME, physicsClientId=cid)
            p.stepSimulation(physicsClientId=cid)
            om[k] = p.getJointState(body, idx[jp], physicsClientId=cid)[1]
            if abs(om[k]) >= WPK:
                k_end = k + 1
                break
        seg = om[:k_end]
        lo = np.where(np.abs(seg) >= WLO)[0]
        k_lo = max(int(lo[0]) if len(lo) else 0, 1)
        alphas[sign] = (float(np.polyfit(tt[k_lo:k_end], seg[k_lo:k_end], 1)[0])
                        if k_end - k_lo > 5 else float('nan'))
        oms[sign] = seg
        print(tag, 'j7 probe', f'tau={sign * TAU0_J7:+.4f}',
              'alpha:', round(alphas[sign], 4), 'n_fit:', k_end - k_lo)
    J = TAU0_J7 / ((alphas[+1] - alphas[-1]) / 2.0)
    print(tag, 'J7_eff(dynamic):', f'{J:.4e}')
    return J, alphas, oms


def wrist_step(tag, urdf, from_file):
    """P3: 腕部力限幅位置环 joint6 0.5 rad 阶跃(240 Hz 控制器口径)。"""
    if ARCH not in sys.path:
        sys.path.insert(0, ARCH)
    import dataclasses
    from src.fidelity_controller import FidelitySwingController
    from src.physics_profiles import ABB_FIDELITY_V1
    cid = p.connect(p.DIRECT)
    p.setGravity(0, 0, -9.81, physicsClientId=cid)
    p.setTimeStep(1.0 / 240.0, physicsClientId=cid)
    flags = p.URDF_USE_INERTIA_FROM_FILE if from_file else 0
    body = p.loadURDF(urdf, basePosition=[0, -2.5, 0], useFixedBase=True,
                      flags=flags, physicsClientId=cid)
    prof = dataclasses.replace(
        ABB_FIDELITY_V1, name='wrist_clamp_probe',
        max_force=(5000.0, 5000.0, 5000.0, 5000.0, 5000.0, 5.0, 5.0, 2.9),
        joint_damping=None, joint_friction=None,
        repeat_accuracy_tcp_m=None, corner_smooth_s=None,
        path_accuracy_tcp_m=None)
    ctrl = FidelitySwingController(body, cid, sim_time_step=1.0 / 240.0,
                                   profile=prof, noise_seed=7)
    q0, _ = ctrl.get_joint_states()
    tgt = q0.copy()
    tgt[6] = q0[6] + 0.5           # joint6 = 8 数组下标 6
    n = 480                        # 2 s
    om = np.zeros(n)
    qq = np.zeros(n)
    for k in range(n):
        ctrl.set_joint_positions(tgt)
        p.stepSimulation(physicsClientId=cid)
        st = ctrl.get_joint_states()
        om[k], qq[k] = st[1][6], st[0][6]
    peak_deg = float(np.max(np.abs(om))) * 180.0 / np.pi
    hold = np.where(np.abs(qq - tgt[6]) < 0.02)[0]
    settle = None
    for kk in hold:
        if kk + 20 <= n and np.all(np.abs(qq[kk:kk + 20] - tgt[6]) < 0.02):
            settle = int(kk)
            break
    print(tag, 'wrist-step peak|w|:', round(peak_deg, 1), 'deg/s',
          'settle_step:', settle, 'q_end:', round(float(qq[-1]), 4),
          'target:', round(float(tgt[6]), 4))
    p.disconnect(cid)
    return om, qq, peak_deg, settle


def main():
    save = {}
    for tag, urdf, ff in (('baseline', URDF_BASE, False),
                          ('fidelity', URDF_FID, True)):
        cid, body, idx, names = load_world(urdf, ff)
        for jp in (6, 7):
            A, B, detail = analytic_J(tag, body, cid, idx, names, jp)
            save[f'A_j{jp}_{tag}'] = A
            save[f'B_j{jp}_{tag}'] = B
            save[f'detail_j{jp}_{tag}'] = np.array(detail, dtype=object)
        J7, alphas, oms = probe_j7(tag, body, cid, idx)
        save[f'J7dyn_{tag}'] = J7
        save[f'om_j7_{tag}_pos'] = oms[+1]
        save[f'om_j7_{tag}_neg'] = oms[-1]
        eng = {}
        for nm in WRIST_LINKS:
            d = p.getDynamicsInfo(body, names[nm], physicsClientId=cid)
            eng[nm] = np.array(d[2])
        save[f'eng_{tag}'] = np.array([eng[nm] for nm in WRIST_LINKS])
        p.disconnect(cid)

    for tag, urdf, ff in (('baseline', URDF_BASE, False),
                          ('fidelity', URDF_FID, True)):
        om, qq, peak, settle = wrist_step(tag, urdf, ff)
        save[f'wrist_om_{tag}'] = om
        save[f'wrist_q_{tag}'] = qq
        save[f'wrist_peak_{tag}'] = peak
        save[f'wrist_settle_{tag}'] = settle if settle is not None else -1

    fi_b, fi_f = file_inertia(URDF_BASE), file_inertia(URDF_FID)
    save['links'] = np.array(WRIST_LINKS, dtype=object)
    save['file_base'] = np.array([[fi_b[nm][k] for k in ('ixx', 'iyy', 'izz', 'mass')]
                                  for nm in WRIST_LINKS])
    save['file_fid'] = np.array([[fi_f[nm][k] for k in ('ixx', 'iyy', 'izz', 'mass')]
                                 for nm in WRIST_LINKS])
    print('paddle-group mass total:',
          round(sum(fi_f[nm]['mass'] for nm in WRIST_LINKS), 4))
    np.savez(os.path.join(OUT, 'inertia_probe.npz'), **save)
    print('DONE inertia probe v8')


if __name__ == '__main__':
    main()
