#tools/ball_scheme_bench.py
"""球体三方案基准实验(方案敲定依据)。

E1 确定性: 同初始条件重复落体, 回弹峰值高度散布
E2 惯量: 无重力恒力矩脉冲, 角速度响应(空心/实心理论比值 1.667)
E3 ITTF 弹跳: 305mm 落台回弹高度, 判定 pybullet restitution 组合律

三方案: prim_solid(基元实心, 线上现状) / mesh_urdf(网格遗留) /
         prim_hollow(基元几何+显式空心惯量, 候选)。输出裸数值数组。
"""
import os
import numpy as np
import pybullet as p

ROOT = os.path.dirname(os.path.abspath(__file__))
URDF_DIR = os.path.join(ROOT, "..", "archives", "arch_v1_single_arm", "urdf")
BALL_URDF = os.path.join(URDF_DIR, "ball", "urdf", "ball.urdf")
HOLLOW_URDF = os.path.join(URDF_DIR, "ball", "urdf", "ball_hollow.urdf")

DT = 1.0 / 240.0
BALL_MASS = 0.0027
BALL_R = 0.02
BALL_REST = 0.93
TABLE_REST = 0.90
I_SOLID = 2.0 / 5.0 * BALL_MASS * BALL_R ** 2
I_HOLLOW = 2.0 / 3.0 * BALL_MASS * BALL_R ** 2
N_REPEAT = 40
GROUND_TOP = 0.02


def build_ball(scheme):
    if scheme == "prim_solid":
        col = p.createCollisionShape(p.GEOM_SPHERE, radius=BALL_R)
        bid = p.createMultiBody(baseMass=BALL_MASS, baseCollisionShapeIndex=col)
    elif scheme == "mesh_urdf":
        bid = p.loadURDF(BALL_URDF)
        p.changeDynamics(bid, -1, mass=BALL_MASS)
    else:
        bid = p.loadURDF(HOLLOW_URDF, flags=p.URDF_USE_INERTIA_FROM_FILE)
    p.changeDynamics(
        bid, -1,
        restitution=BALL_REST,
        lateralFriction=0.35,
        spinningFriction=0.035,
        rollingFriction=0.01,
        linearDamping=0.0,
        angularDamping=0.0,
    )
    # reset 后 body 可能进入睡眠态(solver 判 v≈0 即睡, WAKE_UP 只顶一帧), 显式禁用睡眠
    p.changeDynamics(bid, -1, activationState=p.ACTIVATION_STATE_DISABLE_SLEEPING)
    return bid


def reset_scene():
    p.resetSimulation()
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(DT)
    ground_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[1, 1, 0.02])
    ground = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=ground_col)
    p.changeDynamics(ground, -1, restitution=TABLE_REST, lateralFriction=0.35)
    return ground


def exp1_determinism():
    """E1: 同初始条件释放, 采样峰值高度, 每方案 N_REPEAT 次。"""
    results = {}
    for scheme in ("prim_solid", "mesh_urdf", "prim_hollow"):
        peaks = []
        for _ in range(N_REPEAT):
            reset_scene()
            bid = build_ball(scheme)
            p.resetBasePositionAndOrientation(bid, [0, 0, GROUND_TOP + 0.5], [0, 0, 0, 1])
            p.resetBaseVelocity(bid, [0, 0, 0], [0, 0, 0])
            touched = False
            peak = 0.0
            for _ in range(int(2.0 / DT)):
                p.stepSimulation()
                pos, _ = p.getBasePositionAndOrientation(bid)
                # 峰值只统计首次触地之后(释放点高于任何回弹峰值)
                if not touched and pos[2] <= GROUND_TOP + BALL_R + 1e-3:
                    touched = True
                if touched:
                    peak = max(peak, pos[2])
            peaks.append(peak - GROUND_TOP)
        results[scheme] = np.array(peaks)
    return results


def exp2_inertia():
    """E2: 无重力恒力矩 0.0002 N·m 施加 0.1s, 测角速度与有效惯量。"""
    torque = 0.0002
    dur = 0.1
    results = {}
    for scheme, i_theory in (("prim_solid", I_SOLID), ("prim_hollow", I_HOLLOW)):
        reset_scene()
        p.setGravity(0, 0, 0)
        bid = build_ball(scheme)
        p.resetBasePositionAndOrientation(bid, [0, 0, 0.5], [0, 0, 0, 1])
        p.resetBaseVelocity(bid, [0, 0, 0], [0, 0, 0])
        for _ in range(int(dur / DT)):
            p.applyExternalTorque(bid, -1, [0, torque, 0], flags=p.WORLD_FRAME)
            p.stepSimulation()
        for _ in range(int(0.3 / DT)):
            p.stepSimulation()
        _, ang = p.getBaseVelocity(bid)
        w = ang[1]  # 绕 y
        results[scheme] = (w, torque * dur / abs(w) if w else float("nan"), i_theory)
    return results


def exp3_bounce_and_combo(n_rep=20, dt=None):
    """E3: 地面 e × 球 e 组合矩阵(2×2), 从 305mm 落体回弹, 判定组合律。

    n_rep 默认 20(原始 3 次, 五轮评审后扩样给均值±std); dt 可选换子步
    (1/240 与 1 ms 各跑一遍, 量化 e=1×1 组合的数值超射对步长的依赖)。
    """
    out = {}
    step_dt = DT if dt is None else dt
    n_steps = int(2.0 / step_dt)
    p.setTimeStep(step_dt)
    for ground_rest in (TABLE_REST, 1.0):
        for rest in (BALL_REST, 1.0):
            key = (ground_rest, rest)
            peaks = []
            for _ in range(n_rep):
                reset_scene()
                p.setTimeStep(step_dt)
                ground_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[1, 1, 0.02])
                ground = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=ground_col)
                p.changeDynamics(ground, -1, restitution=ground_rest, lateralFriction=0.35)
                col = p.createCollisionShape(p.GEOM_SPHERE, radius=BALL_R)
                bid = p.createMultiBody(baseMass=BALL_MASS, baseCollisionShapeIndex=col)
                p.changeDynamics(bid, -1, restitution=rest, activationState=p.ACTIVATION_STATE_DISABLE_SLEEPING,
                                 linearDamping=0.0, angularDamping=0.0)
                p.resetBasePositionAndOrientation(bid, [0, 0, GROUND_TOP + 0.305], [0, 0, 0, 1])
                p.resetBaseVelocity(bid, [0, 0, 0], [0, 0, 0])
                touched = False
                peak = 0.0
                for _ in range(n_steps):
                    p.stepSimulation()
                    pos, _ = p.getBasePositionAndOrientation(bid)
                    if not touched and pos[2] <= GROUND_TOP + BALL_R + 1e-3:
                        touched = True
                    if touched:
                        peak = max(peak, pos[2])
                peaks.append(peak - GROUND_TOP)
            out[key] = np.array(peaks)
    return out


def exp4_no_reset(scheme):
    """E4: 不复位场景连续 spawn 球, 多球残留与同条件释放的相互作用。"""
    reset_scene()
    peaks = []
    for _ in range(N_REPEAT):
        bid = build_ball(scheme)
        p.resetBasePositionAndOrientation(bid, [0, 0, GROUND_TOP + 0.5], [0, 0, 0, 1])
        p.resetBaseVelocity(bid, [0, 0, 0], [0, 0, 0])
        peak = 0.0
        for i in range(int(2.0 / DT)):
            p.stepSimulation()
            pos, _ = p.getBasePositionAndOrientation(bid)
            # 窗口 [0.32, 1.2]s: 越过首落期(0.313s), 覆盖首弹峰(~0.5s); 残堆场景可滞留高处
            if 0.32 < i * DT < 1.2:
                peak = max(peak, pos[2])
        peaks.append(peak - GROUND_TOP)
    return np.array(peaks)


if __name__ == "__main__":
    cid = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(os.path.dirname(BALL_URDF))  # package:// 解析
    out = {"n_repeat_e1e4": N_REPEAT, "n_repeat_e3": 20}

    r1 = exp1_determinism()
    out["e1_peaks"] = {k: v for k, v in r1.items()}
    print("[E1] peak heights, N=%d (prim_solid / mesh_urdf / prim_hollow):" % N_REPEAT)
    for k in ("prim_solid", "mesh_urdf", "prim_hollow"):
        h = r1[k]
        print(k, h)

    r2 = exp2_inertia()
    out["e2"] = {k: r2[k] for k in r2}
    print("[E2] omega_y, I_meas, I_theory:")
    for k in ("prim_solid", "prim_hollow"):
        w, im, it = r2[k]
        print(k, w, im, it)
    ws, wh = r2["prim_solid"][0], r2["prim_hollow"][0]
    print("[E2] omega_ratio solid/hollow =", ws / abs(wh), "theoretical:", I_HOLLOW / I_SOLID)

    r3 = exp3_bounce_and_combo(n_rep=20)
    out["e3_peaks_240hz"] = {repr(k): v for k, v in r3.items()}
    for (gr, rest), arr in r3.items():
        print("[E3] ground_rest=%.2f ball_rest=%.2f peak heights:" % (gr, rest), arr)
        print("[E3]   mean=%.4f std=%.4f over_release=%.3f" % (arr.mean(), arr.std(), arr.mean() / 0.305))
    for (gr, rest) in ((TABLE_REST, BALL_REST), (TABLE_REST, 1.0), (1.0, BALL_REST), (1.0, 1.0)):
        print("[E3] ref max_law %s h = %.4f  product_law h = %.4f" % ((gr, rest), rest ** 2 * 0.305, (rest * gr) ** 2 * 0.305))

    # 同一 2×2 换 1 ms 子步: 数值超射对步长的依赖(评审五-2/六-5 留档)
    r3ms = exp3_bounce_and_combo(n_rep=20, dt=1.0 / 1000.0)
    out["e3_peaks_1ms"] = {repr(k): v for k, v in r3ms.items()}
    for (gr, rest), arr in r3ms.items():
        print("[E3@1ms] ground_rest=%.2f ball_rest=%.2f mean=%.4f std=%.4f over_release=%.3f"
              % (gr, rest, arr.mean(), arr.std(), arr.mean() / 0.305))
    p.setTimeStep(DT)

    for scheme in ("mesh_urdf", "prim_solid"):
        r4 = exp4_no_reset(scheme)
        out["e4_%s" % scheme] = r4
        print("[E4] %s no-reset peaks:" % scheme, r4)
        print("[E4] %s mean/std/min/max: %.4f %.4f %.4f %.4f" % (scheme, r4.mean(), r4.std(), r4.min(), r4.max()))

    np.savez(os.path.join(ROOT, "..", "data", "q3", "ball_scheme.npz"), **out)
    print("saved data/q3/ball_scheme.npz")
    p.disconnect()