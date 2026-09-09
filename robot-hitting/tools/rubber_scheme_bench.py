#tools/rubber_scheme_bench.py
"""胶皮方块基准实验(方案敲定依据, 与 ball_scheme_bench 同构)。

R1 弹性扫描: 球 305mm 落到水平胶皮方块, 测合成回弹, 标定 e 工作点
R2 摩擦/旋转: 球斜入射垂直胶皮, 出射角与旋转 vs lateralFriction
R3 方案对比: A/B/C 三套配置统一打击场景, 出射速度/旋转/角

胶皮=场景独立扁平体(box), 基础方案厚度/质量/e/mu/spinning 对照
调研文档 docs/pingpong_rubber_survey.md §5.4。输出裸数值数组。
"""
import numpy as np
import pybullet as p

DT = 1.0 / 960.0  # 960Hz: 高速撞击离散穿透压到 ~3mm(≤0.15 球径), 薄壁可信
BALL_MASS = 0.0027
BALL_R = 0.02
BALL_REST = 0.93
# 胶皮方块: 板面 150x150mm, 厚度按方案; 质量=整张套胶剪后重
RUBBER_HALF = 0.075
MASS_BY_THICK = {0.0020: 0.043, 0.0021: 0.050, 0.0022: 0.048}
# 方案表(厚, e, lateralFriction, spinningFriction): A 蝴蝶旗舰 D09C/T05, B 国套 狂飙3/8-80, C 729 基准
SCHEMES = {
    "A_flagship": dict(thick=0.0021, e=0.82, mu=1.6, spin=0.05),
    "B_national": dict(thick=0.0022, e=0.80, mu=1.8, spin=0.05),
    "C_baseline": dict(thick=0.0020, e=0.84, mu=1.4, spin=0.04),
}


def build_ball():
    col = p.createCollisionShape(p.GEOM_SPHERE, radius=BALL_R)
    bid = p.createMultiBody(baseMass=BALL_MASS, baseCollisionShapeIndex=col)
    # 陷阱: 球的 rollingFriction>0 会在接触求解中冻结切向与旋转(实测 0.01 即切向归零), 标定接口全用 lateral/spinning
    p.changeDynamics(bid, -1, restitution=BALL_REST, lateralFriction=0.35,
                     spinningFriction=0.035, rollingFriction=0.0,
                     linearDamping=0.0, angularDamping=0.0,
                     activationState=p.ACTIVATION_STATE_DISABLE_SLEEPING)
    return bid


def build_rubber(thick, e, mu, spin, pose_orn):
    """胶皮方块, 固定(质量参与碰撞但 base 静态), 位于 z=static_h 平面。"""
    mass = MASS_BY_THICK[thick]
    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[RUBBER_HALF, RUBBER_HALF, thick / 2.0])
    bid = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col,
                            basePosition=[0, 0, 0], baseOrientation=pose_orn)
    p.changeDynamics(bid, -1, restitution=e, lateralFriction=mu,
                     spinningFriction=spin, rollingFriction=0.0,
                     activationState=p.ACTIVATION_STATE_DISABLE_SLEEPING)
    return bid


def reset_scene():
    p.resetSimulation()
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(DT)


def impact_measure(ball_id, rubber_id, settle=24, max_steps=int(2.0 / DT)):
    """碰撞后 settle 步测出射状态(960Hz 下 0.025s, 已离开接触区)。"""
    hit = -1
    for i in range(max_steps):
        p.stepSimulation()
        if hit < 0:
            if p.getContactPoints(ball_id, rubber_id):
                hit = i
        elif i - hit == settle:
            lin, ang = p.getBaseVelocity(ball_id)
            return lin, ang
    return None, None


def exp_r1_elasticity():
    """R1: 球 0.305m 落水平胶皮(方案 e 扫描), 测合成回弹高度。"""
    out = {}
    for name, s in SCHEMES.items():
        for _ in range(40):
            reset_scene()
            bid = build_ball()
            top = s["thick"] / 2.0
            build_rubber(s["thick"], s["e"], s["mu"], s["spin"], [0, 0, 0, 1])
            p.resetBasePositionAndOrientation(bid, [0, 0, top + 0.305], [0, 0, 0, 1])
            p.resetBaseVelocity(bid, [0, 0, 0], [0, 0, 0])
            touched = False
            peak = 0.0
            for _ in range(int(1.5 / DT)):
                p.stepSimulation()
                pos, _ = p.getBasePositionAndOrientation(bid)
                if not touched and pos[2] <= top + BALL_R + 1e-3:
                    touched = True
                if touched:
                    peak = max(peak, pos[2])
            out.setdefault(name, []).append(peak - top)
    return {k: np.array(v) for k, v in out.items()}


def exp_r2_friction_scan():
    """R2: 球 30° 斜入射垂直胶皮, lateralFriction 扫描, 测出射速度/旋转。"""
    out = {}
    for mu in (0.8, 1.2, 1.6, 1.8):
        peaks_v, peaks_w, peaks_a = [], [], []
        for _ in range(3):
            reset_scene()
            bid = build_ball()
            # 垂直胶皮: 绕 y 转 90°, 厚轴朝 x, 面朝 -x
            rubber_id = build_rubber(0.0021, 0.84, mu, 0.05, p.getQuaternionFromEuler([0, np.pi / 2, 0]))
            # 60° 入射(切向需求 1.73, 覆盖 μ 扫描区间的滑动/饱和分界), 起点按飞行补偿
            p.resetBasePositionAndOrientation(bid, [-0.40, 0, 0.85], [0, 0, 0, 1])
            vx, vz = 2.5, -4.33  # t* = 0.16s 时 z ≈ 0.03(面内)
            p.resetBaseVelocity(bid, [vx, 0, vz], [0, 0, 0])
            lin, ang = impact_measure(bid, rubber_id)
            peaks_v.append(float(np.linalg.norm(lin)))
            peaks_w.append(float(ang[1]))
            # 出射角(相对法线): atan(平向/法向)
            peaks_a.append(float(np.degrees(np.arctan2(lin[2], lin[0]))))
        out[mu] = (np.array(peaks_v), np.array(peaks_w), np.array(peaks_a))
    return out


def exp_r3_scheme_compare():
    """R3: A/B/C 三套方案, 统一打击场景(30° 入射带 40 rad/s 上旋), 出射画像。"""
    out = {}
    for name, s in SCHEMES.items():
        vs, ws, angs = [], [], []
        for _ in range(3):
            reset_scene()
            bid = build_ball()
            rubber_id = build_rubber(s["thick"], s["e"], s["mu"], s["spin"], p.getQuaternionFromEuler([0, np.pi / 2, 0]))
            p.resetBasePositionAndOrientation(bid, [-0.40, 0, 0.28], [0, 0, 0, 1])
            vx, vz = 5.0, -3.0  # t* = 0.08s 时 z ≈ 0.01(面内)
            p.resetBaseVelocity(bid, [vx, 0, vz], [0, -40.0, 0])  # 上旋(绕 y)
            lin, ang = impact_measure(bid, rubber_id)
            vs.append(float(np.linalg.norm(lin)))
            ws.append(float(ang[1]))
            angs.append(float(np.degrees(np.arctan2(lin[2], lin[0]))))
        out[name] = (np.array(vs), np.array(ws), np.array(angs))
    return out


def exp_r4_spin_generation():
    """R4: 入射旋转扫描 + 接触刚度调软对照, 考察旋转生成边界。"""
    out = {}
    for spin_in in (0.0, 40.0, 80.0, 120.0):
        for soft in (False, True):
            key = (spin_in, soft)
            ws = []
            for _ in range(3):
                reset_scene()
                bid = build_ball()
                rubber_id = build_rubber(0.0021, 0.82, 1.6, 0.05, p.getQuaternionFromEuler([0, np.pi / 2, 0]))
                if soft:
                    # 接触刚度调软: 接触持续多帧, 摩擦能否做功生成旋转
                    p.changeDynamics(rubber_id, -1, contactStiffness=80.0, contactDamping=5.0)
                p.resetBasePositionAndOrientation(bid, [-0.40, 0, 0.28], [0, 0, 0, 1])
                p.resetBaseVelocity(bid, [5.0, 0, -3.0], [0, -spin_in, 0])
                lin, ang = impact_measure(bid, rubber_id)
                ws.append(float(ang[1]))
            out[key] = np.array(ws)
    return out


def exp_r4b_mu_extremes():
    """R4b: 极端 μ 反证(0.05~2.5), 60° 入射, 检验 μ 是否完全惰性。"""
    out = {}
    for mu in (0.05, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.8, 2.5):
        ws, vs = [], []
        for _ in range(5):
            reset_scene()
            bid = build_ball()
            rubber_id = build_rubber(0.0021, 0.84, mu, 0.05, p.getQuaternionFromEuler([0, np.pi / 2, 0]))
            p.resetBasePositionAndOrientation(bid, [-0.40, 0, 0.85], [0, 0, 0, 1])
            p.resetBaseVelocity(bid, [2.5, 0, -4.33], [0, 0, 0])
            lin, ang = impact_measure(bid, rubber_id)
            vs.append(float(np.linalg.norm(lin)))
            ws.append(float(ang[1]))
        out[mu] = (np.array(vs), np.array(ws))
    return out


if __name__ == "__main__":
    import os
    p.connect(p.DIRECT)
    out = {}

    r1 = exp_r1_elasticity()
    out["r1_peaks"] = {k: v for k, v in r1.items()}
    print("[R1] ball-rest=0.93, 305mm drop onto horizontal rubber, peak heights (m):")
    for k, arr in r1.items():
        print(k, arr)

    r2 = exp_r2_friction_scan()
    out["r2"] = {k: (v, w, a) for k, (v, w, a) in r2.items()}
    print("[R2] 30deg incidence, mu scan -> out speed / out spin(omega_y) / out angle(deg off normal):")
    for mu, (v, w, a) in r2.items():
        print("mu=%.1f" % mu, "|v|", v, "w_y", w, "ang", a)

    r3 = exp_r3_scheme_compare()
    out["r3"] = {k: (v, w, a) for k, (v, w, a) in r3.items()}
    print("[R3] schemes, incidence 30deg + topspin 40rad/s -> out speed / spin / angle:")
    for k, (v, w, a) in r3.items():
        print(k, "|v|", v, "w_y", w, "ang", a)

    r4 = exp_r4_spin_generation()
    out["r4"] = {repr(k): v for k, v in r4.items()}
    print("[R4] spin_in -> out spin(omega_y), soft=False/True (contactStiffness=80):")
    for (spin_in, soft), arr in r4.items():
        print("spin_in=%g soft=%d w_out" % (spin_in, soft), arr)

    r4b = exp_r4b_mu_extremes()
    out["r4b_mu"] = {k: (v, w) for k, (v, w) in r4b.items()}
    print("[R4b] extreme mu scan, 60deg incidence -> |v| / w_out:")
    for mu, (v, w) in r4b.items():
        print("mu=%.2f" % mu, "|v|", v, "w_out", w)

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "..", "data", "q3")
    np.savez(os.path.join(out_dir, "rubber_scheme.npz"), **out)
    print("saved data/q3/rubber_scheme.npz")
    p.disconnect()