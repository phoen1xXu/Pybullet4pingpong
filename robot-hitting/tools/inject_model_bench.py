#tools/inject_model_bench.py
"""自建接触分析模型最小实现与三验证(课题大纲 P0)。

形态: pybullet 只承担飞行/重力; 球-胶皮原生成对碰撞禁用;
每帧几何重叠检测, 碰撞事件由解析算子结算并注入出射速度/旋转。

算子: 法向恢复(标定 e) + 库仑切向冲量(上限 min(μ·Jn, 锁死切向)) + 角动量守恒。

验证:
 V1 弹性回归: 305mm 落水平胶皮, 回弹应与原生 R1 一致(0.1988, 方案C)
 V2 旋转传递: 31° 入射, 入射旋转 0/40/80/120 → 出射旋转应随入射旋转变化
              (原生 R4: 恒定 -100, 旋转被抹平)
 V3 μ 敏感: 60° 入射, μ 0.05~2.5 → 出射速度/旋转应随 μ 单调变化
              (原生 R4b: ≥0.8 后完全饱和)

对照原生数据见 docs/pingpong_rubber_scheme_report.md §4. 输出裸数值数组。
"""
import numpy as np
import pybullet as p

DT = 1.0 / 960.0
BALL_MASS = 0.0027
BALL_R = 0.02
I_BALL = 4.32e-7  # 实心(与橡胶基准一致, 可换空心 7.2e-7)
RUBBER_HALF = 0.075


def ball_body():
    col = p.createCollisionShape(p.GEOM_SPHERE, radius=BALL_R)
    b = p.createMultiBody(baseMass=BALL_MASS, baseCollisionShapeIndex=col)
    p.changeDynamics(b, -1, restitution=0.93, lateralFriction=0.35,
                     spinningFriction=0.035, rollingFriction=0.0,
                     linearDamping=0.0, angularDamping=0.0,
                     activationState=p.ACTIVATION_STATE_DISABLE_SLEEPING)
    return b


def rubber_plane(pos, axis, thick):
    """胶皮平板(仅几何, 碰撞结算由注入模型接管), 返回 (面心, 法线, 半厚, id)。"""
    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[RUBBER_HALF, RUBBER_HALF, thick / 2.0])
    rid = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col,
                            basePosition=pos, baseOrientation=[0, 0, 0, 1])
    # 轴对齐: axis=z 水平板(法线 +z), axis=x 垂直板(法线 +x)
    n = np.array([1.0, 0.0, 0.0]) if axis == "x" else np.array([0.0, 0.0, 1.0])
    return pos, n, thick / 2.0, rid


def resolve_impact(v, w, n, rc, e, mu):
    """碰撞事件解析结算, 单次库仑近似。

    v/w: 球心线速度/角速度; n: 指向球的单位法线; rc: 接触点相对球心矢量。
    法向: v_n' = -e·v_n; 切向: 滑动摩擦冲量 jt ≤ min(μ·Jn, m·|u| 锁死)。
    """
    vn = float(np.dot(v, n))
    if vn >= 0.0:
        return v, w  # 已远离, 不结算
    jn = BALL_MASS * (1.0 + e) * (-vn)  # 法向冲量(静板)
    vs = v - vn * n                     # 球心切向速度
    ws = np.cross(w, rc)                # 旋转在接触点的切向速度贡献
    u = vs + ws - np.dot(vs + ws, n) * n  # 接触点总切向速度(纯切向分量)
    unorm = float(np.linalg.norm(u))
    if unorm < 1e-12:
        jt = 0.0
    else:
        # 库仑上限 μ·Jn; 锁死上限按接触点速度归零条件(角动量回馈,
        # mr²/I 参与有效惯性), 取两者小者
        meff = 1.0 / (1.0 / BALL_MASS + BALL_R ** 2 / I_BALL)
        jt = min(mu * jn, unorm * meff)
    J = (-jt / unorm * u) if unorm > 1e-12 else np.zeros(3)
    v_out = v + J / BALL_MASS - (1.0 + e) * vn * n
    w_out = w + np.cross(rc, J) / I_BALL
    return v_out, w_out


def run_episode(start, vel, ang_vel, rubber_cfg, e, mu, steps):
    """单次事件注入仿真, 返回全部事件结算输出 (v2, w2) 序列。

    出射状态(模型决定论): 结算输出即出射初值, 不依赖后期飞行读数。
    """
    p.resetSimulation()
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(DT)
    ball = ball_body()
    pos, n, half_t, rid = rubber_plane(*rubber_cfg)
    # 禁用原生成对碰撞: pybullet 只当飞行器, 接触结算由注入模型接管
    p.setCollisionFilterPair(ball, rid, -1, -1, enableCollision=False)
    p.resetBasePositionAndOrientation(ball, list(start), [0, 0, 0, 1])
    p.resetBaseVelocity(ball, list(vel), list(ang_vel))
    events = []
    for _ in range(steps):
        p.stepSimulation()
        bp, _ = p.getBasePositionAndOrientation(ball)
        lv, av = p.getBaseVelocity(ball)
        c = np.array(bp)
        d = float(np.dot(c - pos, n))
        if abs(d) < half_t + BALL_R:
            n_s = n if d > 0 else -n   # 指向球的单位法线(球在 +d 侧则 +n)
            rc = n_s * BALL_R          # 接触点相对球心(球面朝板一侧)
            v2, w2 = resolve_impact(np.array(lv), np.array(av), n_s, rc, e, mu)
            push = c - n_s * (half_t + BALL_R + 1e-4)
            p.resetBasePositionAndOrientation(ball, list(push), [0, 0, 0, 1])
            p.resetBaseVelocity(ball, list(v2), list(w2))
            events.append((v2, w2))
    return events


def v1_regress():
    """305mm 落水平胶皮, 回弹峰值对标原生 R1 方案C 0.1988。

    口径: 球心释放高 0.306, 接触瞬间已下落 H-r=0.285(球心到表面),
    峰值 = e²·0.285; 标定 e = sqrt(0.1988/0.285) = 0.8352。
    """
    out = {}
    for e in (0.84, 0.8352):
        peaks = []
        for _ in range(3):
            events = run_episode([0, 0, 0.306], [0, 0, 0], [0, 0, 0],
                                 ([0, 0, 0], "z", 0.002), e, 1.4, int(1.5 / DT))
            v2, _ = events[0]
            peaks.append(v2[2] ** 2 / (2 * 9.81))
        out[e] = np.array(peaks)
    return out


def v2_spin_transfer():
    """31° 入射, 入射旋转 0/40/80/120, 出射旋转(原生 R4: 恒 -100)。"""
    out = {}
    for w_in in (0.0, 40.0, 80.0, 120.0):
        ws = []
        for _ in range(3):
            events = run_episode([-0.40, 0, 0.28], [5.0, 0, -3.0], [0, -w_in, 0],
                                 ([0, 0, 0], "x", 0.0021), 0.82, 1.6, int(0.25 / DT))
            _, w2 = events[0]
            ws.append(w2[1])
        out[w_in] = np.array(ws)
    return out


def v3_mu_sensitive():
    """60° 入射, μ 扫描, 出射速度/旋转(原生 R4b: ≥0.8 饱和)。"""
    out = {}
    for mu in (0.05, 0.3, 0.8, 1.8, 2.5):
        vs, ws = [], []
        for _ in range(3):
            events = run_episode([-0.40, 0, 0.85], [2.5, 0, -4.33], [0, 0, 0],
                                 ([0, 0, 0], "x", 0.0021), 0.84, mu, int(0.25 / DT))
            v2, w2 = events[0]
            vs.append(float(np.linalg.norm(v2)))
            ws.append(w2[1])
        out[mu] = (np.array(vs), np.array(ws))
    return out


def settle_state():
    """settle 后状态读取(脚本尾部演示用)。"""
    pass


if __name__ == "__main__":
    p.connect(p.DIRECT)

    r1 = v1_regress()
    print("[V1] 305mm drop, inject model peak height vs native 0.1988:")
    for e, arr in r1.items():
        print("e=%.4f peaks" % e, arr)

    r2 = v2_spin_transfer()
    print("[V2] w_in -> w_out (native R4 constant -100):")
    for w_in, arr in r2.items():
        print("w_in=%g w_out" % w_in, arr)

    r3 = v3_mu_sensitive()
    print("[V3] mu scan -> |v| / w_out (native: saturated >=0.8):")
    for mu, (v, w) in r3.items():
        print("mu=%.2f" % mu, "|v|", v, "w_out", w)

    p.disconnect()