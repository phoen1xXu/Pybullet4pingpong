"""报告四批 A: 归档单臂链口径核定探针(2026-08-27)。

一次性 dump 全部口径事实(运行时实测优先, 源码提取为辅):
  A 关节/自由度枚举(机器人+桌面)   B 动力学参数实测(球/台/网/拍橡胶)
  C 气动常量与 β/v_t 计算          D 环境执行/奖励/空间常量(类属性)
  E 控制器 IK/PD/参考系            F 各阶段训练配置(脚本常量提取)
  G 发球器配置                     H 台桌几何
  I 预测器参数                     J 碰撞判定元数据(原始 tuple + 解析)
输出: data/q4/probe_archive.npz + probe_archive.json。
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V1 = os.path.join(ROOT, 'archives', 'arch_v1_single_arm')
sys.path.insert(0, V1)
import numpy as np
import pybullet as p

OUT = os.path.join(ROOT, 'data', 'q4')
os.makedirs(OUT, exist_ok=True)
D = {}


def sec(t):
    print(f'\n=== {t}')


def getdyn(body, link, cid):
    d = p.getDynamicsInfo(body, link, physicsClientId=cid)
    return dict(mass=d[0], lateral=d[1], inertia=list(d[2]), restitution=d[5],
                rolling=d[6], spinning=d[7], contact_damping=d[8],
                contact_stiffness=d[9])


cid = p.connect(p.DIRECT)
p.setGravity(0, 0, -9.8, physicsClientId=cid)
p.setTimeStep(1.0 / 240.0, physicsClientId=cid)
import pybullet_data
p.setAdditionalSearchPath(pybullet_data.getDataPath())
GROUND_ID = p.loadURDF('plane.urdf', physicsClientId=cid)  # 与 v3 场景 id 布局一致(0=ground)

# ================= A. 关节/自由度枚举 =================
sec('A 关节枚举')
from src.scene_setup import TableLoader, RobotLoader, PingPongServer, BallisticBallLauncher
from src.config import TABLE_GEOMETRY

tl = TableLoader(cid)
table_id = tl.load()
rl = RobotLoader(cid)
robot_id, robot_pos, robot_orn = rl.load_robot(position=[0, -2.5, 0])

JOINT_TYPES = {p.JOINT_PRISMATIC: 'prismatic', p.JOINT_REVOLUTE: 'revolute',
               p.JOINT_FIXED: 'fixed'}
joints = []
for i in range(p.getNumJoints(robot_id, physicsClientId=cid)):
    ji = p.getJointInfo(robot_id, i, physicsClientId=cid)
    joints.append(dict(i=i, name=ji[1].decode(), type=ji[2],
                       type_name=JOINT_TYPES.get(ji[2], str(ji[2])),
                       link=ji[12].decode(), lower=float(ji[8]), upper=float(ji[9])))
    print(f'  j{i:2d} {ji[1].decode():24s} {JOINT_TYPES.get(ji[2], "?"):10s} '
          f'link={ji[12].decode():20s} lim=[{ji[8]:.3f},{ji[9]:.3f}]')
D['robot_joints'] = joints

movable = [j for j in joints if j['type'] in (p.JOINT_PRISMATIC, p.JOINT_REVOLUTE)]
n_control = len(movable)
summ = dict(n_movable=n_control, n_slider=2, n_arm=n_control - 2,
            layout='2 slider + %d arm' % (n_control - 2))
print(f'  -> 可控关节 = {n_control} (2 滑轨 + {n_control-2} 臂)')
D['robot_dof'] = summ

t_joints = []
for i in range(p.getNumJoints(table_id, physicsClientId=cid)):
    ji = p.getJointInfo(table_id, i, physicsClientId=cid)
    t_joints.append(dict(i=i, name=ji[1].decode(), link=ji[12].decode()))
print('  [table] links:', [j['link'] for j in t_joints])
D['table_links'] = t_joints

# ================= B. 动力学参数实测 =================
sec('B 动力学参数(实测 getDynamicsInfo)')
server = PingPongServer(cid)
server.setup_ball_shapes()
bid = server.serve(start_position=[0, 1.15, 1.0],
                   linear_velocity=[0, -3.751, 2.516])
D['ball'] = getdyn(bid, -1, cid)
print(f"  [ball] mass={D['ball']['mass']:.4f} kg  inertia={D['ball']['inertia']}")
print(f"  [ball] rest={D['ball']['restitution']:.3f} lateral={D['ball']['lateral']:.3f} "
      f"spin={D['ball']['spinning']:.3f} roll={D['ball']['rolling']:.3f} "
      f"damp={D['ball']['contact_damping']}")

rows = []
for i in range(-1, p.getNumJoints(table_id, physicsClientId=cid)):
    d = getdyn(table_id, i, cid)
    nm = 'base' if i == -1 else t_joints[i]['link']
    rows.append(dict(link=nm, **{k: d[k] for k in ('restitution', 'lateral', 'spinning', 'rolling')}))
    print(f"  [table] {nm:24s} rest={d['restitution']:.3f} lat={d['lateral']:.3f} "
          f"spin={d['spinning']:.3f} roll={d['rolling']:.3f}")
D['table_dynamics'] = rows

rows = []
for nm in ('red_rubber_link', 'black_rubber_link'):
    li = rl.link_name_to_index[nm]
    d = getdyn(robot_id, li, cid)
    rows.append(dict(link=nm, **{k: d[k] for k in ('mass', 'restitution', 'lateral', 'spinning', 'rolling', 'inertia')}))
    print(f"  [robot] {nm:24s} mass={d['mass']:.4f} rest={d['restitution']:.3f} "
          f"lat={d['lateral']:.3f} spin={d['spinning']:.3f} roll={d['rolling']:.3f}")
D['paddle_rubbers'] = rows

# ================= C. 气动常量 =================
sec('C 气动常量')
from src.config import PhysicsConstants
C = PhysicsConstants()
aero = dict(ball_mass=C.BALL_MASS, ball_radius=C.BALL_RADIUS,
            air_density=C.AIR_DENSITY, drag_cd=C.DRAG_COEFFICIENT,
            magnus_km=C.MAGNUS_COEFFICIENT, ball_rest=C.BALL_RESTITUTION,
            table_rest=C.TABLE_RESTITUTION, net_rest=C.NET_RESTITUTION,
            ground_rest=C.GROUND_RESTITUTION,
            tangential_retention=C.TABLE_TANGENTIAL_RETENTION)
# β = ρ C_D A / (2m)   A = π r²
A = np.pi * C.BALL_RADIUS ** 2
beta = C.AIR_DENSITY * C.DRAG_COEFFICIENT * A / (2 * C.BALL_MASS)
vt = np.sqrt(9.81 / beta)
aero['A_cross'] = float(A)
aero['beta'] = float(beta)
aero['v_terminal'] = float(vt)
print(f"  A={A:.8f}  β={beta:.4f} /m  v_t={vt:.3f} m/s")
print(f"  magnus Cm={C.MAGNUS_COEFFICIENT:.2e}  tangential_retention={C.TABLE_TANGENTIAL_RETENTION}")
D['aero'] = aero

# ================= D. 环境常量(类属性) =================
sec('D HittingEnvV3 类常量')
from src.hitting_env_v3 import HittingEnvV3
envc = {k: getattr(HittingEnvV3, k) for k in
        ('SWING_DURATION', 'APPROACH_MIN_TIME', 'SIM_TIME_STEP',
         'INITIAL_OBS_STEPS', 'POST_HIT_MAX_STEPS', 'POST_EPISODE_DWELL_STEPS',
         'R_HIT_AND_LAND_OPPONENT', 'R_LANDING_PRECISION_SCALE',
         'R_LANDING_PRECISION_DECAY', 'R_HIT_BUT_LAND_SELF', 'R_HIT_BUT_NET',
         'R_HIT_BUT_OUT', 'R_MISSED', 'R_PROXIMITY_SCALE', 'R_PROXIMITY_DECAY',
         'R_SPEED_BONUS_SCALE', 'R_SPEED_BONUS_CAP')}
for k, v in envc.items():
    print(f'  {k}={v}')
D['env_constants'] = envc

spaces = dict(
    action_low=[-1.0, -1.8, 0.85, -1.0, 0.1, 0.0, -3.0, 1.0, -1.0],
    action_high=[1.0, -0.5, 1.50, 1.0, 1.0, 1.0, 3.0, 6.0, 3.0],
    obs_low=[-0.8, -1.4, 0.7, 0, -10, -15, -10, -0.7, 0.5, 0.7],
    obs_high=[0.8, 0.0, 1.5, 2, 10, -0.1, 10, 0.7, 1.3, 0.8])
print(f"  action_low={spaces['action_low']}")
print(f"  obs_low  ={spaces['obs_low']}")
D['spaces'] = spaces

# ================= E. 控制器 IK/PD =================
sec('E 控制器参数')
from src.robot_controller import RobotController
rc = RobotController(robot_id, cid, sim_time_step=1.0 / 240.0)
ctrl = dict(ref_euler=rc.REFERENCE_ORIENTATION_EULER,
            ref_normal=list(rc.REFERENCE_NORMAL_VECTOR),
            paddle_offset=list(rc.paddle_offset_in_link_frame),
            red_link=rc.red_rubber_link_index,
            black_link=rc.black_rubber_link_index,
            paddle_link=rc.paddle_link_index,
            ee_link=rc.end_effector_link_index)
print(f"  ref_euler={ctrl['ref_euler']} ref_normal={ctrl['ref_normal']}")
print(f"  paddle_offset(link frame)={ctrl['paddle_offset']}")
print(f"  red/black/paddle/ee link idx = {rc.red_rubber_link_index}/"
      f"{rc.black_rubber_link_index}/{rc.paddle_link_index}/{rc.end_effector_link_index}")
D['controller'] = ctrl

src = open(os.path.join(V1, 'src/robot_controller.py'), encoding='utf-8').read()
m = re.search(r'kp_y, kd_y, force_y = ([\d.]+), ([\d.]+), (\d+)', src)
m2 = re.search(r'kp_arm = ([\d.]+)\n\s*kd_arm = ([\d.]+)\n\s*force_arm = (\d+)', src)
m3 = re.search(r'maxNumIterations=(\d+)', src)
pd_par = dict(kp_y=float(m.group(1)), kd_y=float(m.group(2)), force_y=int(m.group(3)),
              kp_arm=float(m2.group(1)), kd_arm=float(m2.group(2)), force_arm=int(m2.group(3)),
              ik_max_iter=int(m3.group(1)))
print(f"  PD: slider(y) kp={pd_par['kp_y']} kd={pd_par['kd_y']} F={pd_par['force_y']} | "
      f"arm kp={pd_par['kp_arm']} kd={pd_par['kd_arm']} F={pd_par['force_arm']} | "
      f"IK maxNumIterations={pd_par['ik_max_iter']}")
D['pd_ik'] = pd_par

# ================= F. 各阶段训练配置 =================
sec('F 训练脚本配置(常量提取)')
stages = {}
for fn in ('train_sac.py', 'train_sac_stage2a.py', 'train_sac_stage3.py'):
    txt = open(os.path.join(V1, fn), encoding='utf-8').read()
    g = {}
    for key in ('RUN_NAME', 'TOTAL_TIMESTEPS', 'N_ENVS', 'SINGLE_PROCESS',
                'LEARNING_RATE', 'BUFFER_SIZE', 'BATCH_SIZE', 'LEARNING_STARTS',
                'CHECKPOINT_EVERY'):
        mm = re.search(rf'^{key}\s*=\s*([^\n#]+)', txt, re.M)
        if mm:
            g[key] = mm.group(1).strip()
    for key in ('RESUME_FROM', 'RESUME_VECNORM', 'RESUME_REPLAY_BUF'):
        mm = re.search(rf'^{key}\s*=\s*([^\n#]+)', txt, re.M)
        if mm:
            g[key] = mm.group(1).strip().strip("'")
    mm = re.search(r'RESUME_VECNORM', txt)
    g['serve_x'] = re.search(r'serve_x_range=\(([^)]*)\)', txt).group(1).strip() if re.search(r'serve_x_range=\(([^)]*)\)', txt) else None
    g['serve_y'] = re.search(r'serve_y_range=\(([^)]*)\)', txt).group(1).strip() if re.search(r'serve_y_range=\(([^)]*)\)', txt) else None
    if 'LAUNCH_X_RANGE' in txt:
        g['serve_x'] = re.search(r'LAUNCH_X_RANGE\s*=\s*\(([^)]*)\)', txt).group(1).strip()
        g['serve_y'] = re.search(r'LAUNCH_Y_RANGE\s*=\s*\(([^)]*)\)', txt).group(1).strip()
    if 'TARGET_X_RANGE' in txt:
        g['target_x'] = re.search(r'TARGET_X_RANGE\s*=\s*\(([^)]*)\)', txt).group(1).strip()
        g['target_y'] = re.search(r'TARGET_Y_RANGE\s*=\s*\(([^)]*)\)', txt).group(1).strip()
    if 'PRECISION_DECAY' in txt:
        g['precision_decay'] = re.search(r'PRECISION_DECAY\s*=\s*([\d.]+)', txt).group(1)
    for k, v in g.items():
        print(f'  {fn:24s} {k}={v}')
    stages[fn] = g
D['training_configs'] = stages

sac_default = dict(lr=3e-4, buffer=200_000, batch=256, gamma=0.99, tau=0.005,
                   train_freq=1, gradient_steps=1, learning_starts=1000,
                   ent_coef='auto', net=[256, 256])
print(f"  SAC 默认: {sac_default}")
D['sac_default'] = sac_default

# ================= G. 发球器 =================
sec('G BallisticBallLauncher 常量')
lb = BallisticBallLauncher
launcher_cfg = dict(
    serving_area_x=lb.SERVING_AREA['x'], serving_area_y=lb.SERVING_AREA['y'],
    serving_area_z=lb.SERVING_AREA['z'],
    target_points=[list(t) for t in lb.TARGET_POINTS_2D],
    target_x_default=list(lb.TARGET_X_RANGE),
    target_y_default=list(lb.TARGET_Y_RANGE),
    sampling_mode=lb.SAMPLING_MODE, target_z=lb.TARGET_Z,
    time_of_flight=lb.TIME_OF_FLIGHT, gravity=lb.GRAVITY)
W, L = TABLE_GEOMETRY.width, TABLE_GEOMETRY.length
launcher_cfg['target_x_frac'] = '±5/12 W = ±%.3f' % (5 / 12 * W)
launcher_cfg['target_y_frac'] = '-1/3 L = -%.3f' % (-1 / 3 * L)
print(f"  serving_area={lb.SERVING_AREA}")
print(f"  target_points={[list(t) for t in lb.TARGET_POINTS_2D]}")
print(f"  target_x_frac={launcher_cfg['target_x_frac']}  target_y_frac={launcher_cfg['target_y_frac']}")
print(f"  T={lb.TIME_OF_FLIGHT} target_z={lb.TARGET_Z} g={lb.GRAVITY}")
D['launcher'] = launcher_cfg

# ================= H. 台桌几何 =================
sec('H TableGeometry')
geom = dict(length=TABLE_GEOMETRY.length, width=TABLE_GEOMETRY.width,
            height=TABLE_GEOMETRY.height, net_height=TABLE_GEOMETRY.net_height)
print(f"  {geom}")
D['table_geometry'] = geom

# ================= I. 预测器 =================
sec('I TrajectoryCalculator')
from src.trajectory_calculator import TrajectoryCalculator, DEFAULT_DT
pred = dict(default_dt=DEFAULT_DT, g=-9.81,
            max_duration=3.0, max_bounces=1,
            tangential_retention=C.TABLE_TANGENTIAL_RETENTION)
print(f"  {pred}")
D['predictor'] = pred

# ================= J. 碰撞判定元数据 =================
sec('J 碰撞判定元数据(首触)')
ev_raw, ev_parsed = None, None
for k in range(2000):
    p.stepSimulation(physicsClientId=cid)
    server.update_aerodynamics()
    ev = server.check_and_record_collision(bid, {table_id: 'table', robot_id: 'robot', 0: 'ground'})
    if ev:
        cps = p.getContactPoints(bid, physicsClientId=cid)
        ev_raw = list(cps[0])[:12]
        ev_parsed = ev
        break
print(f"  raw tuple len={len(ev_raw)}  first12={ev_raw}")
print(f"  parsed: collided_with={ev_parsed['collided_with']} link={ev_parsed['link_name']}")
D['collision_meta'] = dict(raw_len=len(ev_raw), raw_first=ev_raw,
                           parsed=ev_parsed)

# ================= 落盘 =================
np.savez(os.path.join(OUT, 'probe_archive.npz'), **D)
with open(os.path.join(OUT, 'probe_archive.json'), 'w', encoding='utf-8') as f:
    json.dump(D, f, ensure_ascii=False, indent=1, default=str)
print(f'\nsaved probe_archive.npz/json -> {OUT}')
