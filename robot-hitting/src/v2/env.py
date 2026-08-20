# src/v2/env.py — GoogleV1Env (M0.5 骨架)
"""论文口径回球任务环境骨架(REF §3 仿真器组件)。

M0.5 范围: 场景(spawn) + 时钟(40Hz 策略 / 1ms 物理子步) + 发球(Table VII 分布)
+ 裁判(接触事件) + 状态机(胜负判定)。奖励/观测/动作规格后续里程碑接入。

- 物理: 台面/机器人 URDF 来自档案区拷贝(见 spec §2 assets), pybullet 1/1000 子步,
  球开 CCD 缓解穿网(REF 校准准则 3), 每子步施加 Cd=0.47 风阻(REF §3.5)。
- 发球: Table VII 高斯采样(σ=箱宽/7) + 拒绝采样(过网 + 首触本侧台, spec §7 准则 1/2)。
- 胜负: 状态机进入 DONE_* 即 done; P2_TABLE 后随下一事件落定 WINPOINT。
"""
import os

import gymnasium as gym
import numpy as np
import pybullet as p
import pybullet_data
import yaml
from gymnasium import spaces

from src.v2.ball import (TABLE_TOP_Z, BALL_DYNAMICS, DISTRIBUTIONS, sample_serve, step_aero)
from src.v2.clock import ENV_HZ, PHYSICS_DT
from src.v2.domain_random import DomainRandomizer
from src.v2.latency import DelayService
from src.v2.observation import BALL_DIM, N_HISTORY, ObservationBuilder
from src.v2.referee import Referee
from src.v2.rewards import RewardManager
from src.v2.state_machine import StateMachine

N_JOINTS = 8
OBS_DIM = N_HISTORY * (BALL_DIM + 2 * N_JOINTS)    # 8 帧 × 22 = 176 平铺观测
_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_DIR = os.path.join(_SRC_DIR, 'configs')
ASSET_DIR = os.path.join(_SRC_DIR, 'assets')       # 档案区 URDF 拷贝(规格 §2, 不引用档案区路径)
ROBOT_CFG = os.path.join(CONFIG_DIR, 'robot_return.yaml')
REWARD_CFG = os.path.join(CONFIG_DIR, 'rewards_return.yaml')
LATENCY_CFG = os.path.join(CONFIG_DIR, 'latency_default.yaml')
PHYSICS_CFG = os.path.join(CONFIG_DIR, 'physics_default.yaml')


class GoogleV1Env(gym.Env):
    """论文口径回球任务环境(Gymnasium native)。

    reset(seed)->(obs176, info) / step(action8)->(obs176, reward, done, trunc, info);
    obs 为 176 维平铺(8 帧 × 22), 与 BGS 路径 flatten 布局一致(见 OBS_DIM)。
    """
    metadata = {'render_modes': []}

    def __init__(self, render=False, with_robot=False, dist='baseline', shape='gauss',
                 state_machine_cfg=None, urdf_dir=None, serve_check=True,
                 serve_max_attempts=10, latency=True, randomize=True, hz=ENV_HZ,
                 collision_grace_steps=20):
        super().__init__()
        hz = ENV_HZ if hz is None else hz      # CLI/上层缺省常传 None, 在此归一
        # 决策频率单一旋钮: 改 hz 一处, 子步数/超时步数/步长/奖励时基全部联动
        # (时钟派生量统一走 clock.py 的缺省, 此处允许实例级覆盖)
        self.hz = hz
        self.physics_dt = PHYSICS_DT
        self.substeps = int(round(1.0 / hz / PHYSICS_DT))
        self.max_episode_steps = int(round(2.0 * hz))   # 2.0s 超时语义(REF §3.1)
        self.dt_step = 1.0 / hz
        self.collision_grace_steps = collision_grace_steps   # 持续碰撞兜底终结阈值(40Hz 下 20 步=0.5s)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(N_JOINTS,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(OBS_DIM,),
                                            dtype=np.float32)
        self._render = render
        self._with_robot = with_robot
        self._dist = DISTRIBUTIONS[dist]
        self._shape = shape
        self._serve_check = serve_check
        self._serve_max_attempts = serve_max_attempts
        self._randomize = randomize
        self.urdf_dir = urdf_dir or ASSET_DIR
        self.pb = p
        self.cid = p.connect(p.GUI if render else p.DIRECT)
        self._load_scene(self.urdf_dir)
        p.setGravity(0, 0, -9.81, physicsClientId=self.cid)
        p.setTimeStep(self.physics_dt, physicsClientId=self.cid)
        self.state_machine = StateMachine.from_yaml(
            state_machine_cfg or os.path.join(CONFIG_DIR, 'state_machine_return.yaml'))
        self.latency_delay = DelayService(LATENCY_CFG, enabled=latency)
        self.domain = DomainRandomizer(PHYSICS_CFG, p, self.table_id, self.robot_id,
                                       cid=self.cid, enabled=randomize)
        self.referee = Referee(p, self.table_id, self.plane_id, self.robot_id, cid=self.cid)
        self.obs_builder = ObservationBuilder(N_JOINTS)
        self.ball_id = None
        self.step_count = 0
        self.sim_t = 0.0
        self._collide_streak = 0             # 连续碰撞步数(软惩罚兜底, reset 置零)
        self._resting_pairs = set()             # 复位时既有自碰撞对快照(reset 刷新)
        self._ctrl_target = None                # 当前速度目标(重力补偿伺服, reset 置零)

    # ---------- 场景 ----------
    def _load_scene(self, urdf_dir):
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.cid)
        self.plane_id = p.loadURDF('plane.urdf', physicsClientId=self.cid)
        self.table_id = p.loadURDF(
            os.path.join(urdf_dir, 'table', 'pingpong_table5.urdf'),
            basePosition=[0, 0, 0], useFixedBase=True, physicsClientId=self.cid)
        if self._with_robot:
            # 刻意不开 URDF_USE_SELF_COLLISION: 该 flag 会让默认姿态 link3/link4 的
            # 既有静态接触成为物理硬约束, 物理卡死 j3/j4(实测 j4 跟踪 2.5→0.35)。
            # 自碰撞改由 _robot_collision 内部的**手动几何检测**(getClosestPoints,
            # 不依赖物理求解)负责, 并排除这两关节的既有接触。
            self.robot_id = p.loadURDF(
                os.path.join(urdf_dir, 'combined_robot_paddle', 'urdf', 'combined_robot_paddle.urdf'),
                basePosition=[0, -2.5, 0], useFixedBase=True, physicsClientId=self.cid)
            self._setup_robot_control()
        else:
            self.robot_id = None

    def _setup_robot_control(self):
        """按 configs/robot_return.yaml 初始化关节速度控制缓存 + 奖励所需探针缓存。"""
        with open(ROBOT_CFG, encoding='utf-8') as f:
            cfg = yaml.safe_load(f)
        with open(REWARD_CFG, encoding='utf-8') as f:
            reward_cfg = yaml.safe_load(f)
        names = {p.getJointInfo(self.robot_id, i, physicsClientId=self.cid)[1].decode(): i
                 for i in range(p.getNumJoints(self.robot_id, physicsClientId=self.cid))}
        self._joint_idx = [names[n] for n in cfg['joints']]
        assert len(self._joint_idx) == N_JOINTS, f'关节名未全部匹配: {cfg["joints"]}'
        self._vel_limits = np.asarray(cfg['velocity_limits'], dtype=float)
        assert self._vel_limits.shape == (N_JOINTS,), 'velocity_limits 须为 8 维'
        self._initial_joint_pos = np.asarray(cfg.get('initial_joint_pos',
                                                     [0.0] * N_JOINTS), dtype=float)
        assert self._initial_joint_pos.shape == (N_JOINTS,), 'initial_joint_pos 须为 8 维'
        self._joint_force = [p.getJointInfo(self.robot_id, i, physicsClientId=self.cid)[10]
                             for i in self._joint_idx]
        # 奖励探针: 关节角范围(越限判定扣 buffer)、拍心 link、base 关节、邻接对(自碰撞过滤)
        self._joint_ranges = []
        for i in self._joint_idx:
            info = p.getJointInfo(self.robot_id, i, physicsClientId=self.cid)
            self._joint_ranges.append((info[8], info[9]))
        link_map = {p.getJointInfo(self.robot_id, i, physicsClientId=self.cid)[12]
                    .decode().lower(): i
                    for i in range(p.getNumJoints(self.robot_id, physicsClientId=self.cid))}
        self._paddle_link_idx = next(link_map[n] for n in ('black_rubber_link', 'rubber_link',
                                                            'ee_link') if n in link_map)
        # 拍高判据以黑胶盘心为准(2026-08-20 决议); 原 'rubber_link' 匹配不到会落回
        # ee_link 手腕座, 与拍面实际高度有偏差
        self._base_idx = cfg['joints'].index(reward_cfg['base_joint'])
        # 注意: joint_pos 是按可控 8 关节序索引的, base_joint 必须取 config 列表内的
        # 下标, 不能用 URDF 全局 joint 索引(修复后才对上 y_slide; 错位曾把 x_slide
        # 当 base, -2.0 阈值掩盖, 改 -0.2 后暴露)
        self._adjacent = set()
        for i in range(p.getNumJoints(self.robot_id, physicsClientId=self.cid)):
            parent = p.getJointInfo(self.robot_id, i, physicsClientId=self.cid)[16]
            if parent >= 0:
                self._adjacent.add(frozenset((i, parent)))
        self.reward_mgr = RewardManager(REWARD_CFG, self._vel_limits, self._joint_ranges,
                                        dt_step=self.dt_step)
        # 软限位速度过滤(控制层, 默认开): 拦截同向推向限位的速度指令, 防硬限位冲击耦合抖动
        from src.v2.control import GravityCompensatedServo, SoftLimitVelocity
        self._softlimit = SoftLimitVelocity(self._joint_ranges)
        # 重力补偿 + 速度闭环伺服(控制层, 默认开): 取代纯 VELOCITY_CONTROL, 补重力项
        # 消除静止下坠(见 control.py GravityCompensatedServo 根因说明)
        self._servo = GravityCompensatedServo(p, self.robot_id, self._joint_idx,
                                              self._joint_force, enabled=True)
        # 构建即落到初始位姿: 否则 URDF 以全零 home 加载, GUI 下 reset 会从全零
        # 瞬间跳到 initial_joint_pos(可见突变)。先摆好, reset 再置同值即无跳变。
        for i, j in enumerate(self._joint_idx):
            p.resetJointState(self.robot_id, j, self._initial_joint_pos[i],
                              physicsClientId=self.cid)

    def _joint_states(self):
        """奖励管线: 8 关节 (位置, 速度) + 拍心 z + 碰撞标志。"""
        states = p.getJointStates(self.robot_id, self._joint_idx, physicsClientId=self.cid)
        pos = np.array([s[0] for s in states], dtype=float)
        vel = np.array([s[1] for s in states], dtype=float)
        return pos, vel

    # 手动自碰撞检测排除的 link 索引: j3/j4(= controllable index 3/4) 的 child link
    # 即 link3/link4(URDF 索引 6/7)。这组关节在紧凑默认姿态下本就依邻贴靠, 若计入
    # 自碰撞会误报且物理上被既有接触顶住(见 diagnostics), 故从手动检测中排除。
    _MANUAL_EXCLUDE_LINKS = frozenset({6, 7})
    _SELF_PEN_TOL = 0.0        # 自碰撞判定: 非相邻 link 对最近距离 < 此值(0=接触/穿透)

    def _self_overlap_detail(self):
        """手动几何自碰撞明细(单一真相源): [(linkA, linkB, 距离, posOnA, posOnB), ...]。

        用 getClosestPoints(物理求解独立, 不需 URDF_USE_SELF_COLLISION) 对每个
        非相邻、非排除的 link 对算最近距离, 距离<0 即(穿透)接触; posOnA/B 是
        两体最近点的世界坐标(可视化用, 判定只取 pair + 距离)。
        """
        out = []
        seen = set()
        if self.robot_id is None:
            return out
        for c in p.getClosestPoints(self.robot_id, self.robot_id, 2.0,
                                    physicsClientId=self.cid):
            a, b, d = c[3], c[4], c[8]
            if a == b or d >= self._SELF_PEN_TOL:
                continue
            if a in self._MANUAL_EXCLUDE_LINKS or b in self._MANUAL_EXCLUDE_LINKS:
                continue
            pair = frozenset((a, b))
            if pair in self._adjacent or pair in seen:   # getClosestPoints 会正反两次报同一对
                continue
            seen.add(pair)
            out.append((a, b, float(d), c[5], c[6]))
        return out

    def _self_overlap_pairs(self):
        """非相邻 link 对最近距离 < _SELF_PEN_TOL 的 pair 集合(口径同上)。"""
        return {frozenset((a, b)) for a, b, _d, _pa, _pb in self._self_overlap_detail()}

    def _resting_self_pairs(self):
        """复位时既有(容忍)的自碰撞对集合: 用同一手动几何口径在初始位姿下快照。"""
        return self._self_overlap_pairs()

    def _robot_collision(self):
        """bad_collision 检测: 机器人-台面接触, 或**新出现**的非邻接手动自碰撞。

        自碰撞物理层未开(URDF_USE_SELF_COLLISION 关闭, 避免默认姿态静态接触顶死
        j3/j4)。改用手动几何(getClosestPoints)检测自碰撞: 复位快照"既有重叠对"
        容忍之, 只把**新出现**且非 j3/j4 指定 link 的重叠判为 bad。
        """
        if self.robot_id is None:
            return False
        if p.getContactPoints(self.robot_id, self.table_id, physicsClientId=self.cid):
            return True
        new_pairs = self._self_overlap_pairs() - self._resting_pairs
        return bool(new_pairs)

    def _apply_action(self, action):
        """8 维速度指令(40Hz): vel_j = clip(a_j,-1,1) × vel_limit_j (spec §6.2 决议)。

        P2: 指令不入队下发, 而是按 τ_action 到期时刻排队, 由子步循环在到期时执行。
        """
        if self.robot_id is None:
            return
        if action is None:
            action = np.zeros(N_JOINTS, dtype=np.float32)
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        self.latency_delay.schedule_action(self.sim_t, a * self._vel_limits)

    def _send_action_now(self, vel):
        """控制层下发: 软限位过滤目标速度 → 记录为当前目标 → 经重力补偿伺服执行。

        由延迟队列到期时(训练子步循环)或 GUI(每帧)调用; 同一命令通过 _servo
        (TORQUE_CONTROL) 下发, 保速度动作语义 + 重力补偿消除静止下坠。
        """
        vel = np.asarray(vel, dtype=float)
        pos, _ = self._joint_states()
        vel = self._softlimit.filter(vel, pos)
        self._ctrl_target = vel.copy()
        self._apply_control()

    def _apply_control(self):
        """每子步调用: 用当前 q/v 与目标速度, 经重力补偿伺服下发(补偿随姿态实时更新)。"""
        if getattr(self, '_servo', None) is None or self._ctrl_target is None:
            return                                      # 无机器人/未初始化时不驱动
        q, v = self._joint_states()
        self._servo.step_control(q, v, self._ctrl_target, cid=self.cid)

    # ---------- 发球 ----------
    def _serve_is_valid(self, start, vel, max_preflight=2.0):
        """预滚临时球到首个接触事件: 仅"首触本侧台(TABLE_ARM)"为有效发球(SPEC §7 准则 1)。

        坏球语义: 过网失败(NET 首触)或首触非本侧台(GROUND/TABLE_OPP/ROBOT_BODY)一律拒绝,
        与论文"抛球机天然 100% 过网"对齐。预滚只做校验, 真实回合重新发球(时序不受影响)。
        """
        bid = self._spawn_ball(start, vel)
        try:
            t = 0.0
            while t < max_preflight:
                step_aero(self.pb, [bid], cid=self.cid)
                p.stepSimulation(physicsClientId=self.cid)
                t += self.physics_dt
                evs = self.referee.step(bid)
                if evs:
                    return evs[0] == 'TABLE_ARM'
            return False
        finally:
            p.removeBody(bid, physicsClientId=self.cid)

    def _spawn_ball(self, start_rel, vel):
        """start_rel: z 相对台面。按 Table VIII Tuned 应用动力学参数。"""
        world_pos = [float(start_rel[0]), float(start_rel[1]), TABLE_TOP_Z + float(start_rel[2])]
        bid = p.loadURDF(os.path.join(self.urdf_dir, 'ball', 'urdf', 'ball.urdf'),
                         basePosition=world_pos, physicsClientId=self.cid)
        p.resetBaseVelocity(bid, vel.tolist(), [0, 0, 0], physicsClientId=self.cid)
        p.changeDynamics(bid, -1, **BALL_DYNAMICS, physicsClientId=self.cid)
        p.changeDynamics(bid, -1, ccdSweptSphereRadius=0.02, physicsClientId=self.cid)
        return bid

    # ---------- Gym API ----------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)                   # gymnasium: 初始化 self._np_random / RNG
        if seed is not None:
            # 现有发球/延迟/随机化采样走 np.random 全局 RNG → 用 gym 种子同步, 保持确定性
            np.random.seed(seed)
        if self.ball_id is not None:
            p.removeBody(self.ball_id, physicsClientId=self.cid)
        self.state_machine.reset()
        self.referee.reset()
        self.latency_delay.resample()          # 每 episode 重采 τ(整集固定)
        self.domain.resample()                 # 每 episode 重采台面/拍面恢复系数
        self.domain.apply()
        if self.robot_id is not None:
            for i, j in enumerate(self._joint_idx):   # 回初始位姿(configs/robot_return.yaml, spec §4)
                p.resetJointState(self.robot_id, j, self._initial_joint_pos[i],
                                  physicsClientId=self.cid)
            # 置零速度目标并用重力补偿伺服保持(不再靠裸 VELOCITY_CONTROL, 避免安定期重力下坠),
            # 物理安定若干步让复位位姿静态接触注册, 再快照"既有接触对"。后续只把新出现的
            # 非相邻自碰判坏, 默认姿态微贴(link3-link5)不误终局。sim_t 在 reset 尾归零。
            self._ctrl_target = np.zeros(N_JOINTS)
            for _ in range(10):
                self._apply_control()
                p.stepSimulation(physicsClientId=self.cid)
            self._resting_pairs = self._resting_self_pairs()
        # 拒绝采样(SPEC §7 准则 1): 隐式校验"过网 + 首触本侧台", 坏球重采
        serve_check = (options or {}).get('serve_check', self._serve_check)
        if serve_check:
            start, vel = sample_serve(self._dist, shape=self._shape)
            for _ in range(self._serve_max_attempts):
                if self._serve_is_valid(start, vel):
                    break
                start, vel = sample_serve(self._dist, shape=self._shape)
            # 循环退出时 start/vel=允许接受的末样本(全坏兜底; σ=箱宽/10 后单次坏率 0.0%@n=300 → 联合 ~0)
            self.referee.reset()                    # 清预滚锁存, 坏球事件不得泄漏进真实回合
        else:
            start, vel = sample_serve(self._dist, shape=self._shape)
        self.ball_id = self._spawn_ball(start, vel)
        if self.robot_id is not None:
            self.reward_mgr.reset()
            joint_pos, joint_vel = self._joint_states()
        else:
            joint_pos = joint_vel = None
        obs = self._build_obs(joint_pos, joint_vel)      # 首帧 = 发球瞬时 + 默认位姿
        self.step_count = 0
        self.sim_t = 0.0
        self._collide_streak = 0
        return obs, {}

    def step(self, action=None):
        if self.state_machine.is_terminal:
            raise RuntimeError(f'episode already done: {self.state_machine.state}')
        self._apply_action(action)
        events = []
        for _ in range(self.substeps):
            if self.ball_id is not None:
                step_aero(self.pb, [self.ball_id], cid=self.cid)
                # 接触检测下沉到 1ms 子步: 恢复系数 0.9 的锐利冲击 contact lifespan
                # 可短于 50ms 采样间隔, 50ms 聚合会漏掉 TABLE_ARM 上升沿(域随机化实测)
                events += self.referee.step(self.ball_id)
            due = self.latency_delay.due_action(self.sim_t)
            if due is not None:
                self._send_action_now(due)
            else:
                # 无新动作也每子步刷新重力补偿(补偿量随姿态实时变化, 防运动中坠/抖)
                self._apply_control()
            p.stepSimulation(physicsClientId=self.cid)
            self.sim_t += self.physics_dt
        info = {'state': self.state_machine.state, 'events': events}
        pre_state = self.state_machine.state
        entered = set()
        for ev in events:
            self.state_machine.transition(ev)
            st = self.state_machine.state
            info['state'] = st
            entered.add(st)
        entered.discard(pre_state)          # 限"本步进入"的状态(上升沿判 hit/land)
        reward = 0.0
        collided = False
        joint_pos = joint_vel = None
        if self.robot_id is not None:
            joint_pos, joint_vel = self._joint_states()
            base_pos = joint_pos[self._base_idx]
            ls = p.getLinkState(self.robot_id, self._paddle_link_idx,
                                physicsClientId=self.cid)
            paddle_z = ls[0][2]
            R = np.array(p.getMatrixFromQuaternion(ls[1], physicsClientId=self.cid)).reshape(3, 3)
            paddle_n_y = float(-R[1, 2])     # 黑胶朝外 = 局部 -z 的世界 y 分量(拍面朝向判据)
            collided = self._robot_collision()
            reward = self.reward_mgr.step(entered_states=entered, joint_pos=joint_pos,
                                          joint_vel=joint_vel, base_pos=base_pos,
                                          paddle_z=paddle_z, paddle_n_y=paddle_n_y,
                                          collided=collided)
            # 纯事件奖励(本集累计 hit+land, 评估口径 2.0): 与含限值/负项的 reward 区分
            info['event_reward'] = self.reward_mgr.event_spikes()
        self.step_count += 1
        # 碰撞软惩罚(2026-08-20 决议, round3 塌缩实证): 触发步 -1 但不再即刻终结——
        # 硬 done 会拦腰截断挥拍轨迹, 正例(触拍)永久不可达, 策略只能学"冻结"。
        # 只保留"持续碰撞 ≥ collision_grace_steps 连续步"的兜底终结(约 0.5s 嵌在
        # 自身几何里即视为不可恢复, 防无 flag 物理下永久互穿)。
        self._collide_streak = self._collide_streak + 1 if collided else 0
        sustain_abort = self._collide_streak >= self.collision_grace_steps
        done = (self.state_machine.is_terminal or self.step_count >= self.max_episode_steps
                or sustain_abort)
        if done:
            if self.robot_id is not None:
                reward += self.reward_mgr.finish_episode()   # 限值型结算计入 done 步
            outcome = self.state_machine.outcome
            if sustain_abort or outcome is None:
                # 持续碰撞=固判负; 超时兜底: 球已合法落对方台(P2_TABLE) → 胜, 其余挂起 → 负
                outcome = ('DONE_P1_LOSEPOINT'
                           if (sustain_abort or self.state_machine.state != 'P2_TABLE')
                           else 'DONE_P1_WINPOINT')
            info['outcome'] = outcome
        return self._build_obs(joint_pos, joint_vel), reward, done, False, info

    def _build_obs(self, joint_pos=None, joint_vel=None):
        """结算时刻真值入延迟历史, 读回 t-τ 的观测帧进 8 帧窗(关延迟 = 最新帧)。"""
        if self.ball_id is not None:
            pos, _ = p.getBasePositionAndOrientation(self.ball_id, physicsClientId=self.cid)
            vel, _ = p.getBaseVelocity(self.ball_id, physicsClientId=self.cid)
        else:
            pos = vel = (0.0, 0.0, 0.0)
        ball6 = np.concatenate([np.asarray(pos, dtype=float), np.asarray(vel, dtype=float)])
        if joint_pos is not None and joint_vel is not None:
            joint16 = np.concatenate([np.asarray(joint_pos, dtype=float),
                                      np.asarray(joint_vel, dtype=float)])
        else:
            joint16 = np.zeros(2 * N_JOINTS)
        self.latency_delay.push_frame(self.sim_t, ball6, joint16)
        delayed = self.latency_delay.read(self.sim_t)
        d = self.obs_builder.update(delayed['ball'], delayed['joint_state'])
        # 展平为 176 维(matches BGS rollout 的 obs_vec 布局: 逐帧 [ball|joint] → reshape)
        return (np.concatenate([d['ball'], d['joint_state']], axis=1)
                .astype(np.float32).reshape(OBS_DIM))

    def render(self):
        """无渲染(gymnasium 接口兼容; 当前模拟走 HEADLESS)。"""
        return None

    def close(self):
        p.disconnect(self.cid)