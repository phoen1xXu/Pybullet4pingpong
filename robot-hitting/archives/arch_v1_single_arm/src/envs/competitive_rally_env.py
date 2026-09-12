# src/envs/competitive_rally_env.py
"""V5 零和对抗回合环境(物理裁决)。详见 V5_PLAN.md §5。

与 v4 的关键差异:
- 回合结果 100% 由物理碰撞序列判定: 触网/落台界内/出界/二跳/接球方未回击;
  预测器只进观测, 不进裁判。
- 落台语义强制: 拍触球发生在来球首落台之前 = volley 违例, 违例方失分。
- 轮流发球: 发球由 BallisticBallLauncher 弹道完成, 发球方向随发球方镜像。
- 零和终局 ±1, 过程项仅 ε 级; 对手为冻结权重(快照池, P2), 环境内部出动作。
- 观测 = 来球 10D(与 v4 同语义) + 回合历史 5k(k=4) + 对手状态 3D。

RL 视角: env.step 只接收训练方(默认 'A')的动作; 对手回合在 step 内部完成,
并把球权交回训练方。
"""
import numpy as np
import pybullet as p
from collections import deque
from functools import partial
from gymnasium import spaces
from stable_baselines3.common.monitor import Monitor

from src.scene_setup import TableLoader, PingPongServer, RobotLoader
from src.robot_controller import RobotController
from src.envs.hitting_env_base import HittingEnvBase
from src.obs_layout import (
    HORIZON_DIM, HORIZON_MAX, RESIDUAL_RATIO_CLIP, TRAJ_DIM,
    traj_block_bounds, traj_indices,
)

# 历史块每拍维度: 击球方标记 + 击球点 xy + 落点 xy(局部坐标)
_HIST_PER = 5
_HIST_LO = np.array([0.0, -1.5, -2.0, -1.0, -0.5], dtype=np.float32)
_HIST_HI = np.array([1.0, 1.5, 0.5, 1.0, 1.8], dtype=np.float32)
# 对手块: 上一拍起手残差 + 回合长度归一 + 是否本方发球
_OPP_LO = np.array([0.0, 0.0, 0.0], dtype=np.float32)
_OPP_HI = np.array([3.0, 1.5, 1.0], dtype=np.float32)
# 轨迹采样块的索引(绑定环境步长, 与 obs_layout 默认值一致由测试锁定)
_TRAJ_IDX = traj_indices(HittingEnvBase.SIM_TIME_STEP)
_TRAJ_LO, _TRAJ_HI = traj_block_bounds()
# 预测有效期与偏离残差: 残差首维 -1 = 本回合尚未挥拍
_HORIZON_LO = np.array([0.0], dtype=np.float32)
_HORIZON_HI = np.array([HORIZON_MAX], dtype=np.float32)
_RESID_LO = np.array([-1.0, 0.0], dtype=np.float32)
_RESID_HI = np.array([RESIDUAL_RATIO_CLIP, 1.0], dtype=np.float32)


class CompetitiveRallyEnv(HittingEnvBase):
    """V5 零和对抗回合环境。

    继承 HittingEnvBase 的挥拍/接触/镜像/观测骨架, 覆写:
    回合流程(step 含对手内部回合)、物理裁判(`_referee_tick`)、奖励、观测拼装。
    """

    # 时序
    SEPARATION_MIN_STEPS = 3
    SEPARATION_MAX_STEPS = 8
    WAIT_MAX_STEPS = 480         # 等球权回本方半台的最长空转(2s), 超时按未落台判负
    MAX_RALLY_STEPS = 30         # 训练方步数上限(truncated)

    CONTACT_MAX_DIST = 0.12
    # 超容差不再取消挥拍: 容差退为诊断标签(仍记 missed_far_from_traj), 球拍照常
    # 挥向策略要求的点, 碰到与否由拍-球碰撞检测裁决。见基类 `_swing_once`。
    FAR_ABORTS_SWING = False
    CLIP_OBS = False             # 观测裁剪在自建房观测空间内完成
    RANDOMIZE_TARGET = False     # 主线纯零和: 目标维固定中心常数

    R_WIN = 1.0
    R_LOSE = -1.0
    R_LEGAL_RETURN = 0.02
    R_FAULTY_STRIKE = -0.02

    TRAINED_SIDE = 'A'
    OPPONENT_SIDE = 'B'

    HISTORY_WINDOW = 4

    # === 54D 观测空间: 10D 来球(基类) + 历史 20D + 对手 3D + 轨迹 18D + 有效期 1D + 残差 2D ===
    # 追加式布局: 前 33 维与 P3 之前逐位一致, 旧 33D 快照与 4B 靠前缀切片仍可用作对手
    OBS_LOW = np.concatenate([
        HittingEnvBase.OBS_LOW,
        np.tile(_HIST_LO, HISTORY_WINDOW),
        _OPP_LO,
        _TRAJ_LO,
        _HORIZON_LO,
        _RESID_LO,
    ]).astype(np.float32)
    OBS_HIGH = np.concatenate([
        HittingEnvBase.OBS_HIGH,
        np.tile(_HIST_HI, HISTORY_WINDOW),
        _OPP_HI,
        _TRAJ_HI,
        _HORIZON_HI,
        _RESID_HI,
    ]).astype(np.float32)

    def __init__(self, render_mode=None, verbose=False, launch_config=None,
                 opponent_policy=None):
        # 对手策略: 可调用 obs->action(冻结权重); P1 验证期由外部脚本注入
        self.opponent_policy = opponent_policy
        self._episode_no = 0
        # 每 agent 的"上一拍结果"(d_min, 拍面是否碰到球), 跨集保留 —— 复位时机
        # 见 `_reset_rally_state` 的说明。必须在 super().__init__ 之前建好:
        # 基类构造会走到 _generate_observation。
        self._last_contact_residual = {'A': None, 'B': None}
        super().__init__(render_mode=render_mode, verbose=verbose,
                         launch_config=launch_config)

    # ==================================================================
    # 场景/控制器(与 v4 相同: 双臂镜像 + 实测网高)
    # ==================================================================
    def _create_servers(self):
        self.table_loader = TableLoader(self.physics_client_id,
                                        urdf_path="urdf/table/pingpong_table5.urdf")
        self.server = PingPongServer(self.physics_client_id)
        self.robot_loader_a = RobotLoader(self.physics_client_id)
        self.robot_loader_b = RobotLoader(self.physics_client_id)

    def _build_scene(self):
        self.table_id = self.table_loader.load()
        self.robot_a_id, _, _ = self.robot_loader_a.load_robot(
            position=[0, -2.5, 0], rotation=[0, 0, 0])
        self.robot_b_id, _, _ = self.robot_loader_b.load_robot(
            position=[0, 2.5, 0], rotation=[0, 0, np.pi])
        self.controller_a = RobotController(
            self.robot_a_id, self.physics_client_id, sim_time_step=self.SIM_TIME_STEP)
        self.controller_b = RobotController(
            self.robot_b_id, self.physics_client_id, sim_time_step=self.SIM_TIME_STEP)
        self.scene_object_map = {
            self.table_id: 'table',
            self.robot_a_id: 'robot',
            self.robot_b_id: 'robot',
            0: 'ground',
        }
        self.server.setup_ball_shapes()
        self.net_top_z = self._measure_net_top_z()

    def _get_controller(self, agent):
        return self.controller_a if agent == 'A' else self.controller_b

    def _get_robot_id(self, agent):
        return self.robot_a_id if agent == 'A' else self.robot_b_id

    def _measure_net_top_z(self):
        """从 net_link 的 AABB 读取真实网顶高度(与 v4 同源)。"""
        try:
            n = p.getNumJoints(self.table_id, physicsClientId=self.physics_client_id)
            for i in range(n):
                info = p.getJointInfo(self.table_id, i,
                                      physicsClientId=self.physics_client_id)
                if info[12].decode('utf-8') == 'net_link':
                    aabb = p.getAABB(self.table_id, i,
                                     physicsClientId=self.physics_client_id)
                    return float(aabb[1][2])
        except Exception:
            pass
        return self.TABLE_HEIGHT + self.NET_HEIGHT_FALLBACK

    def _build_spaces(self):
        super()._build_spaces()
        self.observation_space = spaces.Box(
            low=self.OBS_LOW, high=self.OBS_HIGH,
            shape=(self.OBS_LOW.shape[0],), dtype=np.float32)

    # ==================================================================
    # 回合状态
    # ==================================================================
    def _reset_rally_robots(self):
        self._reset_robot_pose(self.controller_a, self.robot_a_id)
        self._reset_robot_pose(self.controller_b, self.robot_b_id)

    def _reset_rally_state(self):
        super()._reset_rally_state()
        self.current_agent = self.TRAINED_SIDE
        self.rally_count = 0          # 已合法完成的回球数
        self.step_count = 0
        self._sim_ticks = 0
        self._serve_agent = 'A'
        self._net_cross_vel = None
        self._net_cross_z = None
        self._handover_analysis = None
        self.predicted_trajectory = None
        self._exchange_history = deque(maxlen=self.HISTORY_WINDOW)
        self._pending_entry = None    # 当前在飞球的 {striker, hit, land}
        self._last_pre_strike_residual = {'A': 0.0, 'B': 0.0}
        # `_last_contact_residual` 刻意不在这里复位(只在 __init__ 建): 本环境一分
        # 一集, 而"计划点超容差"这类失败必然终结该集 —— 随 rally 复位会让刚写进去
        # 的残差在下一拍观测生成前就被清掉, 通道永远读不到拒绝信号。跨集保留后
        # "上一拍"即上一分的最后一拍, 正是残差通道的设计意图。
        self._last_strike_state = None
        self._last_strike_agent = None
        self._flight_class = None     # 当前在飞球的第一事件类别(S/N/O/L/X)
        self._last_flight_class = None
        self.flight_log = []          # 每拍飞行样本 {agent, state, hit, class}
        self._active_flight_row = None
        self._open_exchange(striker=None)
        self._point_decided = False
        self._point_outcome = None
        self._point_loser = None
        self._pending_terminal = None  # reset 阶段已决分: (winner_side, outcome)
        self._last_obs_oob = 0
        self._step_legal_strikes = 0
        self._step_faulty = False
        self._pending_paddle_event = None  # 裁判暂存的拍触球事件: (仿真步号, 事件)

    def _open_exchange(self, striker):
        """开启一段飞行(发球或回球)。`striker` = 把球打过来的那一方。"""
        self._striker = striker
        self._exchange_bounce_step = None   # 首次合法落台(接球方半台界内)的仿真步
        self._exchange_bounce_count = 0
        self._exchange_land_world = None
        self._exchange_legal_land_world = None   # 首次合法落台点(与首触点分开记录)
        self._flight_class = None
        self._pending_entry = None if striker is None else {
            'striker': striker, 'hit': self._current_swing_hit_world, 'land': None}
        self._point_decided = False
        self._point_outcome = None
        self._point_loser = None

    # ==================================================================
    # 单步仿真 + 物理裁判
    # ==================================================================
    def _sim_step(self):
        self._sim_ticks += 1
        super()._sim_step()
        self._referee_tick()

    def _referee_tick(self):
        """物理裁判: 检视本步的碰撞/消失事件, 决定是否即时结束回合。

        碰撞记录器基于状态转变投递事件, 接触起始帧只投递给第一个调用者。
        裁判每个物理步先于挥拍路径运行, 因此拍触球('robot')事件在此被
        暂存而非消费丢弃, 交由挥拍 watch 路径经 `_poll_collision_event` 取回;
        台/网/地事件由裁判直接裁决。
        """
        if self._point_decided or self.ball_id is None:
            return
        event = self.server.check_and_record_collision(
            self.ball_id, self.scene_object_map)
        if event is not None:
            if event.get('collided_with') == 'robot':
                self._pending_paddle_event = (self._sim_ticks, event)
            else:
                self._on_flight_event(event)
                if self._point_decided:
                    return
        pos, _, _ = self._get_ball_state()
        if pos is None:
            # 球被引擎移除(z<-1)而未决分: 等价于落低事件
            self._on_ball_lost()
            return
        if pos[2] < -0.1:
            self._on_ball_lost()

    def _poll_collision_event(self):
        """挥拍 watch 路径事件来源: 优先取裁判同拍暂存的拍触球事件。

        只接受与当前物理步同拍暂存的事件, 跨拍残留视为无效(防止上回合
        遗留事件串入)。无暂存时回退直读记录器(与基类一致)。
        """
        pending = self._pending_paddle_event
        if pending is not None:
            tick, event = pending
            self._pending_paddle_event = None
            if tick == self._sim_ticks:
                return event
        return super()._poll_collision_event()

    def _receiver(self):
        return self._other(self._striker) if self._striker is not None else None

    def _on_flight_event(self, event):
        lname = event.get('link_name', '') or ''
        if 'net_link' in lname:
            self._close_flight_row('N')
            self._decide_point('hit_but_net', loser=self._striker)
            return
        if event.get('collided_with') == 'table':
            self._on_table_contact(event)
            return
        if event.get('collided_with') == 'ground':
            self._on_ground_contact(event)
            return

    def _on_table_contact(self, event):
        # 发球/回球在飞行中必然有击球方; striker 为 None 属防御性不可达分支
        if self._striker is None:
            return
        lp = np.array(event['position'], dtype=np.float32)
        if self._exchange_land_world is None:
            self._exchange_land_world = lp
            if self._pending_entry is not None:
                self._pending_entry['land'] = lp
        receiver = self._receiver()
        in_recv = receiver is not None and lp[1] * self._own_side_sign(receiver) > 0
        if in_recv and abs(lp[0]) <= self.TABLE_HALF_WIDTH \
                and 0.0 < lp[1] * self._own_side_sign(receiver) <= self.TABLE_HALF_LENGTH:
            # 合法落台: 首事件定类完成, 接球方获得回击资格
            self._close_flight_row('S')
            self._exchange_bounce_count += 1
            if self._exchange_bounce_step is None:
                self._exchange_bounce_step = self._sim_ticks
                self._exchange_legal_land_world = lp
                self._flight_class = 'S'
            if self._exchange_bounce_count >= 2:
                self._decide_point('double_bounce', loser=receiver)
            return
        # 首触台在界外/己方半台 = 击球方失误
        if receiver is not None and lp[1] * self._own_side_sign(self._striker) > 0:
            self._close_flight_row('L')
            self._decide_point('hit_but_land_self', loser=self._striker)
        else:
            self._close_flight_row('O')
            self._decide_point('hit_but_out', loser=self._striker)

    def _on_ground_contact(self, event):
        if self._exchange_bounce_step is not None:
            # 已合法落台却未回击即落地: 接球方未回击(飞行首事件已在落台时定类)
            self._decide_point('no_return', loser=self._receiver())
        else:
            self._close_flight_row('O')
            self._decide_point('hit_but_out', loser=self._striker)

    def _on_ball_lost(self):
        if self._exchange_bounce_step is not None:
            self._decide_point('no_return', loser=self._receiver())
        else:
            self._close_flight_row('O')
            self._decide_point('hit_but_out', loser=self._striker)

    def _close_flight_row(self, cls):
        """飞行首事件定类: 记录类别并归档飞行样本。"""
        if self._active_flight_row is not None and \
                self._active_flight_row['class'] is None:
            self._active_flight_row['class'] = cls
            self.flight_log.append(self._active_flight_row)
        self._active_flight_row = None

    def _capture_flight_row(self, agent, hit=None):
        """拍球分离后采样飞行起点(供物理裁判保真度的独立回放验证)。"""
        if self._active_flight_row is not None:
            # 上一段飞行从未等到首事件(如被违例打断): 归为未定类样本
            self.flight_log.append(self._active_flight_row)
        for _ in range(self.SEPARATION_MAX_STEPS):
            if self._point_decided:
                break
            st = self._get_ball_state()
            if st[0] is None:
                break
            self._hold_ready_all()
            self._sim_step()
            try:
                if not p.getContactPoints(bodyA=self.ball_id,
                                          physicsClientId=self.physics_client_id):
                    break
            except p.error:
                break
        st = self._get_ball_state()
        if st[0] is not None and not self._point_decided:
            self._active_flight_row = {
                'agent': agent,
                'state': [np.array(x, dtype=np.float64) for x in st],
                'hit': (hit if hit is not None else self._current_swing_hit_world),
                'class': None,
            }

    def _decide_point(self, outcome, loser):
        self._point_decided = True
        self._point_outcome = outcome
        self._point_loser = loser
        if self._flight_class is None:
            self._flight_class = {'hit_but_net': 'N', 'hit_but_out': 'O',
                                  'hit_but_land_self': 'L',
                                  'hit_but_no_land': 'X'}.get(outcome, None)
        self._last_flight_class = (self._flight_class
                                   if self._flight_class is not None else 'X')
        if self._pending_entry is not None and self._pending_entry['land'] is None:
            # 落点随事件落定; 无触台事件(触网/直接落地)则保持 None,
            # 由历史块以零向量编码缺失, 不伪造台中心坐标
            self._pending_entry['land'] = self._exchange_land_world

    # ==================================================================
    # 拍触球: 违例检查 + 交接 + 残差记录
    # ==================================================================
    def _on_paddle_contact(self, agent):
        # 记录对手视角可观测量的来源: 本拍起手残差(接触时刻关节距 READY_POSE 最大偏差)
        ctrl = self._get_controller(agent)
        q, _ = ctrl.get_joint_states()
        self._last_pre_strike_residual[agent] = float(
            np.max(np.abs(np.array(q[:8]) - np.array(self.READY_POSE[:8]))))
        self._last_strike_agent = agent

        # 违例检查: 接球方在来球合法落台前触球
        if not self._point_decided and self._exchange_bounce_step is None:
            self._decide_point('volley', loser=agent)
            if agent == self.TRAINED_SIDE:
                self._step_faulty = True
            return

        # 合法回球: 关闭上一段飞行, 开启本拍新飞行
        if not self._point_decided:
            self._close_exchange()
            self._open_exchange(striker=agent)
            self.rally_count += 1

    def _close_exchange(self):
        self._last_flight_class = (self._flight_class
                                   if self._flight_class is not None else 'X')
        if self._pending_entry is not None:
            self._exchange_history.append(self._pending_entry)
        self._pending_entry = None

    def _complete_pending_entry(self):
        if self._pending_entry is not None:
            self._exchange_history.append(self._pending_entry)
            self._pending_entry = None

    # ==================================================================
    # 观测
    # ==================================================================
    def _generate_observation(self, agent, warmup_steps=0):
        """来球 10D(与 v4 同语义) + 历史 5k + 对手 3D + 轨迹采样 + 有效期 + 偏离残差,
        整体裁剪并计数越界。"""
        obs10 = super()._generate_observation(agent, warmup_steps=0)
        obs = np.concatenate([obs10, self._history_block(agent),
                              self._opponent_block(agent),
                              self._trajectory_block(agent),
                              self._contact_residual_block(agent),
                              ]).astype(np.float32)
        oob = np.where((obs < self.OBS_LOW - 1e-4) |
                       (obs > self.OBS_HIGH + 1e-4))[0]
        self._last_obs_oob = int(len(oob))
        return np.clip(obs, self.OBS_LOW, self.OBS_HIGH)

    def _history_block(self, agent):
        block = np.zeros(self.HISTORY_WINDOW * _HIST_PER, dtype=np.float32)
        entries = list(self._exchange_history)[-self.HISTORY_WINDOW:]
        for i, e in enumerate(entries):
            # 条目在【击球方】局部系表达: 击球点在击球方半台、落点在对方半台,
            # 与观测界(_HIST_LO/_HIST_HI 按击球方口径设定)一致; 观测者是谁不影响
            # 条目数值, 击球方由 marker 位区分。这样两侧条目都不会越界。
            striker = e['striker']
            hit_l = (self._world_to_local(striker, e['hit'])
                     if e['hit'] is not None else np.zeros(3, dtype=np.float32))
            land_l = (self._world_to_local(striker, e['land'])
                      if e['land'] is not None else np.zeros(3, dtype=np.float32))
            base = i * _HIST_PER
            block[base] = 1.0 if striker == agent else 0.0
            block[base + 1] = hit_l[0]
            block[base + 2] = hit_l[1]
            block[base + 3] = land_l[0]
            block[base + 4] = land_l[1]
        return block

    def _opponent_block(self, agent):
        opp = self._other(agent)
        return np.array([
            self._last_pre_strike_residual[opp],
            self.rally_count / self.MAX_RALLY_STEPS,
            1.0 if self._serve_agent == agent else 0.0,
        ], dtype=np.float32)

    def _trajectory_block(self, agent):
        """预测轨迹采样 6×3(局部坐标, 与动作击球点同系) + 1 维预测有效期。

        缺失沿用历史块的零向量惯例: 轨迹短于该采样时刻则填零(轨迹点永不等于
        原点, 无歧义); 不用 clamp 末点 —— 那会伪造"球停在此处"。有效期维
        既消解零填充的歧义, 又直接告诉策略预测能覆盖多久。
        """
        block = np.zeros(TRAJ_DIM + HORIZON_DIM, dtype=np.float32)
        traj = self.predicted_trajectory
        if not traj:
            return block
        n = len(traj)
        for i, k in enumerate(_TRAJ_IDX):
            if k >= n:
                break
            block[3 * i:3 * i + 3] = self._world_to_local(agent, traj[k],
                                                          is_vec=False)
        block[TRAJ_DIM] = min((n - 1) * self.SIM_TIME_STEP, HORIZON_MAX)
        return block

    def _contact_residual_block(self, agent):
        """上一拍挥拍的结果: [偏离量/容差(截断), 拍面是否碰到球]。

        策略唯一关于"上次打得怎么样"的反馈通道; 本回合尚未挥拍时填 -1 / 0。
        第二维记的是**实际有没有碰到球**, 不是"计划点有没有超容差": 容差取消
        预先改判后, 超容差本身不再是可观测事件, 碰到/没碰到才是策略要学的区别。
        """
        rec = self._last_contact_residual.get(agent)
        if rec is None:
            return np.array([-1.0, 0.0], dtype=np.float32)
        d_min, contacted = rec
        return np.array([min(d_min / self.CONTACT_MAX_DIST, RESIDUAL_RATIO_CLIP),
                         1.0 if contacted else 0.0], dtype=np.float32)

    def _record_contact_residual(self, agent, res):
        """把本次挥拍记进残差通道(供该 agent 下一拍观测, 跨集保留)。"""
        d = getattr(self, '_last_contact_dist', None)
        if d is None:
            return
        self._last_contact_residual[agent] = (
            float(d), bool(getattr(self, '_last_swing_hit', False)))

    # ==================================================================
    # Gym API(V5: 训练方 step, 对手回合内部完成)
    # ==================================================================
    def reset(self, seed=None, options=None):
        # options 走基类契约(_apply_reset_options 只重置固定目标); 主线
        # 纯零和无目标, 不消费其它 options, 但保留显式透传而非静默丢弃。
        self._apply_gym_seed(seed)
        self._clear_ball()
        self._reset_rally_robots()
        self._reset_rally_state()
        self._apply_reset_options(options)

        self._serve_agent = ('A' if self._episode_no % 2 == 0 else 'B')
        self._episode_no += 1
        receiver = self._other(self._serve_agent)
        self.ball_id = self._launch_serve_for(self._serve_agent)
        pos, _, _ = self._get_ball_state()
        self._current_swing_hit_world = (pos if pos is not None
                                         else np.array([0.0, -1.15, 1.0]))
        self._open_exchange(striker=self._serve_agent)
        self._capture_flight_row(self._serve_agent, hit=self._current_swing_hit_world)

        # 接发时机对齐 v4 训练口径: 发球分离后立即接发, 不预等球过网;
        # 飞行等待由挥拍 approach 阶段内嵌承担(approach 可达 0.7s)。
        if receiver == self.OPPONENT_SIDE:
            self._play_opponent_exchange()
            if self._point_decided:
                self._pending_terminal = (self._other(self._point_loser),
                                          self._point_outcome)
                return np.zeros(self.observation_space.shape, dtype=np.float32), {
                    'agent': self.TRAINED_SIDE, 'rally': self.rally_count,
                    'serve': self._serve_agent}
            # 对手回合后球权必须真实回到我方半台(对手挥空时防"过期球"观测)
            self._wait_ball_into_half(self.TRAINED_SIDE)
            if self._point_decided:
                self._pending_terminal = (self._other(self._point_loser),
                                          self._point_outcome)
                return np.zeros(self.observation_space.shape, dtype=np.float32), {
                    'agent': self.TRAINED_SIDE, 'rally': self.rally_count,
                    'serve': self._serve_agent}

        obs = self._generate_observation(self.TRAINED_SIDE)
        info = {'agent': self.TRAINED_SIDE, 'rally': self.rally_count,
                'serve': self._serve_agent}
        return obs, info

    def _launch_serve_for(self, server):
        """发球起点固定 +y 远端(与 v4 弹道几何一致, 不穿过任何 ready 拍),
        落点镜像到接球方半台(基础落点区间为 A 半台, 接球方为 B 时翻转到 B 半台)。

        采样用 env.np_random(受 reset(seed) 控制), 使 3 种子协议覆盖发球分布。
        """
        receiver = self._other(server)
        return self.launcher.launch_ball(mirror_y=(receiver == 'B'),
                                         rng=self.np_random)

    def _wait_ball_into_half(self, agent):
        """空转到球真正飞入 agent 半台。期间裁判持续裁决; 返回 (outcome, loser) 或 None。
        仅用于对手回合之后: 对手挥空时球权并未交出, 训练方不能用"过期球"观测。

        判据必须同时含位置与速度方向: 只看位置符号会把"刚被本方击出、仍在本方
        半台但正在飞离"的球当成已交回球权, 训练方据此挥拍的击球点必然落在
        预测轨迹之外, 被判 missed_far_from_traj —— 对手未回击本该判对手负的
        一分变成己方失分。"""
        sign = self._own_side_sign(agent)
        for _ in range(self.WAIT_MAX_STEPS):
            if self._point_decided:
                return (self._point_outcome, self._point_loser)
            self._hold_ready_all()
            self._sim_step()
            pos, vel, _ = self._get_ball_state()
            if (pos is not None and vel is not None
                    and pos[1] * sign > 0 and vel[1] * sign > 0):
                return None
        # 超时未入界也未决分: 防御性判击球方失误, 当场落定 _point_decided
        self._decide_point('hit_but_no_land', self._striker)
        return (self._point_outcome, self._point_loser)

    def _wait_point_decided(self):
        """挥空后空转物理直到裁判给出裁决(不立即判负); 超时防御性判击球方失误。

        真实规则中挥空本身不构成失分: 来球出台属击球方失误, 球权回本方
        二次落台才判接球方负。空转期间裁判持续检视物理事件, 按物理结果结算。
        """
        for _ in range(self.WAIT_MAX_STEPS):
            if self._point_decided:
                return
            self._hold_ready_all()
            self._sim_step()
        self._decide_point('hit_but_no_land',
                           self._striker if self._striker else self.TRAINED_SIDE)

    def step(self, action):
        self.step_count += 1
        self._step_legal_strikes = 0
        self._step_faulty = False

        if self._pending_terminal is not None:
            winner, outcome = self._pending_terminal
            self._pending_terminal = None
            return self._finalize_point_step(winner == self.TRAINED_SIDE, outcome)

        # 1) 训练方回球
        res = self._swing_once(self.TRAINED_SIDE, action)
        self._record_contact_residual(self.TRAINED_SIDE, res)
        if res[0] == 'fault':
            _, outcome, _, _ = res
            # 挥拍未启动(来不及/IK 失败, 或轨迹为空)与"挥空"同款: 不立即判负, 交
            # 物理续裁。对手侧同类失败本就不判分, 两侧语义在此对齐 —— 否则对手
            # 没接住的分会被判成训练方失分。
            self._step_faulty = True
            self._complete_pending_entry()
            self._wait_point_decided()
            return self._finalize_point_step(
                self._point_loser != self.TRAINED_SIDE, outcome)

        if self._point_decided:
            return self._finalize_point_step(
                self._point_loser != self.TRAINED_SIDE, self._point_outcome)

        # 训练方合法回球(拍触球且未违例): 等球过网进入对手半台或决分
        if not self._hit_happened:
            # 挥拍完成但未触球(球未到/错过, 或计划点偏出容差后照常挥拍仍没碰到):
            # 不立即判负——空转物理直到裁判裁决(球权回本方二跳才判训练方负, 对手
            # 球出台则判对手负)。outcome 仅作统计标签, 胜负由物理结果结算; 计划点
            # 超容差时沿用 missed_far_from_traj 保住既有诊断口径(FAR_ABORTS_SWING
            # 为假后它不再代表"被拒", 只代表"瞄得偏")。
            self._step_faulty = True
            self._complete_pending_entry()
            self._wait_point_decided()
            outcome = ('missed_far_from_traj' if self._last_swing_far
                       else 'missed')
            return self._finalize_point_step(
                self._point_loser != self.TRAINED_SIDE, outcome)
        self._step_legal_strikes += 1
        self._capture_flight_row(self.TRAINED_SIDE)

        # 2) 对手内部回合(对齐 v4 观测时机: 分离后立即接发, approach 内嵌等待)
        self._play_opponent_exchange()
        if self._point_decided:
            return self._finalize_point_step(
                self._point_loser != self.TRAINED_SIDE, self._point_outcome)
        point = self._wait_ball_into_half(self.TRAINED_SIDE)
        if self._point_decided:
            return self._finalize_point_step(
                self._point_loser != self.TRAINED_SIDE, self._point_outcome)

        # 3) 回合继续: 训练方新观测, 非终结
        obs = self._generate_observation(self.TRAINED_SIDE)
        if self.step_count >= self.MAX_RALLY_STEPS:
            info = self._build_info(obs, 'truncated', winner=None,
                                    truncated=True)
            return obs, 0.0, False, True, info
        reward = float(self.R_LEGAL_RETURN * self._step_legal_strikes)
        info = self._build_info(obs, 'rally_continues', winner=None)
        return obs, reward, False, False, info

    def _play_opponent_exchange(self):
        """对手一次完整回球(观测 → 动作 → 挥拍)。接发时机对齐 v4, 不等过网。"""
        if self._point_decided:
            return  # 训练方回球后裁判已决分: 不再让对手挥空拍浪费仿真
        if self.opponent_policy is None:
            raise RuntimeError('opponent_policy 未注入: P1 验证前必须设置')
        self.current_agent = self.OPPONENT_SIDE
        obs = self._generate_observation(self.OPPONENT_SIDE)
        action = self.opponent_policy(obs)
        res = self._swing_once(self.OPPONENT_SIDE, action)
        self._record_contact_residual(self.OPPONENT_SIDE, res)
        if res[0] == 'fault':
            self._complete_pending_entry()
            return
        if not self._last_swing_hit:
            # 挥了但没碰到球 = 同样没把球打回去, 上一段飞行到此结束, 须入历史
            # (与训练方 `missed` 支路同款记账)。容差不再预先改判后, 原先走
            # fault 顺带记账的那些拍现在都落到这条支路, 漏记会让观测的历史块
            # 丢掉最近一段交换。
            self._complete_pending_entry()
        self._capture_flight_row(self.OPPONENT_SIDE)
        if not self._point_decided:
            self.current_agent = self.TRAINED_SIDE

    # ==================================================================
    # 收尾与奖励
    # ==================================================================
    def _finalize_point_step(self, trained_wins, outcome):
        obs = np.zeros(self.observation_space.shape, dtype=np.float32)
        reward = (self.R_WIN if trained_wins else self.R_LOSE)
        reward += self.R_LEGAL_RETURN * self._step_legal_strikes
        if self._step_faulty:
            reward += self.R_FAULTY_STRIKE
        winner = self.TRAINED_SIDE if trained_wins else self.OPPONENT_SIDE
        info = self._build_info(obs, outcome, winner=winner)
        return obs, float(reward), True, False, info

    def _build_info(self, obs, outcome, winner=None, truncated=False):
        info = {'agent': self.TRAINED_SIDE, 'outcome': outcome,
                'rally': self.rally_count, 'winner': winner,
                'loser': None if winner is None else self._other(winner),
                'return_target_2d': [0.0, 1.0],
                'oob_dims': self._last_obs_oob,
                'truncated': truncated}
        if self._exchange_land_world is not None:
            land_l = self._world_to_local(
                self.TRAINED_SIDE if winner is None else winner,
                self._exchange_land_world)
            info['land_xy'] = [float(land_l[0]), float(land_l[1])]
        if self._exchange_legal_land_world is not None:
            # 合法落台点(与首触台点 land_xy 分开记录, 供热图统计口径使用)
            ll = self._world_to_local(
                self.TRAINED_SIDE if winner is None else winner,
                self._exchange_legal_land_world)
            info['legal_land_xy'] = [float(ll[0]), float(ll[1])]
        return info


def _make_env(seed, render_mode, opponent_policy, launch_config):
    """实际构造 env(模块级函数, spawn worker 经 partial 反序列化后可调用)。"""
    env = CompetitiveRallyEnv(render_mode=render_mode, verbose=False,
                              launch_config=launch_config,
                              opponent_policy=opponent_policy)
    env = Monitor(env)
    env.reset(seed=seed)
    return env


def make_env(seed=0, render_mode=None, opponent_policy=None,
             launch_config=None):
    """env 工厂: 返回 pickle 兼容的 partial(SubprocVecEnv spawn 可用)。

    评审修正: 原嵌套闭包工厂不可 pickle, 多进程路径必崩; 现改为模块级
    _make_env 的 partial, 对手对象(SnapshotPool, 路径序列化)可随行。
    """
    return partial(_make_env, seed=seed, render_mode=render_mode,
                   opponent_policy=opponent_policy, launch_config=launch_config)