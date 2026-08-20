# V2 复现规格书 — DeepMind 乒乓球 RL 系统(纯仿真)

> **依据**: [reference_deepmind_pingpong_rss2023.md](reference_deepmind_pingpong_rss2023.md)(论文技术事实 + 参数表, 下称 **REF**), 本文只写"怎么在本地 pybullet 里忠实复现", 不复述事实。
> **范围**: 仅 **[仿真]** 部分 —— 20Hz 流式决策 Gym 环境 + BGS 训练器 + 消融实验台。感知/真机/抛球机/安全模拟器(硬件)全部排除(REF §4/§5/§2)。
> **状态标记**: 🔶 待定(需拍板) / ✅ 已定 / ⚙ 实现细节。
>
> 配套: 源文档 `Robotic_Table_Tennis_RSS2023.pdf`(同目录); V1 参照系 `archives/arch_v1_single_arm/`。

---

## 1. 目标与验收口径

- **复现目标**: 在纯仿真中, 用论文口径(状态机、奖励、延迟建模、BGS)训练出"回球任务"策略, 训练达标线 **≥97.5% 最大奖励**(REF Table IV 口径)。
- **验收指标**(与论文同口径):
  - 单模型评估 = **50 集平均奖励**(回球任务, 最大 2.0);
  - 训练质量 = **10 个独立种子中≥97.5% 达标的比例**(论文基线 ≈70%);
  - 消融可用性 = 复现 §III-A 的"延迟/分布/噪声/物理参数"四组对比(可作为零迁移研究的仿真侧镜像)。
- ⚙ **solve 阈值决议(2026-08-19/08-20)**: 训练内 solve 判定与评估统一口径 —— `solve_threshold = 1.95`(**2.0 评估满分 × 97.5%, 只算 hit+land**)。原 3.9 为 4.0 满分 × 97.5%(含限值/负项组件), 与"50 集评估只看 hit+land"错位: 限值满分但没击球 → 训练内高评估低; 击球好但挥拍野 → 永远够不到 3.9。**判定语义(2026-08-20 落地)**: solve 判定由"批量扰动事件奖励峰值"改为**纯 θ 评估钩子**(每 `eval_every` 迭代, 不扰动跑 `n_episodes_eval` 集, 事件奖励**均值** ≥ 1.95);批量扰动峰值 `event_best` 只作日志。修因: 峰值判定在探索早期(σ=0.025 下数百扰动点 × m 集)总有个别点蒙中 hit+land → iter 1 即误判 solved(探路 §3.3)。
- **里程碑**:
  - M0 环境骨架: 状态机 + 奖励 + 20Hz step, 随机策略可跑, 物理一致性测试通过。
  - M1 单步学击打: BGS 达到"接触率>95%"的局部最优(论文提到的两个卡点之一)。
  - M2 回球任务 solve: ≥97.5% 达标种子 ≥7/10(BGS 超参 Table IV 直达, 不做花哨调参)。
  - M3 消融台: 延迟/分布/噪声/物理参数四组可一键重跑。
  - M4(可选)任务空间 5D 动作 + 目标化(targeting)任务。

## 2. 目录与命名(遵循主树 README 的 V2 约定)

```
robot-hitting/
├─ src/v2/                      # V2 包(新命名, 不碰档案区)
│  ├─ ball.py                   # 球动力学: 风阻 0.47 固定; Magnus 默认关闭(可选开关)
│  ├─ state_machine.py          # 语义状态机(config 驱动)
│  ├─ rewards.py                # Reward API + 组件注册表(~20 个现役组件)
│  ├─ done_manager.py           # 终止条件(config 驱动)
│  ├─ observation.py            # obs 格式化(8 帧历史窗口, dict 空间)
│  ├─ latency.py                # 三组件延迟采样 + 插值缓冲
│  ├─ referee.py                # 仿真内"裁判": 接触事件判定、高置信过滤
│  ├─ env.py                    # GoogleV1Env(gym.Env, 20Hz 流式决策)
│  ├─ bgs.py                    # BGS 训练器(公式 1/2 全实现)
│  ├─ configs/                  # yaml: 任务/状态机/奖励/终止/球分布/延迟
│  └─ assets/                   # 从档案区复用的 URDF(拷贝, 不引用档案区路径)
├─ train_bgs_v5.py              # 薄启动器: BGS 主训练
├─ train_sac_v5.py              # 薄启动器: SAC 对照(REF 论文支持 SAC)
├─ eval_v5_return.py            # 回球任务评估(50 集/模型, 批量种子)
├─ eval_v5_studies.py           # §III-A 四组消融一键重跑
├─ runs/googlev1_<阶段>_<日期>/ # 权重与日志(arch2 名 = googlev1, 入库口径见主树 README)
├─ tools/                       # 校准/可视化工具: viz_ball_distribution.py + calibrate_serve_frame.py
└─ docs/  (本系列文档)
```

**命名决议(2026-08-18)**: env 类名 = **`GoogleV1Env`**; runs 前缀 = `googlev1_`。

**复用 V1 资源**(从 `archives/arch_v1_single_arm/` 拷贝, 不改其身): 机器人与桌面 URDF(`urdf/`)、RobotController(IK/位姿解算, 8 关节)、TableLoader/RobotLoader(spawn 与高压物理引擎参数)、TrajectoryCalculator(可选: 论文无轨迹预测输入, V2 默认不用, 留作对比实验)。**不引用档案区的 python 包路径**(保持两个架构互不依赖)。

🔶 ~~待定 1~~ → **已定(2026-08-18)**: env 类名 **`GoogleV1Env`**, runs 前缀 `googlev1_`。

## 3. 仿真时钟与 step 结构

- ✅ **策略 tick = 40Hz**(env.step 每 25ms 一次; 论文探索 20–100Hz 效果差别不大, 2026-08-19 决议取 20Hz 降算力, **2026-08-20 决议提升至 40Hz**——控制频率提高, 更贴近论文中高位, 代价是决策算力 ×2)。
- ⚙ 物理子步: pybullet `setTimeStep` 取 **1/1000s**, env.step 内推进 50 个子步; 若接触稳定性不足(拍-球穿透), 降到 1/2000。V1 用 1/240 单步, **不复用**(V1 是 240Hz 结算, V2 需要子步内稳定接触)。
- ✅ **episode 上限 80 steps**(2.0s; 40Hz 下与论文 100Hz×200 步 = 2.0s 语义对齐; 随机策略实测平均 ~45 步即终结, 上限不截断合法回合)。
- ⚙ 每 episode: 采样球初始条件(分布见 §7) → StateMachine 进入 P1_LAUNCH; reset 时机器人回默认位姿。
- ⚙ 实机"step 节流/多进程"概念(REF §5)纯仿真不需要; 但 **Referee 接触事件独立判定节奏**保留——下沉到 1ms 物理子步检测、按 env.step 聚合上报(§7 域随机化修复注)。

## 4. 状态机(StateMachine)

- ✅ 状态集(REF §3.2): `P1_LAUNCH, P1_TABLE, P1_PADDLE, P1_NET, P2_TABLE, DONE_P1_WINPOINT, DONE_P1_LOSEPOINT`。
- ⚙ 事件集(REF 附录 F): `TABLE_ARM, TABLE_OPP, PADDLE_ARM, NET, GROUND, TABLE(机器人接触), STAND`。
- ✅ 迁移表用 **(state, event) → next_state** 三元组 yaml 声明; 换任务=换 config。
- ⚙ 裁判实现: 每 **1ms 物理子步**用 pybullet `getContactPoints()` 扫描球与 table/robot/net/ground 的接触(下沉原因见 §7 域随机化修复注);
  - 过滤: 同事件**连续多步被触发才确认**(参照论文"简单启发式+最近点阈值", 防 1000Hz 子步抖动); 阈值参数进 config。
  - `P1_NET`: 球在拍击之后与网接触(先网后台的 WINPOINT 序列靠此事件区分)。
- ✅ 终点判定: `DONE_P1_*` 后 env 返回 done=True; 所有未达 WINPOINT 的路径 → LOSEPOINT。
- ⚙ **done 不等同于 state_machine 终止**: DoneManager 单独持有"球出界/机器人碰撞/超时"等条件(REF §3.1), 与状态机并列生效。**碰撞软惩罚决议(2026-08-20, round3 塌缩实证)**: 碰撞触发步仅 -1、**不即刻 done**(硬 done 会拦腰截断挥拍轨迹使正例不可达, round1-3 皆因此冻结在"零触球静止"); 只保留"持续碰撞 ≥ 20 连续步(0.5s, `collision_grace_steps`)的兜底终结 + 固判负"(防无自碰 flag 物理下永久互穿)。

## 5. 奖励(RewardManager, 忠实 Table V)

- ✅ **已落地(2026-08-18)**: `rewards.py::RewardManager` + `configs/rewards_return.yaml`(组件权重/限值单一真相源)+ env 管线(`_joint_states`/_robot_collision 探针, done 步 `finish_episode()` 结算增量计入该步奖励)。
- ✅ 全部组件按 REF §8 实现, 组件名+权重写在 yaml。
- ✅ 各组件语义(逐条标注 V2 实现口径):

| 组件 | 实现口径 | 取值范围 |
|---|---|---|
| hit_ball | 状态机首次进入 P1_PADDLE 的**事件触发 step** 结算 +1 | 0..1 |
| land_ball | 进入 P2_TABLE 时 +1(含先 NET 后落台的 WINPOINT 序列) | 0..1 |
| velocity_penalty | 每步计算"超 vel 限的 (关节数×步数) 占比", 取 `1 - 占比`, 与 0.4 上限对齐 | 0..0.4 |
| acceleration_penalty | 同上, acc 限 | 0..0.3 |
| jerk_penalty | 同上, jerk 限 | 0..0.3 |
| joint_angle_penalty | 关节角越限(减去小缓冲)占比 | 0..1 |
| bad_collision | 机器人自碰撞或与台面碰撞: 触发步 -1(**软惩罚, 2026-08-20**: 不即刻 done; 持续 ≥20 连续步才兜底终结并固判负) | -1×步..0 |
| base_rotate_backwards | base 关节位置 < -2.0 每步 -1 | -1×步..0 |
| paddle_height | 拍心 < 台面+12.5cm 每步 -1 | -1×步..0 |
| multi_joint_penalty | 多关节协同乱动(附加, 默认开 w=0.02): 归一化速度 u=|v|/vel_lim 降序, 免罚前 3 个, 剩余第 4..8 名的 u 求和 ×w, 每步 | -w×Σ..0 |
| paddle_orientation | 拍面朝向(附加, 默认开 w=0.5, 2026-08-20): 黑胶朝外法向与 +y 夹角 >45° 按线性缺口 `-w×max(0, 0.7071−n_y)` 每步; 锥内 0, 越偏越重, 边界连续; 评估口径不受污染 | -w×(1+0.7071)..0 |

- ✅ 限值数组(REF Table V, 8 DOF; 原文速度列只给了 7 个值 → **速度第 8 关节取 14.5, 并在 config 注释"待验证"**):

  ```yaml
  velocity_limits: [1.0, 2.0, 4.5, 4.5, 7.6, 10.7, 14.5, 14.5]   # m/s (第8项为推断)
  acceleration_limits: [0.2, 0.2, 1.0, 1.0, 1.0, 1.5, 2.5, 3.0] # m/s²
  jerk_limits: [0.92, 0.92, 1.76, 0.9, 0.95, 0.65, 1.5, 1.0]    # m/s³
  ```

- ✅ 奖励合计上限 4.0(仿真口径)/2.0(评估口径, 只用 hit+land)。
- ⚙ **附加奖励开关**(REF 附录 I): `toward_opponent_bonus`(朝对方台击球且越近网越高)——M4 才启用, 默认关。
- ⚠ **限值型惩罚在降频下的口径漂移**: 限值型按"超限步数占比"结算(与步长无关), 但每步代表的**实际时长**变了——40Hz 每步 25ms, 是 100Hz(10ms)的 2.5 倍。同样的速度/加速度摆动, 超限**步数**不变, 但物理上超限的**实际时间**放大了 2.5 倍 → `frac = 超限步数/总步数` 口径下惩罚反而**更宽容**(每步超限"少扣")。2026-08-19 曾以 20Hz(5×)记录, **2026-08-20 决议提升至 40Hz 后漂移减半但仍非 100Hz 语义**; 若要严格对齐, 需按时间加权(超限时长/回合时长)。已记录, 暂不处理。

## 6. 观测与动作空间

### 6.1 观测(8 帧历史, dict 空间)
- ✅ **已落地(2026-08-18)**: `observation.py::ObservationBuilder` —— 每 env.step 结算时刻入窗一帧 `[ball_pos3, ball_vel3, joint_pos8, joint_vel8]`(22 维), 滚动 8 帧; warm-up 前 7 帧补零(因果卷积零填充语义)。帧源语义见下方延迟注入(默认开, P1 真值语义即 `latency=False`)。
- ⚙ **归一化归属决议(2026-08-18)**: 观测归一化统计(mean/std)**归属 BGS 训练器侧**(§8.1.6), observation.py 只出原始帧 —— 训练器可按需包一层 Normalizer, env 侧不掺状态。
- ✅ 仿真内取真值(无感知管线; REF §4 排除)。
- ⚙ 观测 dict:

  ```python
  obs_spec = {
    'ball':         Box(low=-inf, high=inf, shape=(6,)),    # pos3 + vel3
    'joint_state':  Box(shape=(16,)),                       # 关节角8 + 关节速度8
    # 8 帧历史: 每帧由 'ball' 与 'joint_state' 在时间维叠出 (8, 6)/(8, 16)
    # 任务空间变体: 'ee_pose' 形状 (5,): pos3 + 法向(roll,yaw) 代替 joint_state
    'target': M4 目标化任务时才启用(2D 目标点, 每 episode 随机)
  }
  ```

- ✅ **延迟注入已落地(2026-08-18, P2)**: `latency.py::DelayService` + `configs/latency_default.yaml`——
  - **观测延迟**: 每 step 结算帧入 64 帧历史缓冲(deque), 策略读回 `t - τ` 处**双帧线性插值**(窗越界 clamp 端帧); ball 与 joint 分别按各自 τ 采样;
  - **动作延迟**: `env.step` 把速度指令按到期时刻 `t + τ_action` 排队, 1ms 物理子步循环到期下发(`due_action` 取同期最新一条)——对应论文"指令晚到 71ms 才到达执行器";
  - **τ 采样**: 每 episode 开头按高斯采样一次、clamp ≥0、整集固定(同 seed 可复现); `latency=False` 环境参数保留 P1 真值语义(观测=最新帧, 动作下一子步下发)。

### 6.2 动作
- ✅ **默认: 关节空间 velocity 控制**, 8 维, 每 25ms 一个目标速度(40Hz)。
- ⚙ 执行(2026-08-20 改): `GravityCompensatedServo` 混合实现——每子步 vc 马达(target=软限位过滤后目标速度, F=URDF effort) + `calculateInverseDynamics(q,v,0)` 重力补偿扭矩叠加, 取代纯 `VELOCITY_CONTROL`。速度指令语义不变(对应论文 EGM 语义; V1 的 PD 位置式 `set_joint_positions` 不复用)。**改因**: 纯 vc 零目标时臂重力下坠(j4-j7 0.8s 坠 0.024-0.035 rad); 纯 `TORQUE_CONTROL` 不切断 vc 马达会被默认马达钉住、且纯扭矩速度环无阻尼发散。⚠ 控制物理口径与旧版不同, 训练/评估对比旧结果时注意。
- ✅ **任务空间变体(M4)**: 5D(pos3 + 法向2)位置式动作 → IK → 关节速度; 加上限 bounding cube 安全约束(REF §6.1)。
- ✅ **动作缩放决议(2026-08-18)**: 策略输出 a ∈ [-1, 1]^8 → 目标速度 `vel_j = a_j × vel_limit_j`(vel_limit 取 §5 限值数组); 满量程即关节限速, 归一化与奖励限值自洽。配置项 `action_scale_mode: per-joint-limit`。

## 7. 球分布、噪声与域随机化

- ✅ 初始条件采样: 每 episode 从各分量 [min,max] **均匀采样**(初速 xyz + 起点 xyz 共 6 维), 数值直接用 **REF §16.1 Table VII "Thrower(baseline)" 列**(无需占位/校准; 与 V1 坐标同构: 起点 y>0, 落点 y<0 在机器人侧台内近网)。medium/wide/tiny/thrower2 档同表即成消融输入(§12)。
- ✅ **velocity_offset 档已落地(2026-08-18, P2)**: 论文正文定义"仅把 y 速度整体平移、与基线 vy 直方图脱节(disjoint)", Table VII 无此列数值 → **工程决议**: vy 平移 **+0.8 m/s**(变慢, 与基线完全不重叠); 起点 z 同步抬升 **0.05m** —— 等效"抛球机改轮速时同机构调出射角"(vy 慢 → 过网飞行时间拉长 → z 下降更多, 不抬 z 则过网失败率 ~2.5% 且拒绝采样按 vel_y 硬截断、破坏分布形态)。实测 12 seed 零重采全有效(`test_velocity_offset.py`)。
- ⚙ **采样形状校准项(P1 落地时拍板)**: `tools/viz_ball_distribution.py` 自检显示——箱内**均匀**采样时仅 ~45% 模拟落点在论文落点包络内; **截断高斯**居中聚拢显著改善。**P1 已落地(2026-08-18, 球 2.7g 质量修正后重校准)**: σ=箱宽/10(`ball.GAUSS_SIGMA_DIV`, 3.31g 旧质量下为箱宽/7), 实测落点包络内比例 **87.9%**(n=298, 2.7g@div=10; 残差为落在包络外但仍在台内的物理有效发球——与拒绝采样共同作用后回合级坏球率 0)。采样器 `shape: {uniform, gauss}` 可配, 消融档用 uniform 复现论文字面口径。
- ⚙ **坐标对齐结论(2026-08-18, `tools/calibrate_serve_frame.py` 实测)**: Table VII 按"z 相对台面"直接投进 V1 场景——发球从 +y(对方侧台后)过网落在 −y(机器人侧近网), **轴系天然对齐, 无需旋转/互换**(V1 机器人即在 y=-2.5)。
- ✅ **发球有效性三准则(2026-08-18 pybullet 实测 200 球, P1 已全部落地)**:
  1. **坏球语义**: 采样直接落地的发球里, 过网时球心低于"网顶+球半径"的占 **4%**(高斯 σ=箱宽/5 时)。真实抛球机不可能射出这种球(轮速机构使 vy/vz 相关) → `env.reset` 已做**拒绝采样**: 预滚临时球到首个接触事件, 仅"首触本侧台(TABLE_ARM)"通过, 过网失败/坠地/首触对方台一律重采(坏球事件不得泄漏进真实回合, 预滚前后裁判锁存双清), 与论文"抛球机天然 100% 过网"对齐;
  2. **σ 收紧指标(准则 2)**: 校准目标"过网失败率 ≤1%" → 2.7g 质量修正后 **σ=箱宽/10** 实测 **0.00%**(n=300, div=8 压线 1.00% 弃用)达标; 重采上限 10 次, 全坏兜底接受末样本(联合概率 ~0 不可达);
  3. **网碰撞检测(准则 3)**: 240Hz 下 6-7m/s 球速每步前进 ~3cm > 网片厚度, 实测穿网无碰撞 → 已确认 **1ms 子步(7mm/步 < 网厚 2cm) + 球体 CCD(`ccdSweptSphereRadius=0.02`)** 下正击网(NET)事件可靠触发且不穿网——`test_env_serve.py::test_net_collision_at_serve_speed` 物理验证(6.5m/s 正击网 → NET + 0.3s 内不透穿)。
- ⚙ 校准工具链(Table VII 数值单一来源 = `tools/viz_ball_distribution.py::DISTRIBUTIONS`):
  - `viz_ball_distribution.py`: 解析估算(风阻积分) + Fig.15 风格图(直方图×3 + 起点/落点散点 + 包络框); `--sigma-div` 覆盖 σ(校准用);
  - `measure_serve_validity.py`: pybullet 实测首触事件分布(坏球率验收口径, `--sigma-div` 校准用, `serve_check=False` 关拒绝采样);
- ✅ **域随机化已落地(2026-08-18, P2, rest 组合补偿 P3e)**: `domain_random.py::DomainRandomizer` + `configs/physics_default.yaml`(REF **§16.2 Table VIII "Tuned" 列**入库)——台面/拍面 **rest 1.0±0.15 有效 e≈0.84**(pybullet 组合补偿: 两体 0.9×0.9 实测仅 0.59、≤0.55 消零, 1.0×1.0→0.842≈论文 0.9 语义, 见 `docs/probe_cold_start_report.md` §2)每 episode 高斯采样、整集固定(clamp [0,1], 防能量增益); 固定项(台面摩擦 0.2、拍面 80g)一并 changeDynamics 落地; `randomize=False` = 应用随机项**均值**(保留论文基线物理; 2026-08-18 前为"URDF 原值"=台 rest 0 零反弹, 语义已纠正)。⚠ **连带修复(2026-08-18)**: 恢复系数 0.9 使球触台成为锐利冲击(contact lifespan 可短于 10ms), 10ms 聚合的裁判检测漏掉 TABLE_ARM 上升沿 → 接触判定下沉到 **1ms 物理子步**(referee.step 幂等, 上升沿锁存语义不变; 20Hz 策略节拍下 50ms 聚合更会漏, 该下沉成为必需)。
- ❌ **观测噪声: 未实现(2026-08-19 决议暂不做)**。论文口径 = 球位置加零均值高斯(REF §4, 论文消融含 ±4cm 基线; 原计划默认 σ=0.02m, 每组件可独立配)。当前训练/评估均为**真值观测**(关延迟后即 P1 真值语义); 论文"噪声零均值鲁棒"等结论(§12 noise 消融档)无法复现, **noise 消融档一并挂起**。若后续要开, 位置在 `env._build_obs` 球位置加噪 + config 配 σ。
- ✅ 球动力学: 风阻 0.47 固定; **Magnus 默认关闭**(REF §3.5); `config.magnus_on: false` 预留附录 I 实验开关。⚠ **2026-08-18 物理对标发现**: 归档 URDF 球质量 3.31g ≠ 论文 2.7g(V1 遗留) → `BALL_DYNAMICS` 含 `mass=0.0027` 于 spawn 时覆盖, 测试锁死。
- ⚠ **机器人初始位姿小扰动: 未实现**。REF 附录 H 提到的 "small perturbations to the robot's initial starting position" 目前未落地——`env.reset` 仅按 `robot_return.yaml initial_joint_pos` 固定回位(2026-08-19 标定姿态), 无每 episode 随机扰动; 论文口径的位姿扰动是鲁棒性来源之一, 当前训练对该扰动敏感度未知。

## 8. BGS 训练器

### 8.1 算法(忠实 REF §7.1)
- ✅ **核心已落地(2026-08-18, P3a)**: `bgs.py`(纯 numpy, 不依赖 env)——`BGS` 类 + `orthogonalize` + `RunningNormalizer`; 超参默认值=Table IV(N=200/m=15/k=60/σ=0.025/α=0.00375)。实现注: 正交扰动=修正 Gram-Schmidt+单位化(论文未给细节, N≤d 要求显式断言, 论文 d≈27k>>200 天然满足); σ_R=全部 N 方向差分奖励标准差; 精英按 R⁺−R⁻ 差分选择(论文改良点)。
- **toy 验收注(2026-08-18)**: BGS 可达精度受方向重采样采样噪声限制(波动 ∝ α, 实测 α=0.025 时 32 维二次函数残差 ~初始 0.4%); 精英截断只沿差分正方向修正 → 方向必须每迭代重采样(算法语义, 非缺陷)。正交化仅对 N≤d 定义(数学必然, 测试锁定 ValueError)。
1. 参数 θ 摊开为一维向量(策略=Box 权重, 见 §9);
2. 每迭代采样 **N=200 个标准正态方向** δ_i;**两组互为正交**(正交采样改良: 对 δ 做 Gram-Schmidt 正交化);
3. 每个方向做 **m=15 集 rollout**(正方向 θ+σδ, 反方向 θ-σδ), 各取平均 → R⁺_i, R⁻_i;
4. **差分精英选择**: 按 (R⁺-R⁻) 排序取 top k=60;
5. 更新: θ += α/σ_R · Σ_elites (R⁺-R⁻) δ_i;
6. 观测归一化(state normalization: 全程跟踪 mean/std, 与 V1 VecNormalize 同思路但独立实现)。

### 8.2 训练工程
- ✅ **rollout 适配层已落地(2026-08-18, P3c)**: `rollout.py` —— obs dict(8 帧窗)→ `obs_vec` 展平 176 维(**逐帧 [ball|joint] 布局**: 先按帧拼 (T,22) 再展平, 全窗分段拼接会被 reshape 错排——P3c 实测发现并修正)→ RunningNormalizer(§8.1.6) → PolicyNet.act → 8 维动作直入 env.step。`RolloutWorker`(常驻 env+net, `evaluate(θ, n)` = 设定一次 θ 连续 n 集, 每集独立 reset, 同 base 同 θ 同结果); 单进程形态即 P3d multiprocessing 池的 worker body。
- ✅ **训练循环已落地(2026-08-18, P3d)**: `trainer.py::BGSTrainer` + 顶层 `train_bgs_v5.py` CLI + `configs/train_bgs_default.yaml`(Table IV 默认/N/k/σ/α)——
  - BGS 拆出并行构件: `sample_directions()` + `perturbation_points()`(2N 扰动点批) + `update_from_diffs()`(差分/精英/更新, 公式 2), `step()` 与之等价(测试锁死);
  - 并行: multiprocessing.Pool + spawn 兼容(`_init_worker` 每进程常驻 RolloutWorker), 任务=单扰动点 m 集, 返回值=(奖励均值, 观测统计), 主进程 `RunningNormalizer.merge` 合并(§8.1.6); 求值器可注入(测试/toy 无池路径);
  - **环境口径决议(2026-08-19)**: `train_bgs_default.yaml` 新增 `env:` 段(透传 RolloutWorker → `GoogleV1Env`), **默认关延迟注入(`latency: false`) + 关域随机化(`randomize: false`)**——简化先行降机器要求; 论文口径(开/开)保留为消融台对比(§12), env 构造默认值本身不改(测试/工具仍走论文口径)。
  - 检查点每迭代 `ckpt_{iter}.npz`(θ+归一化统计+solve 标记), solve=**纯 θ 评估钩子事件奖励均值** ≥1.95(`ckpt_solve.npz`, 见 §1 语义决议), `train.jsonl` 逐迭代; CLI 支持 `--config/--workers/--n-iterations/--resume/--name`。
  - **冒烟实测(2026-08-18)**: workers=2 真实 env 2 迭代跑通(2.0 奖励=静止策略限值结算, 方向差分=0 → 无梯度信号, 即 P3e 的 cold-start 量化起点)。
- ✅ **PPO 训练入口(对照算法, 2026-08-20 落地)**: `src/v2/gym_env.py`(sb3 PPO MlpPolicy, n_steps=256 batch=128 n_epochs=8 lr 3e-4) + 监管启动器 `train_ppo_supervised.py`——内置 **Windows 双 OpenMP 单线程防御**(round2/2b 40-70k 步概率原生崩溃 exit 139 的根因: torch libiomp5md 与 numpy OpenBLAS 互踩内存; round2c 单线程化 80k 步完整跑通, 已在 gym_env 顶部 `os.environ.setdefault` 固化); `--save-every` 周期存盘 `checkpoints/ppo_{steps}.zip` + `latest.zip`(SIGSEGV 进程内捕不到, 由监管父进程检测非零退出且无 `DONE.txt` 后自动 `--resume latest.zip` 重启, run 目录/TensorBoard 不变); runs 目录统一 `googlev1_ppo_{hz}hz_{ts}_{name}` **标注决策频率**(权重频率错配 = 直接失效)。**延迟/域随机化默认关**(2026-08-20 决议: 先聚焦"碰撞判定 + 稀疏奖励"下能否学出接球; `--latency --randomize` 显式开启论文口径, 留作消融对比; 自碰撞判定保持常开)。
- ✅ 并行: 3000 集/迭代, 用 multiprocessing 池(每 worker 一个独立 pybullet DIRECT 实例 + 种子); worker 数进 config(GPU 无关, CPU 并行)。
- ✅ 检查点: 每迭代保存 `ckpt_{iter}.npz`(含 θ、归一化统计); **"solve checkpoint"**: 纯 θ 评估钩子事件奖励均值 ≥ 1.95(§1 评估口径)时打标记——供评估口径用(REF §11: solve checkpoint 平均略优于 10k 末)。
- ✅ 日志: 每迭代记录 mean/median/elite 奖励、solve 状态 → `runs/googlev1_bgs_<日期>/train.jsonl`。
- ✅ 评估钩子: 每 500 迭代跑 1 次"50 集/模型"纯评估(不引入 rollout 噪声)。
- ⚙ **termination 每秒**: 论文"训练 10k 迭代"≈ 60M episode — 纯仿真本地按机器预算折算: config `n_iterations=10000` 但允许 `--steps-budget 手停`; 里程碑以训练质量口径(§1)而非绝对步数验收。**吞吐(2026-08-19, commit 5c198b3)**: worker 去 torch(PolicyNp numpy 前向)+ 单 BLAS 线程后 24 worker 实测 ~29 集/s, 全配 6000 集/迭代 ~3.5 分钟(此前 21 分钟, 瓶颈=每进程 torch ~1GB + BLAS 超订)。

### 8.3 与 SAC 对照
- ✅ `train_sac_v5.py`: 用 sb3 SAC + 同一 env(obs 摊平为 Box), 参数对齐 V1 的 `launch_config` 风格——论文结论支持 SAC 也能学, 对照用于验证"训练质量 70% 达标"的结论是否算法无关(REF §7 说明支持 PPO/SAC)。

## 9. 策略网络

> 先回答一个定位问题: **CNN 就是策略本体**——在"8 帧历史 → 20Hz 关节速度指令"这条唯一的感知-决策通路上, 它就是唯一函数(感知 CNN 是另一回事, 已随硬件排除)。BGS 优化的一维参数向量 θ 就是这个 CNN 的权重摊开。

- ✅ **关节空间主策略**: 因果门控膨胀 CNN(gated dilated CNN), 3 层 1D 卷积, 参数预算 ≤5k(论文原文 ~1k; torch 实现留余量)。
- ⚙ **具体结构(方案, 待你确认后定稿)**:

  ```text
  输入        x ∈ R^(T=8, C=22)      # 每帧: ball_pos3 + ball_vel3 + joint_pos8 + joint_vel8
  层1         causal dilated conv1d(22→32, k=3, dilation=1) + gate
  层2         causal dilated conv1d(32→32, k=3, dilation=2) + gate
  层3         causal dilated conv1d(32→32, k=3, dilation=4) + gate
  池化        取最后一帧(或 GlobalAvgPool)
  输出头      Linear(32→8) + tanh               # 归一化关节速度 ∈ [-1,1] → §6.2 映射
  gate 定义   gate(h) = sigmoid(W_g h) ⊙ ELU(W_u h)     # GRU 式门控, 参数最省
  激活        时序堆叠前每层过 LayerNorm(通道维); 输入帧先做观测归一化(§8.1.6)
  参数预算    ~22×32×3×2 + 32×32×3×2×2 + 32×8 ≈ 1.6k 参数   ✅ 落在 ~1k 量级
  ```

- ✅ **已落地(2026-08-18, P3b)**: `policy_net.py::PolicyNet`, 结构与上式一致; **参数预算勘误**: 上式公式按各 conv 的 W/U 双支分别计入实为 **15144 参数**(22×32×3+32 + 3×2×(32²+32) + 2×(32²×3+32) + 3×32×2 + 32×8+8), 文中 "1.6k/~2k" 系草稿期笔误, 与论文 27k 检测网络同量级, BGS 扰动维 d=15144>>N=200 满足正交前提。实现注: 因果 pad 用手动左侧 pad(Conv1d 不支持非对称); 参数展平按显式 `_PARAM_ORDER`(13 张量), 与 forward 计算序一致, 全零初始化 → 中性零动作; torch CPU 确定性前向。
- ✅ **BGS 作用于全参数向量 θ**: ~15.1k 维, ES 完全可行(论文本身就用 ES 训 1k 网络; 这套方案的扰动维度/迭代成本与之同量级)。
- ✅ 大型对照(M4 可选): 2 层 LSTM + FC(13M 级)验证小网络有效性。
- ✅ **gated 细节决议(2026-08-18)**: 选项 A —— `sigmoid(W_g h) ⊙ ELU(W_u h)` 门 + LayerNorm; 卡收敛时再切 B 对照。

## 10. 配置单一真相(yaml)

```
configs/
├─ task_return.yaml      # 状态机迁移表 + 事件阈值
├─ rewards_return.yaml   # 组件名:权重
├─ done_return.yaml      # 终止条件
├─ ball_baseline.yaml    # 球分布 + 噪声 + Magnus 开关
├─ latency_default.yaml  # 五组件 μ/σ(REF Table I)
└─ dr_default.yaml       # 恢复系数/摩擦/初始扰动默认
```

无硬编码魔法数(平台例外见 §5 注释); **组件注册表** `rewards.py::REWARD_REGISTRY` 仿 V1 的 `OUTCOME_KEYS` 单一真相源做法。

## 11. 测试与回归

- `src/v2/tests/test_physics_parity.py`: 球轨迹与解析解对标(风阻 0.47 的两条 1D 闭式解: 竖直自由落体 tanh / 水平纯减速 log, 1s 内偏差 <2cm); **归档 URDF 球质量 3.31g ≠ 论文 2.7g → 运行时 changeDynamics 覆盖 + 测试锁死**(2026-08-18 物理对标发现并修复)。
- `test_state_machine.py`: 每条 (state,event) 路径含 WINPOINT 两条序列 + 全 LOSEPOINT 序列的确定性测试。
- `test_rewards.py`: 组件上下界、总上限 4.0(完美回合合成用例)、评估口径 2.0、限值数组正确性(acc/jerk 与 vel 单一真相源)、角缓冲、负项累计、坏碰撞单次扣费。
- `test_observation.py`: 8 帧滚动窗平移/淘汰、warm-up 零填充、帧拼接、无机器人补零、env 级形状与有限性。
- `test_latency.py`: τ 采样确定性(同 seed 复现/跨 seed 变化)、观测读回=双帧历史插值+边缘 clamp、ball/joint 延迟独立、动作按 τ_action 到期子步下发、关延迟立即生效、开延迟整回合冒烟。
- `test_domain_random.py`: Table VIII Tuned 数值入库、episode 级采样确定性、应用落到台面/拍面物理体(rest/摩擦/质量)、关随机化保留 URDF 原值、无机器人跳过拍面。
- `test_velocity_offset.py`: 分布档=基线派生(vy 平移+0.8、z 抬升 0.05、余四维原样)、与基线 disjoint、采样可复现、12 回合约 0 重采全有效、过网不触网。
- `test_bgs.py`: 超参表锁存(Table IV)、正交化单位正交+确定性+N>d 显式报错、更新公式(2)单步精确锁存(注入方向)、32 维二次 toy 收敛(确定性可复现)、非凸曲面改善冒烟、RunningNormalizer 统计/恒等。
- `test_policy_net.py`: 参数计数 15144 精确锁存(公式推导)、θ 展平往返+顺序锁存、零 θ→零动作、确定性前向、tanh 界、单/批形状、单层 causal 因果性(脉冲零泄漏)、**有限差分方向导数 vs 解析梯度**(P3b 验收金标准, 3 方向 ±1.5%)。
- `test_rollout.py`: obs 展平帧序逐帧布局、零 θ 账目/终局、同 seed 同奖励、归一化接线精确对账(首步输入=原始−当时统计)、延迟/域随机化透传与关闭、20 集冒烟。
- `test_trainer.py`: BGS.step 与手动并行路径等价(重构不变性)、扰动点批布局、toy trainer 全链路(迭代/日志/检查点/统计合并/续跑)、solve 机制(常数奖励)。
- pytest 全绿基线:**118 个测试**(2026-08-18, **P3d**: 训练循环+并行 rollout); 新增组件必须带测试(仓库 V1 已有此习惯)。

## 12. 消融实验台(§III-A 仿真侧镜像)

`eval_v5_studies.py --study {latency|ball_dist|noise|physics}` 每档 10 种子:
- **latency**: 0% / 20% / 50% / **100%(基线)** / 150%(含训练质量对比, 论文: 0-20% 训练质量 40%);
- **ball_dist**: tiny / baseline / medium(+25%) / wide(+100%) / velocity_offset(与基线某维脱节);
- **noise**: ⏸ **挂起(2026-08-19 决议暂不做观测噪声)**: 0cm / ±4cm(基线) / ±8cm / 非零均值[0,8]cm(论文: 4cm 偏置 → -36%);
- **physics**: tuned(基线) / 台面不随机化 / 球R+2% / 台R+8% / measured。
- 产出: 每档 `runs/googlev1_study_<名>/` 下 10 模型轨迹 + 汇总表(训练质量 % + 达标模型 50 集均分)。⚠ 无真机, **零迁移轴不成立**, 报表列"训练质量 + 仿真内评估"两项, 对应论文 Fig.12 而非 Fig.5。

## 13. 分阶段落地计划(建议顺序)

| 阶段 | 内容 | 交付判定 |
|---|---|---|
| M0.5 | ✅ 已完成(2026-08-18): `src/v2/` 骨架 + 裁判(接触事件三分类+上升沿锁存)+ 状态机(config 驱动)+ 全套测试 | 29 测试全绿: 2 条胜利序列/11 条失利序列/回退规则/终态保持/config 完整性 + 裁判五类事件物理测试 + env 冒烟(发球→事件→终局闭环) |
| P1 | ✅ 已完成(2026-08-18): `src/v2/` 骨架——时钟/状态机/裁判/拒绝采样/奖励/观测/球物理, 真值无延迟 | 随机策略冒烟 + **69 测试全绿** = M0 达成(剩 §11 之 P2 期延迟/分布测试) |
| P2 | ✅ 已完成(2026-08-18): 延迟三组件 + 域随机化(Table VIII Tuned 全文)+ episode 分布档(velocity_offset, 决议含 z 随动) | 延迟/域随机化/分布测试绿, **88 测试全绿** |
| P3 | ⏳ 进行中(2026-08-19): bgs/网络/rollout/训练循环落地(**118 测全绿**); P3e 探路完成(**路线决断中**: 感知拦截起步/课程发球/随机起步, 见 `docs/probe_cold_start_report.md`); **P3e 收尾已落**(2026-08-19): 底座 useFixedBase 回归修复(全 5 加载点) + 网物理显式配置 + 关节调试 GUI 双版(位置/速度)+ 发球轨迹可视化; **初始位姿固化 + BGS 信号验证**(2026-08-19, commit 85e441e): 手动标定姿态入 `robot_return.yaml initial_joint_pos`(静止被动触球率 18%@40 集 vs 全零 0%), env reset 每 episode 回位; BGS 3 迭代 diff_std=0.27→0.30 非零/θ 解冻 —— **课程发球前提成立**; **吞吐标定 + worker 去 torch**(2026-08-19, commit 5c198b3, **119 测全绿**): 标定 24+ worker 内存崩溃 → PolicyNp numpy 前向 + 单 BLAS 线程 → 26-29 集/s(4.2-4.7×), 6000 集/迭代 ~3.5min | toy 任务收敛; 回球任务 M1; |
| P4 | 主训练跑 10 种子 + 检查点/eval 钩子 | M2(≥7/10 达标) |
| P5 | `eval_v5_studies.py` 四组消融 | M3: 复现论文"延迟最重要/噪声零均值鲁棒"等定性结论 |
| P6 | (可选)任务空间动作 + targeting + SAC 对照 | M4 |

预算参考: 论文 6B 步不可比; 本地 P4 建议先跑 1 种子探路, 达标后 10 种子并行收尾。

## 14. 待定项状态(2026-08-18 更新)

| # | 项 | 状态 |
|---|---|---|
| 1 | env 类名 | ✅ 已定: `GoogleV1Env`, runs 前缀 `googlev1_` |
| 2 | 延迟组件拆分 | ✅ 已定: 三组件(ball / robot_obs / robot_action), Festo 行置 0 |
| 3 | 动作归一化 | ✅ 已定: ±1 → `vel_j = a_j × vel_limit_j` |
| 4 | 球分布 | ✅ 已定: REF §16.1 Table VII Thrower(baseline) 直接入库为 config |
| 5 | gated dilated CNN 细节 | ✅ 已定: A = `sigmoid ⊙ ELU` 门 + LayerNorm(卡收敛时切 B 对照) |

## 15. 与 V1 的边界

- V1(档案区)不提供本规格任何模块; V2 只**拷贝资源**(URDF/KT 参数表)不引用路径。
- 两套权重互不混用: V2 永远 `runs/googlev1_*`; 需要 V1 权重做对比时从档案区手动拷贝, 不入 V2 runs。
- V1 的 trajectory_calculator(轨迹预测输入)默认**不用**——论文 obs 无轨迹预测; 保留为对比实验(REF §15 注)。