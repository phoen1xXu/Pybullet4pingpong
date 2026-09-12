# 乒乓球机器人 · 观测/动作空间设计文献汇编

> **用途**: 为自研线(arch_v1)基模重建提供接口层设计依据。
> **组织方式**: 按"观测组成 / 动作语义 / 控制模式 / 频率"四项接口事实归拢, 不按学派或时间线。
> **与综述的分工**: `../../../docs/survey/04_rl_routes.md` 按学派与时间线叙事, 本篇只做接口层横向对照, 不重复其结论。
> **取材**: 2026-09-12 两轮检索; 全文核对分两批完成, 第二批由子代理按逐条问题在各篇全文中检索确认, 所引均为原文。
> **可信度标注**:
> - ✅ 已核原文(直读 arxiv HTML / ar5iv 全文, 或经全文逐条检索核对)
> - 📄 转引自本仓库综述 §4.4 对比表, 未核原文
> - ⚠ 仅见标题与摘要, 细节未核

---

## 1. 横向对照总表

| 工作 | 平台 | 任务范式 | 观测(接口层) | 动作 | 控制模式 | 频率 | 开源 |
|---|---|---|---|---|---|---|---|
| Gao 2020 (IROS) 📄 | PyBullet 工业臂 | 单板回球 | (8, 11): 8 帧 × (关节位 8 + 球位 3), **仅位置** | 8 关节速度 | 速度 | 100 Hz | 仅项目页 |
| i-S2R 2022 ✅ | 真机工业臂 | 人机对拉 | (8, 11): 球位置 3 + 关节角 8 = 11 维, 当前帧 + 过去 7 帧 | 8 关节速度 | 速度 | **75 Hz** | 仅项目页 |
| GoalsEye 2022 ✅ | 真机 | 目标落点 | 16 维: 球位速 6 + 关节位 8 + 目标 2(真机 13 维, 无球速); 后段堆 8 帧 | 8 关节空间指令(2 层 LSTM, 隐层 1024) | 位置 | 100 Hz(仿真) / 20→60 Hz(真机) | 仅项目页 |
| **RSS2023** ✅ | PyBullet→真机 8-DoF | 单板回球 | 过去 8 帧的关节状态 + 球状态; 球 = 台面系 3D 位置 + 3D 速度(卡尔曼滤波) | 默认 8 关节速度; 变体 **5D = 位置3 + 拍面法向2** | 速度(默认) / 位置(任务空间) | 100 Hz(试过 20–100) | 仅项目页 |
| ICRA2025 ✅ | 真机 8-DoF | 竞技对抗 | **(8, 16) = 8 连续时间步 × (球位速 6 + 关节位 8 + 正反手 one-hot 2)**, one-hot 含在 16 内 | 8 关节速度 | 速度 | 50 Hz | 仅数据 |
| T-RO2022 📄 | 真机气动肌肉 4-DoF | 回球/扣杀 | — | 8 路气压增量 | — | 100 Hz | 部分 |
| **HITTER 2025** ✅ | 真机 Unitree G1 | 单板回球 | 单帧 104 维(见表 2.4), **历史不堆叠**; 作者自述为 MDP, 时序靠 a_last | 29 关节目标位置 | 位置 → PD → 力矩 | 50 Hz | 仅项目页 |
| **PACE 2025** ✅ | 真机 Booster T1 | 单板回球(连续发球) | 逐帧 82 维, 历史 H=5(见表 2.5) | 21 关节位置**残差**(相对站立标称姿态) | 位置 → PD | 原文未给 | **全开** |
| **Diff-Muscle 2026** ✅ | MuJoCo Warp 肌骨 | 单板回球 + 双机对拉 | 当前观测 + **planner 高层命令**(拍位姿/速度/朝向) | 目标关节位置 | 位置 → K-MAC → 肌肉激活 | — | 部分 |

"开源"一列分级为 **全开**(训练代码可获取) / **部分**(只放出数据、环境或硬件侧) / **仅项目页**, 逐条明细见 §5。

动作空间的总趋势:2020 年后的主流工作最终都落到"关节位置/速度 + 底层 PD"。真正把"打哪、多快、什么朝向"当作**策略输出**的, 在 2020 年后的大型系统里已不复见——这个决策要么交给确定性 planner(HITTER、Diff-Muscle), 要么交给学出来的预测器(PACE), 要么由随机采样给定, 然后**作为观测的一部分交给策略去跟踪**。

但 2018–2021 年存在一条**任务空间动作的支线**(§2.8), 且它与本项目的范式最接近: 动作直接是球拍状态, 环境负责落到关节, 任务为单步 bandit。该支线在 2022 年后未见延续。

---

## 2. 逐篇方案

### 2.1 Gao et al., IROS 2020 — Robotic Table Tennis with Model-Free RL 📄

- **平台**: PyBullet 仿真工业臂, 进化策略(ES)训练, PPO 作对照。
- **观测**: (8, 11) 张量, 8 帧历史, 每帧 11 维 = 关节位置 8 + 球位置 3。**只有位置, 没有速度, 也没有预测轨迹**。
- **动作**: 8 维关节速度指令 @100 Hz。
- **网络**: 门控卷积时序网络, ≈1K 参数。
- **课程**: 只调落点分布宽窄与姿态奖励类型(全台+DCPS → 落点收窄+CPT → 逐级放宽), 不引入球速递增。姿态先验不写进架构, 靠课程把正手/反手双模态"逼"出来。
- **规模标尺**: ES 约 22.7M 幕达 80% 全台成功率; 同设定 PPO 约 1.2M 幕达 70%, 但网络要大 32–64 倍通道。

### 2.2 D'Ambrosio et al., RSS 2023 — A Case Study into a High Speed Learning System ✅

- **平台**: 8 自由度(6-DOF ABB 臂 + 2-DOF 龙门), PyBullet 训练, 零样本迁移真机。
- **观测**:
  > The policy input consists of a history of the past eight robot joint and ball states, and it outputs the desired robot state, typically a velocity for each of the eight joints (joint space policies).
  - 球的状态在**台面坐标系**下表达(与相机视角无关), 由双目三角化得到 3D 位置 + 3D 速度, 再经递归卡尔曼滤波去噪后送给策略。
  - **观测里没有预测轨迹**。预测在策略内部隐式发生。
- **动作(默认, 关节空间)**: 8 维关节速度, 速度控制, 20–100 Hz 试过, 多数实验用 100 Hz。
- **动作(任务空间变体)**, 原文:
  > This system employs a reduced (pitch invariant) version with 5 dimensions. Instead of commanding the full pose of the end effector, it commands the position in 3 dimensions and the surface normal of the paddle in 2 dimensions (roll and yaw). In contrast to the default joint space policies, which use velocity control, task space policies are position controlled, which have the added benefit of easily defining a bounding cube that the paddle should operate in. The robot state component of the observation space is also represented in task space, making policies independent of a robot's form factor and enabling transfer of learned policies across different robots.
  - 三点值得单独记: **5D 而非 9D**(不含挥拍速度这一项); **位置控制**; **观测里的机器人状态也换成任务空间表达**, 与动作同框。
  - bounding cube 的定位是**安全约束**, 不是回报门控。
- **算法**: BGS(进化策略)为主, 系统同时支持 PPO / SAC / BC; 13M 参数双层 LSTM 大策略曾在 60 Hz 成功部署。
- **训练位置**: 论文明确记录了 PPO/SAC 输出动作"明显更抖"、sim2real 弱于 BGS。

### 2.3 D'Ambrosio et al., ICRA 2025 — Achieving Human Level Competitive Robot Table Tennis ✅

- **架构**: 从单策略跃迁为分层模块化。底层 17 个技能策略(LLC, 11 正手 / 6 反手), 50 Hz 输出关节速度; 另有发球特化技能组。
- **技能描述符**: 每个 LLC 配一个能力模型(落台率、出球速度、落点分布), 由 28 万次仿真掷球 + 真机接地数据(每技能 91–257 球)拟合, 存 KD-树供查询。
- **顶层控制器(HLC)**: 对手击球后 20 ms 内, 综合风格策略、旋转分类器、比赛统计与在线偏好(H 值梯度 bandit)选出本球技能。
- **观测**: (8, 16) + one-hot ⚠(转引自综述, 未核原文)。
- **训练规模**: 基础策略 24 亿步(6000 worker 并行), 再微调特化; 7 轮真机对打 + 2 轮发球、3 个月、50 余对手、14.2k 球态, 按"落台率反比 + 类别均衡"重采样, 附 FiLM 适配层微调。
- **结果**: 29 场全规则对局总胜率 45%(初级 100% / 中级 55% / 高级 0%)。

### 2.4 Su et al., 2025 — HITTER: A HumanoId Table TEnnis Robot via Hierarchical Planning and Learning ✅

`arXiv:2508.21043` · UC Berkeley · Unitree G1 · 层级: 模型 planner + RL 全身控制器

- **分层动机**, 原文:
  > In table tennis setting, where rewards are sparse and delayed, end-to-end RL often struggles with exploration and suffers from low sample efficiency. Purely model-based approaches, in contrast, rely on highly accurate dynamics and perception models... Our hierarchical design bridges this gap: it improves sample efficiency, increases robustness to perception errors, and adapts effectively to real-world conditions.
- **planner(确定性, 非学习)**: 输入球位置与期望落点, 输出**拍击球位置 p̂_racket、拍速 v̂_racket、击球时刻 t_strike**。
  - 球飞行模型 `a = −k‖v‖v + g`, 落台用恢复矩阵 `C = diag(Ch, Ch, −Cv)`; 参数 k、Ch、Cv 由 15 条实测轨迹辨识。
  - 虚拟击球平面固定在 x = −1.37 m。
  - **回球速度反解**: 由期望落点 p̂_l 与飞行时间 Δt 算出期望出球速度 `v_o = (p̂_l − p̂_racket)/Δt + ½gΔt`, 再反解拍速
    `v̂_racket = (v_o·u + C_r v_i·u)/(1 + C_r) · u`, `u = (v_o − v_i)/‖v_o − v_i‖`。假设拍面垂直于拍速方向。
    **落点 p̂_l 固定取对方半台中心**——planner 不决策落点。
- **观测(actor)**, 单帧, 不堆历史:

  | 项 | 维度 | 含义 |
  |---|---|---|
  | ω_base | 3 | 基座角速度 |
  | g_base | 3 | 投影重力向量 |
  | e_base,x | 2 | 基座前向向量 |
  | p̂_base,xy − p_base,xy | 2 | **目标基座位置**(相对量) |
  | p̂_racket | 3 | **目标拍位置** |
  | v̂_racket | 3 | **目标拍速度** |
  | t_strike | 1 | **距击球时刻** |
  | q | 29 | 关节位置 |
  | q̇ | 29 | 关节速度 |
  | a_last | 29 | 上一动作 |

  合计 104 维。critic 另有特权信息: 基座线速度(3)、各刚体位姿(7\|B\|)、回合剩余时间(1)、参考关节位速(58)。
  非对称 actor-critic。
- **时序处理**: 观测**不堆历史**, 单帧输入。作者把小节标题写作 "Markov Decision Process (MDP) Setting", 时序信息仅由 `a_last`(上一动作)承载。网络为前馈 MLP, 三层隐层 512/256/128, 全文无循环结构。
- **动作**: 29 关节目标位置 @50 Hz → PD 控制器 → 关节力矩。
- **奖励**: `r = w_i·r_i + w_g·r_g + w_r·r_r`。其中 r_i(模仿参考动作)与 r_r(正则)全程密集; **r_g(命令跟踪)是稀疏项且权重较高**——拍位/拍速/朝向的跟踪奖励只在一小段击球时间窗内激活, 基座位置跟踪奖励只在击球前激活。
- **planner 精度**: 击球前 0.5 s 位置误差 < 7.5 cm(拍半径), 前 0.3 s 时间误差 < 20 ms, 前 0.1 s 两者最小。
- **结果**: 真机 26 球 96.2% 命中 / 92.3% 回球; 对人类选手连续对拉最高 106 拍。
- **自陈局限**: 固定虚拟击球面约束了击球策略多样性; 假设旋转可忽略; 不能发球。

### 2.5 Hu et al., 2025 — PACE: Physics Augmentation for Coordinated End-to-end RL ✅

`arXiv:2509.21690` · Purdue · Booster T1 · **端到端统一策略**(无分层、无显式规划)

- **核心反差**: 与 HITTER/Diff-Muscle 相反, 本工作把"感知 → 全身关节命令"做成单一策略, 用**预测增强**补信息缺口。
- **观测(actor)**, 逐帧 82 维, 历史 H = 5:

  | 项 | 维度 | 项 | 维度 |
  |---|---|---|---|
  | 基座角速度 | 3 | 球位置 | 3 |
  | 基座位置 | 3 | 机器人朝向向量 | 2 |
  | 投影重力向量 | 3 | **预测器输出 p̃_ball** | 3 |
  | 关节位置 | 21 | **预测器导出的基座位移 Δp̃_base,xy** | 2 |
  | 关节速度 | 21 | | |
  | 上一动作 | 21 | | |

  critic 额外拿到物理仿真给出的特权量: 物理预测 p̂_ball(3)、物理导出的位移(2)、球线速度(3)、末端位置(3)、球到达剩余时间(1)、发球进度(1)、回合进度(1)、球是否触己方台(1)、球是否触拍(1)。
- **动作**: 21 维,**残差形式** —— `q_target = q_nom + α·a_t`, 标称姿态 `q_nom` 为站立举拍姿势。原文理由是 "learn residual displacements from a stable nominal pose, which promotes safer and more efficient learning"。底层 PD 跟踪。
- **预测器**: 轻量 MLP(两层 64), 输入近段球位置, 输出**第一次落台后的最高点**, 与物理计算的真值做 RMSE 回归。在线训练。精度约 3 cm RMSE。注入高斯噪声抗感知误差。
- **奖励(全部密集、由物理预测构造)**:
  - **reaching**: 末端到预测击球点的距离; 基座水平位置误差; 基座速度与伪速度指令的偏差。**误差进入容差带后截断**, 且**球飞行末段关闭**, 以免过拟合精确跟踪、保留击球策略的探索余地。
  - **returning**: 用仿真物理预测击球后的落点, 惩罚其与对方半台目标点的距离; 预测球过网高度, 奖励以指定余量过网。关键性质: **这些量在触球瞬间即可算出**, 不必等球落地。
- **四条结论性证据(原文)**:
  1. > Binary metrics (such as a successful hit or return) ... are too sparse to effectively train an RL agent to play TT... which is why we could not learn a functional WBC policy for humanoid TT using them alone.
  2. **去掉预测器**(从 actor 观测里移除 p̃_ball 与 Δp̃_base,xy): "sharp drop in hitting performance... can still move to intercept the ball, but achieves almost no successful returns"。
  3. **去掉 hit-guidance 奖励**: 探索效率下降, 命中率上升明显变慢。
  4. **去掉 return-guidance 奖励**: > When relying only on sparse success feedback, whether the ball lands on the opponent's side, the policy never learns the appropriate returning velocity or orientation.
- **结果**: 仿真 25 万+ 次发球, 命中 ≥96%、回球 ≥92%(长球/中长/短球/混合四档); 真机零样本 31 球, 命中 93.5% / 回球 61.3%(sim2real 掉点归因于踝关节并联机构与串联模型不符)。
- **训练**: PPO, 4096 并行环境, MLP [512, 512, 128]。每回合最多 5 次连续发球。

### 2.6 Zhao et al., 2026 — Diff-Muscle: Efficient Learning for Musculoskeletal Robotic Table Tennis ✅

`arXiv:2603.08617` · 清华 · MyoSuite 肌骨上半身(273 肌肉 / 58 关节) · 层级: 物理 planner + RL 跟踪策略

- **分层动机**: 273 维肌肉激活空间探索不动, 用微分平坦性把输出降到低维关节空间; 高层用物理 planner 出"该怎么打"。
- **planner(确定性, 非学习)**: 由球初位速积分(无阻力、无旋转), 与预设虚拟平面求交得到预测击球位置 p̂_strike; 随机采样目标回球速度 v_o(竖直分量从预设区间取, 水平分量在"能过网且落对方台"的可行界内均匀取), 再由无摩擦碰撞模型反解目标拍速, 得到 `(p̂_racket, v̂_racket, ô_racket)`。**该三元组作为观测的一部分送给策略, 不是动作。**
- **观测**: 当前观测 + 上述高层命令。具体维度未在正文列表给出。
- **动作**: 目标关节位置 → K-MAC(前向运动学 + PD, 式 17–19) → 肌肉激活。
- **奖励**: `r = w_g·r_g + w_c·r_c + w_s·r_s`。r_g 抓握密集奖励; **r_c 命令跟踪奖励**(密集跟踪目标拍位姿 + 稀疏的速度项); **r_s 稀疏任务奖励**——触拍给一次, 落台后再用 planner 预测对方半台落点, 预测成功再给一次。
- **消融(单机器人环境, 5 seed, 1000 独立测试回合)**:

  | 变体 | 命中率 | 成功率 |
  |---|---|---|
  | 完整 | 95.1% | **80.3%** |
  | 只给击球位置(不给速度和朝向) | 早期近 100% | **卡在 ~40%** |
  | 去掉稀疏任务奖励(只留密集跟踪) | ~85% | **~10%** |
  | 完全不要 planner | ≈0 | ≈0 |

  原文对三档的解读:
  - 无 planner: > Without trajectory prediction, the policy relies entirely on instantaneous observations, resulting in delayed reactive behaviors that struggle to intercept fast-moving balls in time.
  - 只给位置: > lacking the proactive preparation of target racket velocity and orientation makes it difficult for the agent to explore the precise return trajectory.
  - 无任务奖励: > while tracking commands effectively guide the racket to the predicted spatial target, they are insufficient for mastering the complex contact dynamics.
- **双机对拉**: 多回合的复合误差会让球逐步漂出初始分布直至不可达。对策是把回球约束在**与发球相同的空间边界**内(额外的稀疏奖励只在球到达对方击球面且落在同一空间界内时触发)。实测球落点分布与发球分布重合, 双机最高 14 回合连续对拉。

### 2.7 Büchler et al., 2023 — RL with model-based feedforward inputs for robotic table tennis ✅(摘要)

`Autonomous Robots` · 真机 4-DoF 气动肌肉臂

- **主张**: 不优化反馈策略, 改为**优化前馈输入**。"This not only mitigates the risk of destabilizing the system during training but also reduces the bulk of the learning to a supervised learning task."
- **做法**: 标签由迭代学习控制(ILC)变体生成, 其中嵌入底层动力学先验; 学习退化为可用验证集调参的监督学习。
- **结果**: 107 次连续试验中回球成功率 **100% vs 96%**(对照为优化反馈策略的 RL), **训练样本量约 1/10**; 且能处理不同来球轨迹的变体。
- **对本项目的意义**: 自研线"策略只输出一次高层意图、执行完全交给环境"的窄决策范式, 在文献中有同款哲学的先例与量化收益。

### 2.8 任务空间击球方案作为策略输出:一条 2018–2021 年的支线

在端到端高频闭环成为主流之前, 存在一条把**球拍状态**直接作为策略输出、由环境反解到关节的支线。它与本项目(arch_v1)的动作形式最为接近, 且此前检索未覆盖。

- **Zhu Y, Zhao Y, Jin L, Wu J, Xiong R, RCAR 2018**, *Towards High Level Skill Learning: Learn to Return Table Tennis Ball Using Monte-Carlo Based Policy Gradient Method*, pp. 34–41(DOI:10.1109/RCAR.2018.8621776):动作 **5 维** = 球拍平移速度 3 + 球拍姿态 2(法向 nx、nz); 击球位置不在动作内, 由球轨迹预测给定。算法为蒙特卡洛策略梯度。
- **Tebbe J, Krauch L, Gao Y, Zell A, ICRA 2021** (`arXiv:2011.03275`, DOI:10.1109/ICRA48506.2021.9560764):动作 **3 维** = 球拍在击球时刻的 Euler 角(α、β)+ 沿球台长轴的拍速(ṙ_x); **观测 = 击球时刻的球状态(位置、速度、旋转)**。原文为 "The state space depends on the ball at hitting time (position, velocity, spin) and the action is the racket state (orientation, velocity) at hitting"。**单步 bandit**, 无需预训练, 200 回合以内学会, 仿真与真机均验证。
- **Gao, Tebbe, Zell** (`arXiv:2109.03100`):动作 **3 维** = 球拍 x 向速度 + 姿态角(β、γ); 击球位置固定在预测截击点上。该文明确把"把击球位置也作为动作来学"列为未来工作。
- **Mülling, Kober, Kroemer, Peters, IJRR 2013**(支线源头):元参数 δ 含 "the point of impact, the velocity and orientation of the racket at the hitting point, and the time until hitting the ball"。但该文以 EKF/IK 或由演示初始化的 CrKR-RL 求解, **不是从零训练**。

**与 2024–2026 年的对照**:HITTER、PACE、Diff-Muscle、索尼 Ace, 以及羽毛球方向(Science Robotics 2025)全部输出关节命令, 球拍方案一律作为**输入**给出。就本轮检索所见, 把击球点与拍速同时作为动作并从零训练的工作在 2022 年后没有延续。

**对本项目的意义**:arch_v1 的 9D 动作(击球点 3 + 法向 3 + 挥速 3)在形式上是这条支线的放大版, 比 Tebbe 2021 的 3 维多出击球点与完整法向。该支线的经验是:低维任务空间动作配单步 bandit 的**样本效率极高**(200 回合量级)。维度上限则没有文献答案——本项目自身的 Stage 0(v3 单臂, 9D 任务空间动作从零冷启动至 83% 单拍命中)是该支线已知维度最高的一次实践, 但产生脚本已丢失。

### 2.9 其余相关工作(仅列条目, 未核细节)

| 工作 | 标识 | 与本篇的关系 |
|---|---|---|
| Mahjourian et al., 2018, Hierarchical policy design for sample-efficient learning of robot table tennis through self-play ⚠ | arXiv:1811.12927 | 分层 + 自对弈的早期形态 |
| Ma et al., 2025, Mastering table tennis with hierarchy: RL with progressive self-play training ⚠ | Applied Intelligence 55(6):562 | 分层 + 渐进自对弈 |
| Ji et al., 2021, Model-based trajectory prediction and hitting velocity control ⚠ | IROS 2021 | HITTER 与 PACE 共同引用的经典"预测 + 击球速度控制" |
| Nguyen et al., 2025, High speed robotic table tennis swinging with lightweight hardware with MPC ⚠ | ICRA 2025 | HITTER 的球飞行模型出处 |
| Büchler et al., 2022, Learning to play table tennis from scratch using muscular robots 📄 | T-RO 2022 | 唯一全程真机 + 硬件级安全探索; HYSR 混合训练 |
| D'Ambrosio et al., 2026, Physics models for sim-to-real transfer in professional-level robot table tennis ⚠ | arXiv:2606.28805 | 空气动力学/台面/拍面接触三套物理模型, 拍面接触含残差网络; 277 场职业比赛数据 |
| 2026, Bridging the sim2real gap with a transformer-based ball states predictor (SPAD) ⚠ | arXiv:2606.11464 | 部署时用真机训练的预测器替换物理仿真器, 策略无需重训 |
| 2026, Hardware design for a table tennis robot capable of beating professional players ⚠ | arXiv:2606.26643 | "Ace" 自研 8-DoF; 低阶关节动力学 + 延迟补偿入仿真以支持 RL 策略 |
| 2026, Motion planning of professional-level table tennis serves ⚠ | arXiv:2607.06989 | 发球生成(运动基元 + MPC + 贝叶斯优化), 非回球 |

---

## 3. 反复出现的五条接口设计规律

### 规律 1 · 预测信息必须进观测, 且有量化证据

四篇原文支持:

- **Diff-Muscle**: 去掉 planner, 命中率与成功率双双跌到 ≈0。
- **PACE**: 去掉预测器的两维输出, "can still move to intercept the ball, but achieves almost no successful returns"。
- **HITTER**: 分层的第一条理由就是稀疏延迟奖励下端到端 RL 探索困难。
- **RSS2023 / IROS2020 / ICRA2025 / T-RO2022**: 不给显式预测, 但给足历史帧数(IROS2020 与 RSS2023 都是 8 帧关节 + 球状态), 把预测留给网络隐式学。

**关键区分**: 给的是**原始状态历史**(让网络自己学预测), 还是 **planner 算好的完整命令**(把"该怎么打"直接告诉策略)。HITTER、Diff-Muscle 走后者; PACE 两级都给(原始球位置 + 预测器输出的击球点 + 由预测导出的基座位移)。

**没有一篇给"轨迹的有损标量摘要"**(落点 + 最高点 + 飞行时间这类)。

### 规律 2 · 动作最终都落到关节空间 + 底层 PD

除 RSS2023 的 5D 任务空间变体外, 全部是关节位置或关节速度 + PD/力矩。任务空间动作在文献中是少数派, 且维度比直觉低(5D, 不含挥速), 采用位置控制以便施加 bounding cube 安全约束。

### 规律 3 · "打哪、多快"的决策权归属, 在 2020 年后发生转移

- HITTER: 交给确定性 planner, 落点固定为对方半台中心。
- Diff-Muscle: 交给确定性 planner, 回球速度在可行集内随机采样。
- PACE: 交给学出来的预测器输出击球点, 落点由 return-guidance 奖励塑形。
- RSS2023 任务空间变体: 位置由策略给, 但是单步到位的高频闭环(100 Hz), 有大量修正机会。

而 HITTER 的命令里同时含**位置、速度、朝向**三项, Diff-Muscle 的消融证明去掉后两项会让成功率卡在 40%。

**例外是 2018–2021 年的任务空间动作支线**(§2.8):Zhu 2018 把球拍平移速度与姿态交给策略(5D), Tebbe 2021 把击球时刻的拍姿态与拍速交给策略(3D, 单步 bandit, 200 回合内学会)。但那条支线的击球位置多数由预测给定, 策略拿到的是**低维权重的部分决策**; 把击球点与拍速**同时**交给策略并从零训练的工作, 2022 年后未见延续。

### 规律 4 · 奖励必须两层, 且密集层的量由物理模型即时算出

- Diff-Muscle: 只有密集跟踪 → 成功率 10%; 加回稀疏任务奖励 → 80.3%。
- PACE: 只有稀疏成功信号 → 从未学出正确的回球速度与朝向。
- HITTER: 命令跟踪项本身就是稀疏的(只在击球时间窗激活), 另有全程密集的动作模仿与正则。
- PACE 的做法最值得借鉴: **在触球瞬间就用仿真物理预测击球后的落点与过网高度, 把"以后才会知道的结果"提前变成当下的密集奖励**——绕开了稀疏延迟。

### 规律 5 · 残差动作与相对量是常见的稳定性手段

- PACE: `q_target = q_nom + α·a`, 相对站立标称姿态; 明确理由是"safer and more efficient learning"。
- HITTER: 基座命令给相对位移(目标 − 当前), 拍命令给相对基座的位置。
- RSS2023: 观测里的机器人状态与动作同处任务空间。
- Diff-Muscle、HITTER: 击球面固定 / 击球点落在预设平面内, 把 3D 搜索压成 2D。

---

## 4. 与自研线现有接口的逐条对照

| 维度 | 自研线现状(v3 / V5) | 文献主流 | 性质 |
|---|---|---|---|
| 观测来源 | 预测轨迹的**有损标量摘要**(首落点 xy / 最高点 / 飞行时间 / 过网速度) | 原始状态历史(IROS2020、RSS2023、ICRA2025、T-RO2022) 或 planner 完整命令(HITTER、Diff-Muscle、PACE) | **两头不靠**。v3 的 10D 与 V5 追加的轨迹采样 6×3D 分别对应两种路线的一半 |
| 观测与动作的坐标系 | 观测给世界系经局部变换的摘要, 动作为局部系击球点, **不同框** | RSS2023 明确把观测的机器人状态也换成任务空间, **同框** | 可对齐 |
| 动作形式 | 9D 绝对几何(击球点 3 + 拍面法向 3 + 挥速 3) | 关节位置/速度 + PD 为主; 任务空间仅 RSS2023 的 5D | **自研线是文献中的少数派**, 但 Diff-Muscle 消融支持保留法向与速度 |
| 动作参数化 | 绝对量, 落在固定盒子内 | PACE 用相对标称姿态的残差 | 可参考 |
| 挥拍时机 | 由击球点在预测轨迹上找最近点**隐式决定** | HITTER 把 t_strike 显式作为 planner 输出 | 可解耦 |
| 奖励 | V5 = ±1 胜/负 + ±0.02 触球塑形, **无密集分量** | 密集 + 稀疏两层, 缺任一都显著掉点 | **明确的缺口** |
| 奖励的时间位置 | 终局结算 | PACE 在触球瞬间由物理预测算出落点并立即给奖 | 可借鉴, 能绕开稀疏延迟 |
| 回合结构 | 一球一次前向(bandit) | 绝大多数是高频闭环多步 | 自研线更窄; Büchler 2023 支持该范式 |

---

## 5. 开源可用性

实查于 2026-09-12, 依据是仓库实际内容而非论文声明。分级见 §1 表格脚注。

### 5.1 全开

**PACE** —— `github.com/purdue-tracelab/PACE-ICRA2026`(83★ / 11 fork, 官方实现)

- **内容**: 环境(`legged_lab` 的 `t1_tt` 任务, 含空气阻力模块 `legged_lab.physics.aerodynamics.py`)、PPO 基线(RSL_RL)、预测增强版 runner(`rsl_rl/runners/on_policy_predictor_regression_runner.py`)、训练与评估脚本
- **用法**: 训练 `python -m legged_lab.scripts.train --task=t1_tt --num_envs=4096 --headless --predictor`; 评估 `python -m legged_lab.scripts.eval --task=t1_tt_eval --checkpoint <ckpt> --predictor`。预测器权重存在训练 checkpoint 内部, 由 `--predictor` 负责加载
- **限制**: 依赖 IsaacSim 4.5.0 + Isaac Lab 2.1.0, README 明确警告升到 5.0+ 后同一配置成功率显著下降; 机器人固定 Booster T1; Releases 一栏为空, **未见预训练权重放出**。另有一处小瑕疵: README 的 clone 行写的是另一个仓库名 `TTRL-ICRA2026`, 疑为改名前的残留
- **对本项目的价值**: 不在于架构(人形 + Isaac Lab 与 arch_v1 的固定基座 + PyBullet 差距大), 而在于**奖励构造的参考实现**——触球瞬间用仿真物理预测落点与过网高度并立即结算、误差进入容差带即截断、球飞行末段关闭塑形。这三处正是 §4 对照表中"奖励的时间位置"一行所指的缺口

**MyoSuite 的 MyoChallenge 2025 乒乓球赛道** —— `github.com/MyoHub/myosuite`

Diff-Muscle 所用的**环境**开源, 论文原文: "The competition and the complete set of musculoskeletal models are embedded within MyoSuite, an open-source collection of environments and tasks"。这是除 PACE 之外第二个完整开源的乒乓 RL 环境。放出的只是环境, Diff-Muscle 自身的算法与权重未公开。

### 5.2 部分(仅数据 / 仅环境 / 仅硬件侧)

**DeepMind ICRA2025 的球态数据集** —— `github.com/google-deepmind/competitive_robot_table_tennis`(69★, **2026-06-29 已归档为只读**)

- 内容仅三件: `rallies.json`、`serves.json`、`ball_states_viz.ipynb`
- **15 792 个真实球态**(对拉 13 088 + 发球 2 704), 字段为位置 3 维、线速度 3 维、角速度 3 维; 坐标系以标准球台中心为原点(台面 1.525 m × 2.74 m × 0.76 m)
- 附带 notebook 用 MuJoCo 回放; 注意训练时的引擎是 PyBullet, 二者不一致
- 许可 Apache 2.0 / CC-BY
- **无策略代码, 无权重**
- **对本项目的价值**: 这是给发球分布做**数据接地**的现成素材。arch_v1 的发球从解析分布采样, 而 §3 规律 1 与综述第 4 章的"训练分布决定泛化"都指向同一件事

**气动肌肉机器人线(T-RO 2022 与 Büchler 2023)**

机器人控制栈开源: `github.com/intelligent-soft-robots/pam_documentation`(C++ 加 Python 封装, 同时支持真机与 MuJoCo 仿真的气动人工肌肉)。项目页 `musculartt.embodied.ml` 提供视频与数据集, 长期实验运动数据另在 MPG Edmond 发布(DOI:10.17617/3.OMM0JP)。但 PPO 训练策略本身未公开。

### 5.3 仅项目页

| 工作 | 公开产物 |
|---|---|
| HITTER 2025 | `humanoid-table-tennis.github.io`(GitHub 上仅有该站点仓库本身)。另确认该文为 **ICRA 2026 最佳论文(规划与控制方向)入围** |
| RSS2023 / i-S2R / GoalsEye / IROS2020 | 各有 Google 项目页; RSS2023 页详述了仿真的 StateMachine / RewardManager / DoneManager / Observation 五组件设计, 但无任何下载 |
| 索尼 Ace 三篇 | `ace.ai.sony/`; 仅论文、硬件规格 PDF(`aceHW_specs.pdf`)与补充视频 |
| Diff-Muscle 2026 | 未找到代码仓库(该文页面仅有 arXiv 与 alphaxiv) |
| Tebbe ICRA 2021 | 图宾根课题组项目页, 未找到仓库 |

### 5.4 小结

九项系统里**只有 PACE 一家放出了完整训练链路**; DeepMind 只给数据、MyoSuite 只给环境、气动肌肉线只给硬件侧, 其余仅项目页。因此 §1 总表的接口细节绝大部分只能从论文文本核对, 无法从代码复核——§2 各条目的可信度标注维持在"原文核对"一级, 未升级为"代码核对"。

## 6. 核实状态

### 6.1 已核实(2026-09-12 第二批, 由子代理按逐条问题在各篇全文中检索)

1. **ICRA2025 观测 (8, 16) 的组成** —— (8, 16) = 8 连续时间步 × (球位速 6 + 关节位 8 + 正反手 one-hot 2); **one-hot 含在 16 之内**, 不是额外附加(此前误记为 "+one-hot")。动作 8 关节速度 @50 Hz。顶层 HLC 另有一套 (8,128) 观测与 2 维 one-hot 动作(正反手选择), 无固定频率, 由对手每次击球触发一次。
2. **HITTER 是否堆历史** —— 不堆。全文无 history / past / stack / frame / recurrent / memory 一类表述, 小节标题直接写作 "Markov Decision Process (MDP) Setting", 时序信息仅由 `a_last` 承载; 网络为前馈 MLP, 三层隐层 512/256/128。
3. **i-S2R 观测/动作** —— 观测 8×11(球位置 3 + 8 关节角, 当前帧 + 过去 7 帧), 动作 8 关节速度 @**75 Hz**(此前综述未记频率)。
4. **GoalsEye 观测/动作** —— 观测 16 维(球位速 6 + 关节位 8 + 目标 2), 真机 13 维(无球速); 2 层 LSTM, 隐层 1024; 动作 8 关节空间指令; 频率 100 Hz(仿真)/20→60 Hz(真机)。后段观察到堆 8 帧。
5. **PACE 的 82 维是否为逐帧** —— 是逐帧。表 I 各项相加恰为 82, 全部为瞬时量; 策略输入为 5 帧堆叠(论文未印出 410 这个和)。
6. **是否存在"击球点 + 拍速"动作并从零训练的工作** —— 找到 2018–2021 年支线三条(§2.8), 其中 Tebbe ICRA 2021 是单步 bandit 加 3 维球拍状态动作, 200 回合内学会。2022 年后未见延续。
7. **Tebbe ICRA 2021 的观测** —— 观测为**击球时刻的球状态(位置、速度、旋转)**, 即预测量而非历史帧。原文见 §2.8。该文的结构(单步 bandit + 球状态观测 + 球拍状态动作)与本项目逐条对应。

### 6.2 仍待核实

1. **Diff-Muscle 观测的完整维度列表**: 论文只写"当前观测 + 高层命令", 无维度表、无附录, 确认为原文未披露。
2. **PACE 的动作频率与控制周期**: 全文无 frequency / control rate / decimation 一类表述, 唯一 Hz 值是动捕的 150 Hz, 确认为原文未披露。
3. **两条未核实线索**: 子代理提到索尼 Ace 的控制频率(转述为 31.25 Hz)与 "SpikePingpong" 一文, 均未取得可引用的原文出处, 暂不写入正文。
4. **IROS2020 的观测/动作** 仍为 📄(转引自综述, 未核原文)。
5. **Mülling 等 IJRR 2013 的卷期页码** 待核(该文为 §2.8 支线源头, 现仅确认作者与刊名)。

---

*维护说明: 新增文献时按 §2 的字段结构追加, 并在 §1 总表补行。新增定量证据同时更新 §3 对应规律。*
