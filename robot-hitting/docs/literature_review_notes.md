# 乒乓球机器人 × 强化学习 —— 综述文献深读笔记

> 日期:2026-08-24。用途:中文综述写作 + 本仓库 V2 复现(RSS2023 线,PyBullet + PPO/sb3)对齐。
> 检索:anysearch 学术/通用双通道;全文深读 4 篇(ar5iv HTML 版),其余论文为条目级检索。

## 目录

1. [全文深读:RSS2023(复现目标)](#1-rss2023-复现目标)
2. [全文深读:IROS2020(Stage 0 源头)](#2-iros2020-stage-0-源头)
3. [全文深读:ICRA2025(旗舰)](#3-icra2025-旗舰)
4. [全文深读:T-RO2022(真机派)](#4-t-ro2022-真机派)
5. [四篇对照表](#5-四篇对照表)
6. [综述章节骨架建议](#6-综述章节骨架建议)
7. [复现对齐要点(PyBullet + PPO/sb3)](#7-复现对齐要点)
8. [勘误与注意](#8-勘误与注意)
9. [条目级文献清单](#9-条目级文献清单)

---

## 1. RSS2023(复现目标)

**Robotic Table Tennis: A Case Study into a High Speed Learning System**
David B. D'Ambrosio et al.(Google DeepMind).RSS 2023.arXiv:2309.03315,DOI:10.15607/rss.2023.xix.006.

⚠️ 注意:本文**不是** RSS 2023 最佳论文(见[勘误](#8-勘误与注意))。

### 系统设定
- 8-DOF = ABB 6DOF 臂(IRB 120T 或 1100-4/0.58)+ Festo 2DOF 线性龙门(2×2m~4×2m,最快 2 m/s);末端 18.8cm 3D 打印延长 + 去柄球拍
- 控制频率:策略多为 **100Hz**;ABB 经 EGM 248Hz,Festo 经 Modbus ~125Hz

### 观测 / 动作
- 观测 = **过去 8 拍机器人关节态 + 球态**
- 关节空间动作:每关节**期望速度**(velocity,非 position)
- 任务空间变体:5D = 3D 位置 + 2D 拍面法向量(roll+yaw,pitch 不变),position 控制
- 无轨迹生成器、无击球相位概念 —— 端到端高频控制路线的代表

### 奖励
- 实机评估口径:触球 +1 + 落对方台 +1 = **单集上限 2.0**;一次评估 = 50 集平均
- 仿真训练有额外 shaping,上限 **4.0**(公式在 Appendix D,未展开)
- RewardManager 配置化:可插拔奖励组件 × 权重求和

### 训练算法
- 本文系统研究**本身用 BGS**(ES 类);错峰于 ARS 的两处改进:① 精英选择按"正负方向奖励差绝对值"排序;② 正交采样
- 典型超参(回球任务):**200 扰动方向、σ=0.025、精英 30%、每方向 15 集平均、状态归一化**;难点任务降到 50 方向,步长 α 对成败影响极大
- 系统同时支持 **PPO、SAC、GoalsEye(行为克隆)**;13M 参数双层 LSTM @60Hz 的大策略成功部署过
  - → 用 PPO(sb3) 是论文认可的另一选项,综述可据此论证

### 仿真(sim 侧)
- 物理引擎 = **PyBullet**,Gym API;每集从参数化分布采样初始球态
- ⚠️ **原文明确:仿真未正确建模自旋**(III-A5,"ball spin is not correctly modelled"),靠调参补偿 → 与仓库 corr_x 调研/4B 撞击挥速饱和问题直接相关
- 延迟注入:五大组件(球观测/ABB 观测/Festo 观测/ABB 动作/Festo 动作)× 各自实测高斯分布独立采样;观测线性插值回放 + 动作缓冲插值
- 域随机化:默认随机化**球拍与球台恢复系数**;观测加随机噪声

### 延迟结论(可引硬数据)
- 零样本迁移对延迟极度敏感:实测延迟基线 1.83 → 50% 延迟 1.33、0%/20%/150% 均崩
- 帧率 50FPS 或延迟 150ms → 挥拍过晚/落网;**非零均值噪声危害 >> 零均值**(±1–7cm 非零均值 ≈ ±8cm 零均值)
- 彩蛋:150% 延迟反而表现好 → 配置里延迟值设错。消融实验可当系统 bug 探针

### 视频
https://youtu.be/HbortM1wpAA

---

## 2. IROS2020(Stage 0 源头)

**Robotic Table Tennis with Model-Free Reinforcement Learning** — IROS 2020,arXiv:2003.14398

### 设定 & 观测
- 8 DOF(ABB IRB120 + 2 直线轴),**100Hz 关节速度输出**;仿真 = **PyBullet**,球动力简化到**无空气阻力、无旋转**
- 观测张量 **(8,11)** = 过去 8 时刻 ×(8 关节位置 + 球 3D 位置),**不含任何速度**;8 步 = 80ms 窗口
- 发球反解法:采样初始位置/落点/vz 反解完整初速,接受 vy∈[−8.5,−3.5];每步加均匀球噪声 + 随机延迟几步

### 奖励(带公式可照抄)
- 稀疏 ST:击球 +1、落对方台 +1
- 七项成形(系数未公开,形式可迁移):自撞/撞台罚、基座关节过度后转罚、拍距台过近罚、近关节限位罚、超速/超加速度/冲量罚
- **DTR** = max{1−d, −2}(回球过程球到对方台面最小距离)
- **DCPS/CPT 姿态奖**:前/反手判别 = J1 与 J4 是否落在各自量程对应半区;DCPS = w(R_F−R_B),CPT = w(t_F−t_B)
- ⚠️ 落点 bonus(+1.0)只在消融出现,且**会坍缩策略**

### 架构 & 算法
- 3 层门控 CNN(通道 8-12-8,dilation 1,2,4,≈1K 参数)沿时间 1D 卷积;PPO 版通道放大到 32-64-32 量级
- ES 高斯平滑梯度估计;每扰动多次 rollout 平均(幕间方差大,关键);σ/η/worker 数未公开
- 训练量对比:**ES 15K 更新 ≈ 22.7M 幕 vs PPO 2M 更新 ≈ 1.2M 幕**(PPO 省 ~20 倍样本,可引)

### 课程(只改落点分布与奖励,无球速递增)
1. 全台 + 规范成形奖 + DCPS → 2. 引入 DTR、姿态奖换 CPT、落点收窄 (0.5,0.7) → 3. 逐级扩宽 (0.3,0.7) → (0.1,0.7) → 全台

### 三个已知坑
- 开局用 DTR → 单模态坍缩;晚训 DTR+DCPS → 病态"反手持拍+肩摆"
- 纯分布收缩不配 DCPS → 纯正手(反手命中率 0.8%)
- 滤波提高平滑但伤成功率(90% → 5Hz 截距时 80%)

### 关键结果
- 课程策略全台 80% 成功 / 99% 命中;正手 78% / 反手 81%
- ES vs PPO(正手稀疏):89% vs 70%(36K 参);全台 39% vs 34%

---

## 3. ICRA2025(旗舰)

**Achieving Human Level Competitive Robot Table Tennis** — ICRA 2025,arXiv:2408.03906

### 架构:分层模块化
- 底层 **17 个 LLC**(11 正手/6 反手 + 4 发球特化),**50Hz 输出 8 维关节速度**;HLC 事件驱动,对手击球后 20ms 内选 LLC,**每球只决策一次**(中途切换会让 LLC 出训练分布)
- **技能描述符** = LLC 能力模型:28k 球态 × 10 次仿真掷球(→280k)记录落台率/击球速度/落点分布,KD-树按初始球态查询;真机数据修正(4 人投喂,每 LLC 91–257 球,25 近邻等权混合)
- 在线适应:H 值 = 简单梯度 bandit,二值落台信号每击更新,跨场持久化 → "第 3 局胜率回升"

### 训练
- **所有 LLC 用 BGS(ES),非 RL** —— 原文明确 BGS 动作更平滑、sim2real 更强,**PPO/SAC 动作"明显更抖"**
- 观测 (8,16) = 8 步 ×(球位速 6 + 关节位 8 + 正反手 one-hot 2)
- 课程:**基础策略 24 亿步(6000 并行 worker)→ 特化微调 3–12 亿步 → 发球特化**;真机数据接地:7 轮对打 + 2 轮发球、3 个月、50+ 对手,球态 14.2k(发球 3.4k)
- 数据采样:"落台率反比"类别采样(快/常速/慢/上旋/无旋/下旋/高球 7 类)+ y 轴镜像

### sim2real(复现最值得偷)
- 球动力学 MuJoCo **椭球流体模型**(实测 Blunt 阻力系数,角阻 = 0)
- **球拍橡胶 = 两个正交被动关节(弹簧-阻尼)显式建模**;**上/下旋双模态恢复**(下旋阻尼 −10³、上旋 ≈0,按触球前自旋动态切换)—— 直接修补 RSS23"仿真不建模自旋"
- 两个 sim2real 塑形项:**网高奖励 + 触球时刻末关节(ABB)目标角度**
- 积分式速度执行器 + 逐关节系统辨识;观测噪声+延迟随机化;FiLM 适配层(2.8k 参数,5k 步上旋球)

### 结果
- 29 场 **45% 胜率**(局 46%、分 49%);初级 100%(分 72%)/中级 55%(分 50%)/高级 0%(分 34%)
- 发球变体仅 20%(下旋分类召回 0.4);上旋 80rad/s 仍回 60%,下旋稍增即 50%→0
- 未披露回合时长/每局拍数

### 数据仓(可直接用)
`google-deepmind/competitive_robot_table_tennis` — 14.2k 初始球态 + 镜像增强

---

## 4. T-RO2022(真机派)

**Learning to Play Table Tennis From Scratch Using Muscular Robots** — T-RO 2022,arXiv:2206.00595
Büchler / Guist / Calandra / Berenz / Schölkopf / Peters(MPI Tübingen / TU Darmstadt / Meta AI)

⚠️ 作者归属:**不是** Tiboni-Kyrki 团队(见[勘误](#8-勘误与注意))。Kyrki 团队姊妹篇:Tiboni et al., *Online Deep Reinforcement Learning for Autonomous Table Tennis*,arXiv:2103.11335。

### 硬件思路(与 Google 线根本不同)
- 自研 4-DOF 拟人臂,8 根 PAM 拮抗驱动(只拉不推,每 DOF 一对)
- PAM 柔性 + 后驱被动吸能 = **硬件级安全**:气压范围限位保护天然兜底,RL 探索随便撞
- PPO(openai/ppo2)+ 1 层 512 tanh 高斯 MLP;100Hz;**150 万真实时间步,无人值守 ~14h18m**,无算法安全约束

### 奖励(密集,公式照抄点)
- 触球后 r_tt = 1 − c·‖b_land − b_des‖^¾(return 版),扣杀再乘球速项;c = 到目标距离归一权重,帽值 r ≥ −0.2
- 未触球每步 r_hit = −min_t‖球拍−球‖(最近距离罚)
- 无平滑/安全正则项 —— 安全性全在硬件

### HYSR(Hybrid Sim and Real)
- **动作施加于真实机器人,球虚拟**:每幕从预录 100 条真实球轨迹(180Hz 视觉跟踪)均匀采样 1 条;触拍前按记录回放,触拍后切反弹模型(仅法向、无旋转,出自 Mülling 2011)推演落点
- 关键:只有球是仿真 → 绕开 PAM 建模,免捡球/发球流水线
- PyBullet 可借鉴:**实采轨迹重放替换合成发球**,消除球模型误差;但整体仿真时机器人侧仍需域随机化兜底

### 结果 & 局限
- return 96% 命中 / 75–77% 回台(表 II 0.75 vs 正文 77% 有出入);smash 12m/s 但仅 29% 回台
- **无 baseline 对照实验**;局限:样本效率低于前作、缆绳摩擦、反弹模型不含旋转、无发球/正反手/对打

### 综述定位
与 Google 线构成 **"瓶颈在物理还是模型"** 对照:硬件柔性换真机安全、150 万真实步换零模型误差(样本零转移的极端);反衬仿真派价值 = 采样效率与低成本迭代。

---

## 5. 四篇对照表

| 维度 | RSS2023 | IROS2020 | ICRA2025 | T-RO2022 |
|---|---|---|---|---|
| 路线 | 仿真 + 零样本 sim2real | 同左(同源前作) | 仿真 + 数据接地 sim2real | **真机端到端 + HYSR** |
| 算法 | BGS(支持 PPO/SAC/BC) | ES(PPO 对照版) | BGS | PPO@真机 |
| 观测 | 8 步 × 关节+球位速 | (8,11) 仅位置 | (8,16) + one-hot | — |
| 动作 | 8 关节速度 @100Hz | 8 关节速度 @100Hz | 8 关节速度 @50Hz | 8 路 PAM 气压增量 @100Hz |
| 奖励关键 | 触球+落台(2.0 帽) | DTR/DCPS/CPT 可抄 | 未披露 + 网高/末端角度塑形 | 落点幅距奖(带公式) |
| 自旋建模 | ✗ 明确不建模 | ✗ 无旋转 | ✓ 双模态恢复系数 | ✗(反弹模型无旋) |
| 物理引擎 | PyBullet | PyBullet | MuJoCo | (真机) |
| 训练规模 | — | 22.7M 幕(ES) | 24 亿步基础策略 | 150 万真机步 |

---

## 6. 综述章节骨架建议

1. **引言**:高动态任务(乒乓/足球/跑酷)为何成 RL 基准 —— 引 Science Robotics 2023 足球、T-RO2022
2. **经典方法**:Matsushima 2005(ILC+LWR)→ DMP/PoWER(Kober 2010)→ IRL(Muelling 2014)
3. **感知子问题**:追踪/轨迹预测/旋转估计(Tebbe ICRA2020 三法对比)
4. **RL 训练路线之争**:仿真派(Google 六连:2003.14398 → i-S2R → GoalsEye → RSS23 → ICRA25)→ 真机派(T-RO2022)— 用"瓶颈在物理还是模型"组织
5. **sim2real 技术栈**:延迟注入 → 域随机化 → 数据接地 → 接触建模(双模态恢复)演进线
6. **竞争与评估**:ICRA2025 用户研究评估方法 → 索尼 Ace(Nature 2026,已发表,2026-04 新闻实锤;事件相机 + RL 挑战精英人类选手)

---

## 7. 复现对齐要点

针对本仓库(PyBullet + PPO/sb3 复现 RSS2023 回球任务)的深读结论:

1. **PPO 平滑性问题有官方背书**:BGS 两论文均明确 PPO/SAC 输出更抖 → 必须自带平滑手段(差分惩罚/平滑正则),与仓库已有的 multi_joint_penalty、软限位控制层、速度控制器探针结论衔接
2. **奖励蓝本**:IROS2020 三个带公式项(DTR/DCPS/CPT)+ 稀疏触球/落台 + 七项成形(系数自定);课程 = 三阶段落点区间收放;发球反解法照搬
3. **延迟注入**:逐组件独立高斯(球观测/臂观测/龙门观测/两路动作),观测插值回放 —— RSS23 基线 1.83 vs 50% 延迟 1.33 的敏感性数据可当复现验证标准
4. **自旋是最大仿真差**:RSS23 不建模、ICRA25 双模态恢复(上/下旋分开阻尼);仓库 corr_x 调研 + 4B 撞击挥速饱和正好落在这一缺口 → 可提"基于接触的旋转模型"作为复现工作的仿真侧贡献
5. **训练分布接地**:可用官方数据仓 14.2k 球态 + 镜像增强 + 落台率反比采样替代均匀随机发球
6. **规模参考**:PPO 通道 32-64-32 量级才追平 ES 的 1K 参数性能;同设定 ES 89% vs PPO 70%(正手稀疏)是合理的期望差

---

## 8. 勘误与注意

- ⚠️ **RSS 2023 最佳论文 = 耶鲁《Time Optimal Ergodic Search》(Dong/Berger/Abraham)**,非乒乓论文。乒乓论文是当年讨论度与媒体关注最高的论文之一,但无奖项归属。来源:[RSS 官方奖项页](https://roboticsconference.org/2023/program/awards/)、[Yale 公告](https://ialab.yale.edu/2023/07/14/rss-best-paper.html)
- ⚠️ **T-RO2022 作者 = Büchler 等(MPI Tübingen)**;Tiboni/Kyrki 团队的真机工作是 arXiv:2103.11335 —— 综述并列引用时勿混
- RSS23 训练奖励系数在 Appendix D(未公开正文);IROS2020 七项成形系数、ES 的 σ/η/worker 数均未公开;ICRA2025 奖励完全未披露 → 复现需自定系数,深读给出的公式形式可作初始值来源
- ICRA2025 论文自身只公布了 arXiv — ICRA 2025 正式版 DOI:10.1109/icra55743.2025.11127501

## 9. 条目级文献清单(综述候选)

### 综述类
| 文献 | 来源/年份 | 定位 |
|---|---|---|
| 乒乓球机器人核心算法研究综述 | CNKI, 2023 | 中文综述,直接对标:旋转测量/强化学习/视觉算法/碰撞模型 |
| 机器人操作技能学习方法综述 | 《自动化学报》 | 中文,RL+示教学习 |
| 基于深度强化学习的机器人操作行为研究综述 | 《机器人》2021 | 中文,DRL 操作应用 |
| 基于模型的机器人强化学习研究综述 | PR&AI 2022 | 中文,MBRL |
| A Review of Physics Simulators for Robotic Applications | IEEE Access 2021 | 物理仿真器横评(PyBullet 定位) |
| Crossing the Reality Gap: A Survey on Sim-to-Real | IEEE Access 2021 | sim2real 三分类 |
| A Survey on Deep RL Algorithms for Robotic Manipulation | Sensors 2023 | DRL 综述 |
| Dexterous Manipulation ... With RL: A Review | Front. Neurorobot. 2022 | 灵巧操作 |
| Dynamic movement primitives: A tutorial survey | IJRR 2023 | DMP 教程 |

### 经典非 RL
- Matsushima et al., A learning approach to robotic table tennis, T-RO **2005**(ILC+LWR 开山)
- Kober & Peters, Policy search for motor primitives, Machine Learning **2010**(PoWER)
- Mülling et al., RL to adjust robot movements to new situations, **RSS 2010**
- Mülling et al., Learning to select and generalize striking movements, IJRR **2013**
- Muelling et al., Learning strategies in table tennis using IRL, Biol. Cybern. **2014**
- Wang et al., Anticipatory action selection for human–robot table tennis, AIJ **2014**
- Online optimal trajectory generation, RAS **2018**(自由时间最优控制)
- Muelling et al., A biomimetic approach to robot table tennis, Adapt. Behav. **2011**(反弹模型出处)

### 感知(追踪/预测/旋转)
- Tebbe et al., Spin Detection in Robotic Table Tennis, **ICRA 2020**(三法对比,Magus 反推最佳)
- Tebbe et al., Reliable Real-Time Ball Tracking, Robotics **2019**(多相机,开源)
- Ball Tracking and Trajectory Prediction for Table-Tennis Robots, Sensors **2020**
- VIDEO-Based Table Tennis Tracking with CNN, Fractals **2022**
- 基于视觉系统的单色乒乓球旋转三维速度测定,《上海体育学院学报》2018
- Spin measurement with asynchronous cameras(T 联赛实战), IJCSS **2024**

### RL × 乒乓(Google 主线六连)
1. Robotic Table Tennis with Model-Free RL, IROS 2020 / arXiv 2003.14398(Stage 0 源头)
2. i-S2R, arXiv 2207.06572(BGS 出处;本仓库已弃 BGS 转 PPO)
3. GoalsEye, arXiv 2210.03662(迭代模仿,真机数小时)
4. RSS 2023 Case Study(复现目标)
5. Achieving Human Level Competitive, ICRA 2025 / arXiv 2408.03906
6. Ace(索尼), Nature **2026**, DOI 10.1038/s41586-026-10338-5 —— **已实锤(2026-08-29 核查)**:2026-04 媒体铺开(SCMP 视频/techxplore 报道),PMC 全文 `PMC13102714`《Outplaying elite table tennis players with an autonomous robot》;**事件相机(event-based vision)+ RL**,与精英人类选手对抗;Sony AI 官网 ace.ai.sony。作竞争评估章节现成素材,不再是展望

### RL × 乒乓(其他团队)
- Büchler et al., T-RO **2022**(PAM 真机端到端 + HYSR,已深读)
- ⚠️ ~~Tiboni et al., arXiv 2103.11335~~ —— **已证伪**:该 arXiv 号是高能物理论文,标题 "Online Deep Reinforcement Learning for Autonomous Table Tennis" 在 arXiv 检索无任何结果(2026-08-24 核实),疑似幻觉引用,勿引用。若确需 Kyrki 团队工作请重新检索核实
- Ball Motion Control Using Time-Series DRL, IEEE Access **2021**(DRL 学自旋估计,±80mm)
- Multi-Modal Table Tennis Robot System, arXiv **2310.19062**(KUKA + 事件相机 + SNN)
- High Speed ... Swinging with MPC, ICRA **2025**(非 RL 对照)
- PACE(人形乒乓), arXiv **2509.21690**(2026-08)
- Stylized Table Tennis Skill Learning, arXiv **2309.08904**(不完整示教)

### PyBullet / sim2real 方法论
- ADR:Solving Rubik's Cube with a Robot Hand, OpenAI **2019**
- Sim-to-Real RL for Deformable Object Manipulation(matas), **2018**
- Transporter Networks, CoRL **2020**
- On the use of simulation in robotics, PNAS **2020**

### 邻近高速敏捷领域
- Learning agile soccer skills for a bipedal robot, Science Robotics **2023**
- Robot Parkour Learning, arXiv 2309.05665
- Robust and Versatile Bipedal Jumping Control, RSS **2023**
- Learning-based legged locomotion: State of the art, IJRR **2024**

### RL × 乒乓(其他团队,2025-2026 新增,2026-08-29 核查)
- **Mastering table tennis with hierarchy: A RL approach with progressive self-play training**, Applied Intelligence **2025-03** —— 分层 + 渐进自对弈出技能,与本仓库 v4 自对弈 → V5 快照池思路同族;条目级(作者/卷期待补检索)

### RL 方法论(受限设定 / 瓶颈分析,2026-08-29 新增)
支撑"受限 RL 设定下什么能学、增量多大"叙事锚点的非乒乓文献:
- **Is Exploration or Optimization the Problem for Deep RL?**, arXiv **2508.01329**(2025-08) —— 实证深 RL 瓶颈常在利用(exploitation)而非探索;可引作"受限任务里天花板在训练动力学而非任务复杂"的论据
- **RL is supervised learning on optimized data**, Levine et al., BAIR blog **2020** —— RL 与监督学习本质关系的权威表述(RL = 在自生成/在线/被探索偏置的数据上做监督)