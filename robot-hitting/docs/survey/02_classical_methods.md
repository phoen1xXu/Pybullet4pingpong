# 2 经典方法:预测、规划与参数化运动基元

> 综述初稿 · 第 2 章。时间跨度 2005—2016。引用暂用 author-year,定稿统一转编号。

## 2.1 问题分解框架

在端到端学习范式出现之前,乒乓球机器人研究普遍遵循"**预测—规划—学习**"的三段式分解:首先利用视觉追踪估计球的飞行状态并**预测击球时机与位置**;然后据此**规划挥拍轨迹**;最后通过统计学习或迭代学习建立碰撞前后的映射关系,使回球落到期望目标。这一分解的经典范式由 **Matsushima 等(2005)** 确立(T-RO),其系统由三张"输入输出映射表"构成:

1. **击球预测映射**:由入球状态(位置、速度等)预测击球时刻球的位置与速度;
2. **碰撞映射**:描述球与拍碰撞前后速度的变化关系;
3. **落点映射**:由击球后球速推算回球落点与飞行时间。

三张映射均以**局部加权回归(LWR)** 从数据中学习;挥拍运动则以**迭代学习控制(ILC)** 以纯前馈方式逐步修正,使球拍精确复现目标击球状态。该系统在真实平台上实现了与人类对手的连续对拉,奠定了后续十余年"基于模型 + 统计学习"研究路线的基本盘:将高速动态任务分解为可独立建模的子问题,再以模块化方式组装成完整系统。

这一分解结构深远地影响了后续工作:直到当前的最新技术(见第 3、4 章),"入球状态 → 击球决策 → 碰撞建模 → 落点控制"的信息流依然是所有系统的共性骨架;差异仅在于各环节由"显式模型 + 解析规划"承担,还是由策略网络隐式承担。

## 2.2 参数化运动基元与策略搜索

三段式框架的规划环节长期依赖**手工设计的轨迹生成器**。**Kober 与 Peters(2010)** 系统化地提出以**动态运动基元(DMP)** 参数化击球动作:将一次挥拍表示为一个二阶动力学系统的弛豫过程,动作风格由一组可调"元参数"(meta-parameters,如目标姿态、运动时长、幅值)决定;在此基础上,以**策略搜索方法 PoWER(基于加权回归的期望最大化)** 学习从场景特征到元参数的映射,使机器人能够在相似情境间泛化击球动作。与其同源的 **Mülling 等(2010)** 进一步在 RSS 上提出**核化奖励加权回归(KRWR)**,将"从演示中初始化、由自探索改进"的学习范式推广到更广的情境空间;两篇工作分别在飞镖投掷与乒乓球击打任务上完成了仿真与真机验证。

在与人对抗的真实场景中,单一基元难以覆盖全部来球种类。**Mülling 等(2013)**(IJRR)提出**运动基元混合(MoMP)**:先通过**运动示教(kinesthetic teach-in)** 让非专业引导者引导机械臂完成多类正手/反手击球,将示教轨迹编译为一组基元;再学习一个"混合策略",在运行时**选择并内插**合适的基元以应对当前来球,并在与人类对打过程中**在线更新**。该工作首次在拟人机械臂上展示了"有限示教基元 + 在线泛化"足以支撑真实对抗,但其依赖的核心假设——任务空间可用少量基元覆盖——也界定了此类方法的能力上限。

## 2.3 仿生轨迹生成与最优规划

轨迹生成环节的另一条线索是**仿生学建模**。**Mülling 等(2011)**(Adaptive Behavior)在人臂运动分析的基础上提出两个关键假说:

- **离散运动阶段假说**:挥拍由"后摆—挥击—跟随"等离散阶段串联;
- **虚拟击球点假说**:神经系统不以完整球轨迹规划,而以一个先验的"理想击球点"(含期望时机、位置、姿态)组织动作,再通过阶段时长缩放适应实际来球。

该模型不仅产生类人且鲁棒的挥拍,还提供了一个**简洁的碰撞后反弹模型**(仅考虑法向冲量、忽略旋转),其影响远超仿生学本身——十余年后,真机端到端训练系统(TRO 2022,见第 4 章)依然以此反弹模型作为混合训练中回球推演的默认碰撞器。

规划环节的另一进展来自**最优控制**。经典系统普遍采用**固定虚拟击球平面**:在所有来球上预先规定一个击球平面,轨迹生成仅在该平面内搜索。**Koç 等(2018)**(RAS)从理论上指出其局限:固定平面会约束击球风格、产生非自然的应对(如对极端来球不得不让位)。为此他们提出**自由时间最优控制**框架,将"何时何地触球"本身纳入优化,衍生出"主动型"(Focused)与"防守型"(Defensive)两种规划器,并支持在球飞行过程中用新观测量在线修正轨迹;实验表明其回球成功率优于固定虚拟击球平面基线。

与之互补,**Huang 等(2016)**(Humanoids)提出了**联合学习轨迹生成与击球点预测**的框架:用预测映射直接输出球**落地后的整体反弹轨迹**,并引入一个相关性函数把笛卡尔球拍轨迹映射为关节轨迹(免去逆运动学),再用强化学习在关节层面修整轨迹末端,使击球点精度显著提升——这是"模块化框架 + 局部 RL 微调"的早期结合例证,可视为第 4 章端到端路线的前奏。

## 2.4 比赛层面策略学习

上述工作均聚焦"如何打好一板";**策略层面(该打哪种球、打向哪里)** 的学习直到 **Mülling 等(2014)**(Biological Cybernetics)才得到系统研究。他们以**逆强化学习(IRL)** 从职业比赛数据中反演回报函数,使机器人学会依据局面(来球位置、自身位置)在回球深度/角度等策略维度上做选择,而不是简单地把每个球都回向同一个目标。与之相关的 **Wang 等(2017)**(Artificial Intelligence)研究了**预判性动作选择**:通过贝叶斯推断预测对手下一步击球意图,使机器人提前开始移动,从而缓解高速竞技中的反应时间压力。

这两项工作共同指出:乒乓竞技的性能上限不仅取决于击球能力,还取决于"意图推断—策略选择—提前动作"的时序编排能力;这一认识在 2025 年竞技系统中(第 4 章)以"高层策略控制器 + 技能描述符"的形式得到延续。

## 2.5 经典方法的局限

纵观 2005—2016 年的经典路线,其共同瓶颈可归纳为四点:

1. **规律的显式建模代价高昂**:碰撞映射、落点映射、反弹模型均需针对具体球拍/球台标定,且对自旋、气流等未建模因素非常敏感;旋转一旦显著,回归与仿生模型迅速退化(此问题至今未彻底解决,见第 5 章)。
2. **规划器与执行器解耦导致误差传递**:预测误差、规划误差、跟踪误差逐级放大,多连杆高速运动下的关节限位与动力学非线性进一步压缩了可规划空间(RAS 2018 即针对击球平面过约束而起)。
3. **基元库的覆盖能力有限**:MoMP 依赖示教基元的完备性,面对对抗中的极端来球缺乏系统性泛化手段。
4. **策略层与执行层分离**:IRL 学到的策略目标无法端到端地反向传播到动作层,系统整体性能受限于最弱模块。

因此,即便单模块性能不断提升,"手写组件 + 独立标定"的组装模式在高对抗强度下迅速触及天花板。2018 年前后,以深度强化学习直接学习高速关节级策略的新范式开始兴起——它用"仿真中大量试错"替代"显式建模",用"策略网络隐式表达时序与多模态"替代"基元库枚举",这一范式转移将是本文第 4 章的主题。

---

## 本章参考文献

- Matsushima M, Hashimoto T, Takeuchi M, et al. A learning approach to robotic table tennis. IEEE Transactions on Robotics, 2005, 21(4): 767–771.
- Kober J, Peters J. Policy search for motor primitives in robotics. Machine Learning, 2010, 84(1-2): 171–203.
- Mülling K, et al. Reinforcement learning to adjust robot movements to new situations. RSS, 2010.
- Mülling K, Kober J, Kroemer O, et al. Learning to select and generalize striking movements in robot table tennis. The International Journal of Robotics Research, 2013, 32(3): 263–279.
- Mülling K, Boularias A, Mohler B J, et al. Learning strategies in table tennis using inverse reinforcement learning. Biological Cybernetics, 2014, 108: 603–619.
- Wang Z, Boularias A, Mülling K, et al. Anticipatory action selection for human–robot table tennis. Artificial Intelligence, 2017, 247: 399–414.
- Mülling K, Kober J, Peters J. A biomimetic approach to robot table tennis. Adaptive Behavior, 2011, 19(5): 359–376.
- Mülling K, Kober J, Peters J. A biomimetic approach to robot table tennis. IROS, 2010. *(仿真+Barrett WAM 单板正手验证版,与 Adaptive Behavior 版同源)*
- Koç O, Maeda G J, Peters J. Online optimal trajectory generation for robot table tennis. Robotics and Autonomous Systems, 2018, 105: 121–137.
- Huang Y, Buchler D, Koç O, et al. Jointly learning trajectory generation and hitting point prediction in robot table tennis. IEEE-RAS International Conference on Humanoid Robots (Humanoids), 2016. *(注:Huang 一作;共同作者 Büchler 即 T-RO2022 真机派工作的一作,MPI 学派一脉相承)*
- Büchler D, et al. Learning to play table tennis from scratch using muscular robots. IEEE Transactions on Robotics, 2022. (arXiv:2206.00595;反弹模型引用出处)