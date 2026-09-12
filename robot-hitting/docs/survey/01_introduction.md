# 1 引言

> 综述初稿 · 第 1 章。引用暂用 author-year 格式,定稿整合时统一转为 [n] 编号。
> 素材来源:`../literature_review_notes.md`(全文深读 4 篇 + 条目级检索)。

## 1.1 研究背景与意义

乒乓球运动是机器人学研究中最具挑战性的动态任务之一。球以最高约 9 m/s 的速度运动(职业运动员可达业余水平的三倍),从观察到回击的决策时间被压缩到百毫秒量级,同时要求毫秒级的时机精度与毫米级的落点控制(D'Ambrosio et al., 2023)。这类"高速动态接触任务"将感知、预测、运动规划与底层控制置于严格的延迟预算之下,构成一个天然的端到端全链路试验场,也是近年来强化学习(Reinforcement Learning, RL)算法在真实物理系统中接受检验的标尺任务。

乒乓球机器人研究的学术价值体现在两个层面。其一,它以受限的物理规模(单臂、单球、标准球台)承载了与现实自主系统相同的核心难题——高速目标拦截、含摩擦与自旋的气动建模、低延迟闭环、以及真实环境的未知扰动,因而被视为"敏捷机器人技术的研究平台"(Google Research, 2022)。其二,其性能可客观度量(回球成功率、落点精度、对战胜率),并且存在与人类运动员直接对比的明确基准,这使乒乓球与双足足球(Learning Agile Soccer Skills, 2023)、跑酷(Robot Parkour Learning, 2023)等任务一同,成为评估学习型控制方法真实泛化能力的代表性场景。2026 年,索尼团队在 *Nature* 上报道了首个能在竞技对抗中击败精英运动员的自主乒乓球智能体 Ace(Ace, 2026),标志着该领域从实验室演示迈向了"类人水平"的临界点。

## 1.2 技术挑战

乒乓球机器人面对的核心挑战可归纳为四个方面(D'Ambrosio et al., 2023 的系统性研究表明,这四个方面也是决定系统成败的关键因素):

**低延迟感知与控制。** 球飞行时间通常在数百毫秒量级,而感知、推理、执行各环节都会消耗预算。Google 系统的实测表明,仅球观测一项就有约 40 ms 延迟,动作执行延迟约 70 ms(D'Ambrosio et al., 2023);仿真实验显示,延迟建模出现 50% 偏差即导致零样本迁移性能显著下降,而完全去除延迟建模则使系统崩溃。这对感知子系统(高速相机、目标跟踪)、决策频率(战略层面多为 100 Hz 关节指令)与执行机构(高速机械臂)提出了苛刻的端到端要求。

**气动建模与自旋不确定性。** 乒乓球的自旋会通过马格努斯效应显著改变飞行轨迹,是决定回球质量的关键因素;但由于球面纹理稀少,视觉估计自旋至今仍是开放问题(Tebbe et al., 2020)。更为根本的是,甚至连 Google 的旗舰仿真系统也明确承认"仿真未正确建模自旋"(D'Ambrosio et al., 2023);直到 2025 年的竞技系统才以上/下旋分离的双模态接触模型对其显式建模(2408.03906)。这构成了仿真与真实之间存在的主要"现实鸿沟"(reality gap)之一。

**高速接触的动力学建模。** 球拍与球的碰撞发生在毫秒级时间尺度,其冲量方向取决于碰撞时刻拍面姿态与相对速度;碰撞恢复系数的取值及其对称性(上旋/下旋)直接决定回球轨迹,是策略学习中最敏感、也最难以标定的环节。

**训练安全性。** 端到端无模型 RL 需要在高速、高加速度状态下大量试错,真机训练极易损坏设备。这催生了两条截然不同的解决路线:一是在仿真中训练、零样本迁移至真机(仿真派,详见第 4 章);二是通过硬件设计(如气动人工肌肉的被动柔顺)使真机探索本身安全(真机派,详见第 4 章)。两条路线围绕"瓶颈究竟在物理建模还是在学习方法"展开了对这一领域的根本性争论,后文将详述。

## 1.3 研究现状概览

乒乓球机器人的研究脉络大致可分为三个阶段。

**经典建模时期(2005—2014)。** 早期工作将任务分解为"预测击球点—规划挥拍轨迹—学习碰撞映射"三个子问题。Matsushima 等(2005)以局部加权回归学习三张输入输出映射并结合迭代学习控制,首次实现了与人类连续对拉的乒乓球机器人;Mülling 与 Peters 等(2010, 2013)以动态运动基元(DMP)与策略搜索(PoWER)将击球动作参数化,使机器人能在线泛化与自我改进;Mülling 等(2014)进一步引入逆强化学习来学习比赛层面策略。这一时期的共性是以"物理直觉 + 统计学习"为主,尚未形成端到端学习范式。

**端到端强化学习时期(2020 至今,仿真派)。** 以 Google DeepMind 为代表的团队证明了纯数据驱动路线的可行性:先以进化策略(ES/BGS)在 PyBullet 仿真中从零学习 100 Hz 关节级策略并实现多模态(正手/反手)的涌现(Model-Free RL, 2020),再发展为面向人机对抗的仿真-真机闭环(i-S2R, 2022)、面向落点控制的高样本效率迭代模仿(GoalsEye, 2022),最终于 2023 年系统性地揭示了延迟、分布偏移、感知鲁棒性与动作空间选择对零样本迁移的决定性影响(D'Ambrosio et al., 2023),并进一步在该框架上构建了首个达到业余人类竞技水平的对抗系统(2408.03906, 2025)。

**真机学习时期(2022 至今,真机派)。** 与之平行,另一条路线坚持在真实机器人上直接学习:Büchler 等(2022)以气动人工肌肉驱动的手臂,凭借硬件级柔顺与限位保护,无人值守地在真机上完成 150 万时间步的无模型 RL 训练,首次实现了全程真机、从零开始的乒乓球学习;此类工作以"样本零转移"换取了"模型零误差",与仿真派形成鲜明对照。

值得注意的是,感知子问题(球追踪、轨迹预测、旋转估计)构成两条路线共同的底层支撑(Gómez-González et al., 2019; Tebbe et al., 2020);而 2024 年以来的竞争对抗研究(Ace, 2026)与类人形平台(PACE, 2025)则预示着该领域正在向"竞技智能"与"人形化"两个方向延伸。

## 1.4 本文综述范围与组织

与已有的乒乓球机器人综述(如《乒乓球机器人核心算法研究综述》,2023,侧重视觉算法与碰撞模型)不同,本文以**强化学习的方法论演进**为主线,时间跨度覆盖 2005—2026 年,试图回答三个问题:(一) 从经典建模到端到端学习,方法主线如何更替、各自贡献何在;(二) 仿真训练与真机训练两条路线为何分化、各自瓶颈何在;(三) 高速动态任务中,sim2real 迁移的关键技术要素是什么。

全文组织如下:第 2 章介绍经典方法(预测、规划与参数化运动基元);第 3 章综述感知与预测子问题(球追踪、轨迹预测、自旋估计);第 4 章详述强化学习路线,先按仿真派与真机派两条主线展开,再补入 2025–2026 年的专业级推进与高自由度平台两条新线索;第 5 章剖析 sim2real 关键技术(延迟注入、域随机化、数据接地与接触建模);第 6 章讨论竞争对抗评估与人形化趋势;第 7 章总结开放问题并展望。

---

## 本章参考文献

- D'Ambrosio D B, et al. Robotic table tennis: a case study into a high speed learning system. Robotics: Science and Systems (RSS), 2023. (arXiv:2309.03315)
- Gao W, Graesser L, Choromanski K, et al. Robotic table tennis with model-free reinforcement learning. IROS, 2020.
- Abeyruwan S, Graesser L, D'Ambrosio D B, et al. i-Sim2Real: reinforcement learning of robotic policies in tight human-robot interaction loops. arXiv:2207.06572, 2022.
- Ding T, Graesser L, Abeyruwan S, et al. GoalsEye: learning high speed precision table tennis on a physical robot. arXiv:2210.03662, 2022.
- Matsushima M, Hashimoto T, Takeuchi M, et al. A learning approach to robotic table tennis. IEEE Transactions on Robotics, 2005, 21(4): 767–771.
- Kober J, Peters J. Policy search for motor primitives in robotics. Machine Learning, 2010, 84(1-2): 171–203.
- Mülling K, Kober J, Kroemer O, et al. Learning to select and generalize striking movements in robot table tennis. Int. J. Robotics Research, 2013, 32(3): 263–279.
- Mülling K, et al. Reinforcement learning to adjust robot movements to new situations. RSS, 2010.
- Mülling K, Boularias A, Mohler B, et al. Learning strategies in table tennis using inverse reinforcement learning. Biological Cybernetics, 2014, 108: 603–619.
- Tebbe J, Klamt L, Zell A. Spin detection in robotic table tennis. ICRA, 2020.
- Gómez-González S, Nemmour Y, Schölkopf B, et al. Reliable real-time ball tracking for robot table tennis. Robotics, 2019, 8(4): 90.
- Google Research. Table tennis: a research platform for agile robotics. 2022. https://research.google/blog/table-tennis-a-research-platform-for-agile-robitics/
- Büchler D, Guist S, Calandra R, et al. Learning to play table tennis from scratch using muscular robots. IEEE Transactions on Robotics, 2022. (arXiv:2206.00595)
- ACE: outplaying elite table tennis players with an autonomous robot. Nature, 2026, 10.1038/s41586-026-10338-5.
- PACE: 物理增强协同端到端强化学习,实现通用人形乒乓球. arXiv:2509.21690, 2025.
- 乒乓球机器人核心算法研究综述. 2023(12). *(期刊名待核实,见 literature_review_notes.md §9)*
- Learning agile soccer skills for a bipedal robot with deep reinforcement learning. Science Robotics, 2023.
- Robot Parkour Learning. arXiv:2309.05665, 2023.
- Achieving Human Level Competitive Robot Table Tennis. ICRA, 2025. (arXiv:2408.03906;正文中简称"竞技系统, 2408.03906")

*注:标注"(2408.03906, 2025)"的条目即前文 ICRA 2025 竞技系统 Achieving Human Level Competitive Robot Table Tennis(详见第 4 章正文),引用编号待全书整合时统一。*