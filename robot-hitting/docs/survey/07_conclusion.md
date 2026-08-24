# 7 结论与展望

> 综述初稿 · 第 7 章(终章)。引用暂用 author-year,定稿统一转编号。

## 7.1 全文回顾

本综述以强化学习的方法论演进为主线,系统梳理了 2005—2026 年乒乓球机器人研究的完整脉络,在此回答引言提出的三个问题。

**其一,方法主线如何更替?** 第 2 章展示的经典范式(2005—2016)以"预测—规划—学习"的模块化分解为骨架,以局部加权回归、DMP/PoWER 与 ILC 为工具,证明了高速击球可实现(与人对拉的起点),但其性能上限受制于显式建模代价与模块间误差传递。第 4 章展示的端到端 RL 范式以"策略网络隐式表达时间结构与多模态"替代显式建模,用仿真内的大规模试错(最多 24 亿步)置换手工标定;两条范式并非替代而是接力——经典方法留下的任务分解信息流、反弹模型(至今仍是 HYSR 的碰撞器)与评估口径,至今仍是 RL 系统的基本骨架。

**其二,仿真与真机两条路线为何分化、瓶颈何在?** 分化源于安全成本:仿真派以零成本的并行采样换取了惊人的数据规模,代价是第 5 章详述的现实鸿沟;真机派以 150 万真实时间步换取了零模型误差,代价是硬件安全设计与时标约束。两条路线的瓶颈因此互为镜像——仿真派的瓶颈在物理可信度(自旋与接触建模)、真机派的瓶颈在样本规模与探索安全;而 HYSR 的真实轨迹回放与 ICRA 2025 的数据接地在方法论上的合流表明,当下的实用立场是**以仿真为主体、以真实数据为锚**的混合路线。

**其三,sim2real 的关键要素是什么?** 第 5 章归纳出四条:机制优先、随机化兜底;延迟与噪声的统计形状决定成败;训练分布必须接地;接触与自旋是乒乓独有的最大缺口。这三组结论共同指向一个更一般的判断:**在高速动态物理任务上,真正稀缺的不是更聪明的梯度算法,而是"分布工程"——对训练分布、延迟分布、参数分布的建模与控制,已经取代算法创新成为系统性能的主要杠杆**(RSS 2023 的系统研究正是这一判断的官方背书)。

## 7.2 开放问题

综合前文,以下问题构成近年内的研究前沿:

1. **低延迟、高鲁棒的自旋感知与建模闭环**。视觉旋转估计已达广播级精度(T 联赛 92.1% 发球测量),但机器人闭环所需的毫秒级、鲁棒估计仍缺位;仿真侧虽出现双模态接触建模,其与真实球拍橡胶物理的差距仍未量化。感知(第 3 章)与建模(第 5 章)两侧缺口共同阻塞了"旋转博弈"这一竞技能力。
2. **平滑且样本高效的策略梯度方法**。BGS 两代论文记录了 PPO/SAC 在高速任务上输出抖动、迁移变差的实证;在策略梯度主流化的当下,面向高速任务的平滑正则、动作限幅与软限位研究仍然不足,是算法层面最明确的空白。
3. **技能库的组合泛化与在线获取**。ICRA 2025 的 17 技能库 + 描述符架构依赖人工编排与数月数据;如何让技能自动生成、组合并随对手在线演化,是竞技级系统的下一步结构性问题。
4. **标准化的竞技评估基准**。ICRA 2025 的 29 场研究与 Ace 的官方规则比赛树立了先例,但尚未形成公开的对手池、比赛协议与分级(Elo 式)体系;缺乏基准也阻碍了跨机构结果的可比性。
5. **人形化的全身迁移**。PACE 的人形零样本迁移仍是演示级;步法、重心与上位击球的耦合,以及视觉-本体延迟在人形尺度上的影响,是全新的 sim2real 课题。

## 7.3 展望

在此之上,三个趋势值得注意。**其一,仿真向"机制真实"演进**:事件相机与更细的接触模型(双模态恢复、被动关节球拍)显示,乒乓仿真正从"参数近似"走向"机理建模",预计旋转、台面振动等细节会成为后续工作的一致方向。**其二,评估向竞技体育回归**:从回球率走向对局胜负与对手分级,意味着研究目标从"控制问题"上升为"竞技智能问题",这也为中国乒乓球学科与机器人学的交叉提供了独特的研究纵深。**其三,人与机器人关系的重构**:从"对抗"走向"陪练与教学",GoalsEye 与 i-S2R 已展示机器人与人类共同演化的雏形,其在训练辅助、运动康复与青少年教学上的应用价值,可能比竞技本身更为深远。

---

## 本章参考文献

- D'Ambrosio D B, et al. Robotic table tennis: a case study into a high speed learning system. RSS, 2023. (arXiv:2309.03315)
- Achieving human level competitive robot table tennis. ICRA, 2025. (arXiv:2408.03906)
- Dürr P, et al. Outplaying elite table tennis players with an autonomous robot. Nature, 2026. DOI:10.1038/s41586-026-10338-5.
- Hu M, Chen W, Li W, et al. PACE: physics augmentation for coordinated end-to-end reinforcement learning toward versatile humanoid table tennis. arXiv:2509.21690, 2025.
- Büchler D, Guist S, Calandra R, et al. Learning to play table tennis from scratch using muscular robots. IEEE Transactions on Robotics, 2022. (arXiv:2206.00595)
- Ding T, Graesser L, Abeyruwan S, et al. GoalsEye: learning high speed precision table tennis on a physical robot. arXiv:2210.03662, 2022.
- i-S2R: reinforcement learning of robotic policies in tight human-robot interaction loops. arXiv:2207.06572, 2022.
- Tamaki S, Yamagata S, Hashizume S. Spin measurement system for table tennis balls based on asynchronous non-high-speed cameras. IJCSS, 2024.