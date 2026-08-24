# 6 竞技对抗与人形化趋势

> 综述初稿 · 第 6 章。引用暂用 author-year,定稿统一转编号。

## 6.1 评估范式的演进

乒乓球机器人近二十年的评估口径,清晰地映射了任务难度的升级轨迹:

- **成功率口径**(2005–2022):以"命中率/回台率"度量单板能力——Matsushima 2005 报告对拉回合数,RSS 2023 以"触球 +1、落台 +1"的 2.0 评分在 50 幕上求平均(其前作更报告过多达 340 拍的连续对拉,Google Research, 2022);
- **对拉回合口径**(2022):i-S2R 以"连续对拉拍数"(平均 22 拍、最高 150 拍)度量人机协作的持续性;
- **对局胜负口径**(2025—):ICRA 2025 首次以**标准化用户研究**给出对战胜率;2026 年 Ace 更进一步在**官方比赛规则**下与精英/职业选手对抗。

这一演进背后是评估哲学的转变:从"机器人能否回好这一板",到"机器人能否与人对打",再到"机器人能否赢下比赛"。后两个口径需要策略拥有第 2.4 节所述的意图推断与策略选择能力,而不仅仅是最优回球——这正是竞技评估与前代评估的本质区别。

## 6.2 标准化的竞技评估方法

ICRA 2025(Google)与 Ace(Nature 2026,索尼)确立了两个层次的竞技评估模板:

- **对手分级评估**。ICRA 2025 在 29 场全规则对局中让机器人对战从初学者到锦标赛水平的**未见对手**,以"技能分级 × 胜率"报告性能:总胜率 45%,其中对初学者 100%(分球率 72%)、对中级 55%(50%)、对高级 0%(34%);并附带"对初/中级总能赢下首局"的过程性发现——这为"机器智能达到何种人类水平"这一问题提供了可复制的量化答案。
- **官方规则 + 精英对手**。Ace 以事件相机(基于事件的视觉而非帧相机,延迟更低)与无模型 RL 策略结合高带宽机器人硬件,在**官方比赛规则**下迎战精英与职业选手,取得数场胜利并能**稳定回击高速、高旋球**——首次把"战胜人类选手"从表演性质的对拉推进到正式比赛的胜负判定。其共同点在于:对手真实、规则完整、胜负无歧义,且报告了分技能细粒度结果(见下节)。

## 6.3 竞技能力的技术缺口

竞技评估暴露了回球任务从未触及的系统短板。以 ICRA 2025 的消融证据为例:

- **发球是当前最大的弱项**:交替发球变体下成功率仅 20%(1/5 局),根因在于**下旋分类召回率仅 0.4**——视觉旋转分类的高误判直接破坏了发球决策链;
- **下旋回球能力存在明显的"旋转悬崖"**:来球上旋 80 rad/s 时回球率仍约 60%,下旋随转速增大迅速跌至 50% 乃至 0;
- **旋转分层与技能调度的耦合**:高层控制器依赖旋转分类器决定技能选择(HLC,见 4.2.5),分类错误会级联放大到底层执行——感知、策略选择、执行三者的错误率在此场景下相乘。

这些结果共同说明:竞技级乒乓的瓶颈已从"能否打中"转移到"能否分类、调度与应对旋转",与第 3、5 章的自旋缺口形成闭环——感知侧的分层旋转分类、仿真侧的双模态接触建模、策略侧的技能调度,是当前通往更高竞技水平的三个联动抓手。

## 6.4 人形化:从机械臂到全身协调

竞技需求同时推动了平台形态的升级。2025 年底,普渡 TRACE 实验室提出 **PACE**(Physics Augmentation for Coordinated End-to-end RL,ICRA 2026 投稿):以端到端 RL 把**球位观测直接映射到全身关节指令**(击球手臂 + 腿部移动),用轻量预测器增强观测、以物理预测信号构造密集奖励;仿真中命中率 ≥96%、回球成功率 ≥92%,并**零样本迁移**到 23 关节的 Booster T1 人形机器人,展现出侧移与前后步法配合的协调运动。这是"手臂打乒乓"向"人打乒乓"(含步法、重心、全身体势)过渡的首个系统性证据,其与足式机器人运动 RL 研究(Bipedal soccer, 2023;Robot Parkour, 2023)的技术栈正在合流。

需要指出的是,PACE 的评估仍以仿真指标为主、真机为演示级验证;人形平台引入的全身动力学、步法时序与视觉-本体延迟耦合,将给 sim2real(第 5 章)带来全新的挑战。

## 6.5 小结

竞技评估把人机对比推向了标准、可复现的胜负判定,并暴露出旋转感知、技能调度与发球能力等结构性缺口;人形化浪潮则把问题从"击球控制"扩展到"全身运动协调"。两个趋势共同指向本章的结论:机器人乒乓的下一个里程碑,大概率不是"更高的回球率",而是"更完整的运动员能力"——发球、步法、旋转博弈与比赛管理。

---

## 本章参考文献

- Achieving human level competitive robot table tennis. ICRA, 2025. (arXiv:2408.03906; DOI:10.1109/icra55743.2025.11127501)
- Dürr P, et al. Outplaying elite table tennis players with an autonomous robot. Nature, 2026. DOI:10.1038/s41586-026-10338-5. *(Ace,索尼;作者含 Maeda/Stone/Kitano 等 47 人)*
- Hu M, Chen W, Li W, et al. PACE: physics augmentation for coordinated end-to-end reinforcement learning toward versatile humanoid table tennis. arXiv:2509.21690, 2025. (*开源:github.com/purdue-tracelab/TTRL-ICRA2026*)
- Learning agile soccer skills for a bipedal robot with deep reinforcement learning. Science Robotics, 2023. *(邻近:人形竞技运动)*
- Robot parkour learning. arXiv:2309.05665, 2023. *(邻近:高速运动技能库)*
- Mülling K, Boularias A, Mohler B, et al. Learning strategies in table tennis using inverse reinforcement learning. Biological Cybernetics, 2014, 108: 603–619. *(策略层学习的先声)*
- Wang Z, Boularias A, Mülling K, et al. Anticipatory action selection for human-robot table tennis. Artificial Intelligence, 2017, 247: 399–414.
- Matsushima M, Hashimoto T, Takeuchi M, et al. A learning approach to robotic table tennis. IEEE Transactions on Robotics, 2005, 21(4): 767–771.
- D'Ambrosio D B, et al. Robotic table tennis: a case study into a high speed learning system. RSS, 2023. (arXiv:2309.03315)
- Abeyruwan S, Graesser L, D'Ambrosio D B, et al. i-Sim2Real: reinforcement learning of robotic policies in tight human-robot interaction loops. arXiv:2207.06572, 2022.
- Google Research. Table tennis: a research platform for agile robotics. 2022. https://research.google/blog/table-tennis-a-research-platform-for-agile-robitics/