# 3 感知与预测:球检测、轨迹预测与旋转估计

> 综述初稿 · 第 3 章。引用暂用 author-year,定稿统一转编号。

## 3.1 问题定义与感知流水线

乒乓球机器人的感知子问题可拆为四级流水线:**球检测 → 实时跟踪 → 轨迹预测 → 旋转(自旋)估计**。视觉模块位于整个系统的输入端,其性能以两个指标度量:(a) **时延与采样率**——球观测延迟必须控制在几十毫秒量级(Google 系统的球观测延迟约 40 ms,标准差 8.2 ms),采样率则直接影响轨迹外推精度(D'Ambrosio et al., 2023);(b) **鲁棒性**——高速运动、运动模糊、光照变化与多目标干扰都会引入离群量测,必须被可靠剔除或补偿。

值得注意的是,在仿真训练框架中"感知"环节通常被直接替换为**真值状态加噪声**的近似(见第 5 章),因此感知质量通过"延迟与噪声的分布形状"直接影响 sim2real 迁移的成败——本章所述的感知手段,同时也是第 5 章仿真建模的对象。

## 3.2 球检测与多相机跟踪

**多相机一致性校验**是该子领域最稳健的工程做法。Gómez-González 等(2019)(Robotics)提出以多台相机对同一球的检测结果做交叉一致性判断:单相机的启发式离群滤波被"相机间互验"替代,任何与多数相机不一致的单相机检测直接被丢弃。该方案开源,统计上相机数量越多、跟踪鲁棒性越高;作者在一套真实乒乓机器人平台上验证,移除全部原有启发式滤波后,现有策略的性能反而略有提升——说明"冗余感知 + 统计筛选"优于"单传感器 + 专家启发式"。

大型系统进一步把检测与跟踪并入高性能流水线:Google 的旗舰系统以 GPU 上的目标检测与跟踪(基于 TensorFlow)作为视觉前端,配合实测延迟的高斯模型与观测缓冲插值,实现了 40 ms 量级的稳定球观测(D'Ambrosio et al., 2023)。真机端到端训练路线则依赖**高采样率跟踪**作为数据源:气动肌肉系统以 180 Hz 视觉跟踪录制真实球轨迹,作为混合训练(HYSR,见第 4 章)中虚拟回放的标准数据(Büchler et al., 2022)。

## 3.3 轨迹预测:物理模型与学习方法

来球的拦截依赖于对未来数百毫秒球位姿的预测,方法可分为物理建模与统计学习两大类。

**物理模型**描述重力、空气阻力(常用 Blunt 测力模型)与马格努斯效应(由自旋产生的横向力),并通过弹性碰撞模型衔接触台/触拍后的运动;其优点是外推机制可解释,但要求高采样率、高精度测量设备,且对自旋等隐含状态极为敏感——自旋估计误差会被马格努斯项放大为轨迹偏差。

**统计学习**方法规避了显式气动标定。Lin 等(2020)(Sensors)将球的飞行划分为"发球→落点"与"落点→击球"两段抛物线,以**双神经网络**分别学习:以真实轨迹训练的误差为 39.6 mm(双网络)vs 42.9 mm(单网络),真机验证均值 36.6 mm、标准差 18.8 mm;当改用物理模型生成 330 条仿真轨迹训练时,学习模型在 30 次测试中取得 97% 成功率,显著高于物理模型本身的 70%——说明学习模型对建模误差的容忍度更高。此后,基于卷积时序网络(Fractals, 2022)与时序特征复用网络(Sensors, 2023)的跟踪-预测一体化方法相继出现,检测与预测的界限正被端到端学习逐步抹平。

## 3.4 旋转估计

自旋是乒乓球感知中最困难、也最具决定性的变量:它经由马格努斯效应改变轨迹,又直接决定回球时拍面应施加的切向冲量。其估计难点在于**球面纹理稀少**,旋转量难以从单帧外观直接读出。

**Tebbe 等(2020)**(ICRA)系统对比了三种估计方法,是这一问题的代表工作:

1. **高速相机标志跟踪**:以 380 Hz 高速相机拍摄飞行中的球,用背景差分定位球面商标位置、逐帧差分推算转速;
2. **CNN 朝向回归**:以卷积网络直接从图像预测商标朝向;
3. **轨迹反推**:忽略外观,仅用球轨迹数据经马格努斯效应反解旋转(该法精度最高,并被用于其真机演示)。

作者最终在真实对拉中验证了"轨迹反推法"驱动的机器人能应对多种旋转类型的来球。作为对照,**Yang 等(2021)**(IEEE Access)以强化学习隐式估计自旋效应(详见第 4 章),在真机上取得约 80 mm 落点误差与高于 70% 的上台率,说明"隐式学习旋转效应"亦是一条可行路线。

旋转测量的另一条应用线是**赛场转播**:Tamaki 等(2024)(IJCSS)以多台**非同步普通相机**(无需高速相机或同步快门)实现了发球旋转测量,中位转速误差 0.78 rps、旋转轴误差 12.5°,可区分 30° 旋转轴差异(95.8% 置信),并在日本 T 联赛直播中成功测出 92.1% 的发球——这表明视觉旋转估计已达到广播级可用,但距机器人闭环所需的毫秒级低延迟估计仍有距离。

**重要现状**:仿真侧的旋转建模至今落后于感知侧。Google 的系统数据明确承认"仿真未正确建模自旋",只能以调参补偿(D'Ambrosio et al., 2023);直到 2025 年的竞技系统才以上/下旋分离的双模态恢复系数显式建模(见第 5 章)。感知上"已能测准",仿真上"仍不建模",构成了当前乒乓球机器人研究中最具代表性的现实鸿沟。

## 3.5 感知与学习的耦合

从系统集成的视角看,感知模块与学习策略之间存在强耦合,其规律可直接指导系统设计:

- **延迟比噪声更致命**。RSS 系统的感知鲁棒性实验表明:帧率降至 50 FPS 或延迟增至 150 ms 时,策略性能骤降(挥拍过晚、球落网);而中等强度零均值噪声下的性能下降是平缓的(D'Ambrosio et al., 2023)。这提示感知开销应优先投向"降低延迟与抖动",而非"提高检测精度"。
- **非零均值偏差是隐蔽杀手**。同一研究显示,±1–7 cm 的非零均值观测偏差造成的性能损失,约等于 ±8 cm 的零均值噪声——标定误差比随机噪声更难以被策略"平均掉"。
- **仿真侧以噪声注入替代真实感知**。端到端策略在仿真中消费的是"加噪真值",这要求仿真噪声的分布形状贴近真实传感器的统计特性(含延迟的相关结构),否则零样本迁移会失败——这一接口处的不匹配是第 5 章各类技术的主要靶点。

综上,感知子领域已经形成了"多相机冗余 + 跟踪-预测学习化 + 旋转估计多法并进"的成熟骨架;而其尚未解决的问题(低延迟自旋估计、仿真旋转建模)恰好落在机器人闭环与 sim2real 的交界处,将在第 5 章与第 7 章继续展开。

---

## 本章参考文献

- Gómez-González S, Nemmour Y, Schölkopf B, et al. Reliable real-time ball tracking for robot table tennis. Robotics, 2019, 8(4): 90.
- Tebbe J, Klamt L, Zell A. Spin detection in robotic table tennis. ICRA, 2020.
- Lin H-I, Yu Z, Huang Y-C. Ball tracking and trajectory prediction for table-tennis robots. Sensors, 2020, 20(2): 333.
- Li H, Ali S G, Zhang J, et al. Video-based table tennis tracking and trajectory prediction using spatial-temporal CNNs based on deep learning. Fractals, 2022, 30(9).
- Li W, Liu X, An K, et al. Table tennis track detection based on temporal feature multiplexing network. Sensors, 2023, 23(3): 1726.
- 基于视觉系统的乒乓球旋转速度估计相关研究. 《上海体育学院学报》, 2018(6). *(篇名与作者待核,见 literature_review_notes.md §9)*
- Tamaki S, Yamagata S, Hashizume S. Spin measurement system for table tennis balls based on asynchronous non-high-speed cameras. International Journal of Computer Science in Sport, 2024, 23: 37–53.
- D'Ambrosio D B, et al. Robotic table tennis: a case study into a high speed learning system. RSS, 2023. (arXiv:2309.03315)
- Büchler D, Guist S, Calandra R, et al. Learning to play table tennis from scratch using muscular robots. IEEE Transactions on Robotics, 2022. (arXiv:2206.00595)
- Yang L, Zhang H, Zhu X, et al. Ball motion control in the table tennis robot system using time-series deep reinforcement learning. IEEE Access, 2021, 9: 99816–99827.