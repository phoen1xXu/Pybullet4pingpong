# 报告二文献引用清单（草稿）

> 用途：报告二（第二次季度报告）加文献引用的素材底稿——先定清单与节次映射，再接入 md 正文与双栏 tex。
> 日期：2026-09-01。现状：报告二全文**零引用**（`ieee_dual/q2_report_ieee.tex` 无 `\cite`、无参考文献节；报告三至五同样没有，本文体例将成为全系列先例）。
> 书目核验：ABB 手册文档号/版次/年份取自 PDF 文档页（Document ID 3HAC064993-001，Revision S，2024-12-20，`E:\2506\PDFs\ABB\`）；RSS2023 前三作者经 arXiv/DBLP 核验（2026-09-01）；IROS2020 引自 `survey/04_rl_routes.md` 参考文献表（DOI 已载）。未编造任何条目。

## 0. 组织原则

- **A 类（8 条）**＝写作过程中实际依赖的外部资料：正文已点名或素材文档实锤。第 6 章整章压在 A1 上；平台选型与"RL 速度动作通道"叙事压在 A7/A8 上。
- **B 类（6 条）**＝正文方法公式的理论出处：§3–§4 用了 PD、重力补偿（逆动力学）、雅可比伪逆、阻尼最小二乘、梯形/五次插值、SAC 等通行内容，写作时未挂出处，加引用时按学术惯例补挂教科书与原始文献。
- 引文体例沿用 `survey/` 各章参考文献表（GB/T 7714 风格，et al.）；最终编号按正文首现顺序重排，本文用 A/B 编号定位。

---

## 1. A 类：写作实际依赖的外部资料

### A1（主依据）ABB IRB 1100 产品规格手册

**条目**：ABB Robotics. Product specification — IRB 1100: 3HAC064993-001, Revision S [Z]. Zürich: ABB Robotics, 2024（© ABB 2019–2024）.
**实物**：`E:\2506\PDFs\ABB\3HAC064993 PS IRB 1100-en.pdf`（仓库内无副本，引用时以文档号 3HAC064993-001 定位，正文现有写法"3HAC064993"建议统一为含 -001 的全号）。
**支持**：第 6 章全部——轴速 460/380/280/560/420/750 °/s（§6.1/6.2）、腕部允许扭矩 5/2.9 N·m（§6.2）、TCP 最大加速度 144 m/s²（§6.2）、本体质量 21.1 kg（§6.3）、重复定位 0.01 mm 与路径精度 1.03 mm（§6.4）、OmniCore 4 ms 伺服与轴 6 ±242° revolution（§6.7）、表 6-2 整表。

### A2（佐证）IRB 1100 Datasheet

**条目**：ABB Robotics. IRB 1100 datasheet [Z].（文件名 `IRB1100_datasheet.pdf`，同目录）
**支持**：§6.1 选型与规格交叉核对（保真素材文档列为依据之二）。

### A3（佐证）IRB 1100 产品介绍

**条目**：ABB Robotics. IRB 1100 — compact and flexible robot [Z]. Rev. B: 9AKK107046A7020.（文件名 `IRB-1100-Presentation_Rev.B-9AKK107046A7020.pdf`，同目录）
**支持**：§6 选型佐证（保真素材文档列为依据之三）。同目录另有 `IRB 1100文档1/2.pdf` 两份，未进素材依据清单，暂不列条目。

### A4 PyBullet 仿真引擎与接口文档

**条目**：Coumans E, Bai Y. PyBullet, a Python module for physics simulation for games, robotics and machine learning [CP/OL]. http://pybullet.org, 2016–2021.
**支持**：§3.2 三种关节控制模式、逆动力学接口 ID(q,v,0)（§3.3/3.4/4.2）、内置 calculateInverseKinematics（§4.3/5.3）、URDF_USE_INERTIA_FROM_FILE 加载选项（§6.3）、时间步与 stepSimulation 语义（§4.1/5 全章步长口径）。注意：仓库未存该文档，语义结论由决定性实验自证（§3.2），引用落点是"接口出处"，不是结论出处。

### A5 ISO 9283 性能指标标准

**条目**：ISO. Manipulating industrial robots — Performance criteria and related test methods: ISO 9283:1998 [S]. Geneva: ISO, 1998.
**支持**：§6.4 路径精度指标的口径（正文原句"ISO 9283 类沿路径跟踪偏差"）；重复定位/路径精度两指标的标准化定义。

### A6 ISO 10218 工业机器人安全标准

**条目**：ISO. Robots and robotic devices — Safety requirements — Part 1: Industrial robots: ISO 10218-1:2011 [S]. Geneva: ISO, 2011.
**支持**：§6.7 停止距离（明确列入"未建模"范围的运维语义项）。注：ISO 10218 有 2025 年修订版，ABB 手册 Rev S 的引用基线为 2011 版，按 2011 版引。

### A7 平台血缘主线：DeepMind RSS 2023

**条目**：D'Ambrosio D B, Abelian J, Abeyruwan S, et al. Robotic table tennis: a case study into a high speed learning system [C]// Robotics: Science and Systems XIX. RSS Foundation, 2023.（arXiv:2309.03315；全文 `docs/Robotic_Table_Tennis_RSS2023.pdf`，精读笔记 `docs/reference_deepmind_pingpong_rss2023.md`）
**支持**：§3.1 平台架构（8-DOF＝ABB 六轴臂 + 2 滑轨龙门，论文原文 ABB IRB 1100-4/0.58 + Festo 2DOF 龙门）；§6 开篇"仿真臂对应 ABB IRB 1100"的选型依据；§2.1/§5.4/§7 "强化学习决策层输出关节速度指令"的动作通道设计。

### A8 平台前作：IROS 2020

**条目**：Gao W, Graesser L, Choromanski K, et al. Robotic table tennis with model-free reinforcement learning [C]// 2020 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS). IEEE, 2020. DOI 10.1109/iros45743.2020.9341191.
**支持**：与 A7 并引——PyBullet 仿真 + 关节速度动作的最早完整先例（报告二速度控制层直接衔接的 RL 动作通道语义）。

---

## 2. B 类：方法出处（正文补挂用）

### B1 经典教材（PD 控制、轨迹规划）

Craig J J. Introduction to robotics: mechanics and control [M]. 4th ed. Hoboken: Pearson, 2018.
**支持**：§3.3 位置 PD 控制律；§4.3 参考轨迹生成与评价指标。

### B2 经典教材（动力学补偿、IK、插值）

Siciliano B, Sciavicco L, Villani L, et al. Robotics: modelling, planning and control [M]. London: Springer, 2009.
**支持**：§3.3/3.4/4.2 逆动力学零加速度解 ID(q,v,0)＝重力/科氏补偿（计算力矩控制的重力项）；§3.5 雅可比伪逆与奇异处理；§4.2/§6.2 梯形速度剖面；§4.3 五次多项式插值。

### B3 解析速率控制（伪逆 IK 原始文献）

Whitney D E. Resolved motion rate control of manipulators and human prostheses [J]. IEEE Transactions on Man-Machine Systems, 1969, 10(2): 47–53.
**支持**：§3.5 雅可比伪逆法 q̇ = J⁺ẋ。

### B4 阻尼最小二乘（DLS 原始文献之一）

Wampler C W. Manipulator inverse kinematic solutions based on vector formulations and damped least-squares methods [J]. IEEE Transactions on Systems, Man, and Cybernetics, 1986, 16(1): 93–101.
**支持**：§3.5/§4.3/§5.3 自实现 6-DOF DLS 求解器（λ=0.01）。

### B5 奇异鲁棒 IK（DLS 原始文献之二，与 B4 并引）

Nakamura Y, Hanafusa H. Inverse kinematic solutions with singularity robustness for robot manipulator control [J]. ASME Journal of Dynamic Systems, Measurement, and Control, 1986, 108(3): 163–171.
**支持**：§3.5 奇异位形附近以微小精度损失换数值稳定；§6.5 腕部奇异规避的判定语义。

### B6 SAC（图 7-1 提及）

Haarnoja T, Zhou A, Abbeel P, et al. Soft actor-critic: off-policy maximum entropy deep reinforcement learning with a stochastic actor [C]// Proceedings of the 35th International Conference on Machine Learning. PMLR, 2018: 1861–1870.
**支持**：图 7-1 图注"报告五 SAC 策略"。若图注保留 SAC 缩写则引；若表述层清掉该缩写则可撤。

**不单列**：hann 窗拐角平滑（§6.2）为通行窗函数，无单条原始文献必要；限位速度整形（旧称软限位）、速度伺服等工程结构为本项目自产（决定性实验支撑），不外引。**2026-09-08 二轮评审更新**：评审要求为汉宁窗选型补充文献或理由；候选 S 曲线文献（Broquere-Lerebours, IEEE/ASME Trans. Mechatronics 2012）经 Semantic Scholar 精确题名匹配、CrossRef 题名/作者两路、通用搜索共四次核验均查无，按"书目必须核验、不编造条目"红线放弃新增，回退为挂 [5] Siciliano（三角函数运动律）并以实测 jerk 削减与时间代价承担选型论证；[3] 补引用日期、[10][11] 补出版地 Zürich 与引用日期已落两轨。

---

## 3. 节次 → 文献映射表（插引用）

| 节次/论点 | 挂引 |
|---|---|
| §2.1/§2.2 研究背景（RL 决策层依赖可信执行、平台 8-DOF） | A7、A8 |
| §3.1 机械臂仿真模型（ABB 臂 + 双滑轨平台） | A7（+A1 选型一致性） |
| §3.2 PyBullet 关节控制接口三种模式 | A4 |
| §3.3 位置 PD 双环、逆动力学重力前馈 | B1、B2 |
| §3.4 速度控制与重力项分析 | B2 |
| §3.5 雅可比伪逆、DLS、多解/奇异/限位 | B3、B4、B5（+B2） |
| §4.1/4.2 实现层（接口与伺服结构） | A4（+B2） |
| §4.3 五次多项式插值、6-DOF DLS 求解器 | B2、B4（+A4 内置 IK 对照） |
| §5.3 内置逆解按全身自由度求解的语义差异 | A4 |
| §5.4 速度控制＝RL 动作空间 | A7、A8 |
| §6 开篇选型（IRB 1100 4/0.475 对应） | A1（+A2、A3、A7） |
| §6.1/6.2 轴速表、TCP 加速度、腕部扭矩、梯形剖面 | A1（+B2） |
| §6.3 惯量标定、URDF_USE_INERTIA_FROM_FILE | A1（质量）、A4（加载选项） |
| §6.4 重复定位/路径精度双指标 | A1、A5 |
| §6.5 腕部奇异 | B5（+B2） |
| §6.7 表 6-2 手册参数盘点、ISO 10218 停止距离 | A1、A6 |
| 图 7-1 SAC 策略 | B6 |

## 4. 落地记录（2026-09-01 完成）

已全部落实，编号按正文首现顺序定稿并与 md/双栏 tex 两轨一致：

**A7→[1], A8→[2], A4→[3], B1→[4], B2→[5], B3→[6], B4→[7], B5→[8], A1→[9], A2→[10], A3→[11], A5→[12], A6→[13], B6→[14]。**

- md：正文 18 处挂 [n]，"参考文献"节置于第 7 章后、附之前；"3HAC064993"统一为全号"3HAC064993-001"（§6 开篇与表 6-2 表头两处）。
- tex（`ieee_dual/q2_report_ieee.tex`）：`\renewcommand{\refname}{参考文献}` + 14 条 `thebibliography`（两栏区末，附录前），`\cite` 锚点与 md 同义。
- tex 与 md 的锚点差异（语义等价，均可行）：md §6.1 轴速表值句挂 [9]，tex 无该句、[9] 首现于 §6 开篇；md §6.4 有"ISO 9283 类"字样，tex 无，[12] 并挂路径精度句；tex 表 6-2 运维行补"（ISO 10218）"、图 7-1 图注补"（报告五，SAC 策略\cite）"字样为 [13][14] 落锚，与 md 对齐。
- 顺手修复：图 7-1 图注空括号"（）"——源文件 HTML 注释写在图注括号内被 pandoc 剥离所致，注释移出括号，单栏图注恢复完整。
- 验收：双栏 11 页 judge 全过（引号/编号/文献节/版面零问题）；单栏 24 页 judge 5 项 fail 经 HEAD 对照 PDF 逐项核验**全部为既有管线瑕疵**（表 5-1 跨页、图 5-5 图内轴标拥挤、图 6-4 图注分号截断+左/右措辞与单幅图不符、图 4-1/4-2 图序漂移），非本次回归，旧版同样存在且部分更差；修复页复验 pass；`scan_register_pdfs.py` 8 份 PDF 零违禁。

## 5. 落地步骤（原计划，留档）

1. md 正文：按映射表在对应句末挂 `[编号]`（首次出现处），文末加"参考文献"节列全 14 条（A/B 合并重排）。
2. 双栏 tex：`q2_report_ieee.tex` 文末加 `thebibliography`（编号与 md 一致）；引用格式与 survey 参考文献表统一（GB/T 7714 风格，et al.）。
3. 表 6-2 首列"手册参数（3HAC064993）"建议顺手统一为"3HAC064993-001"。
4. 重编双栏 PDF（`xelatex ×2 -extra-mem-bot=24000000`）并跑 `tools/scan_register_pdfs.py` 验收；参考文献节是新增文字层，须过表述总纲扫描。
5. 报告二为全系列首篇带参考文献的报告，体例（文献节标题、编号样式、A/B 合并重排规则）确认后可平移至报告三至六。
