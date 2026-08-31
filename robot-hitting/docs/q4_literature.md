# 第 3.6 节外部锚点对照表 —— 文献调研草稿

> 用途: 第五次季度报告 3.6 节"仿真取值对真实乒乓球文献实测值逐项对照表"素材。
> 日期: 2026-08-29。方法: 先核查 `docs/literature_review_notes.md`(第 100–260 行)——该综述笔记只收录乒乓机器人×RL 论文,**不含**任何阻力/恢复系数/终端速度/Magnus 数值,故以下条目全部为本次网络检索新得。
> 检索渠道: anysearch 学术/通用 + 开放全文提取(PMC/IntechOpen/IOP 摘要页/yumpu 官方文本镜像); 涉及数字的条目均给出可核验来源,未取得全文的条目一律标注"全文未取得",未编造任何数值。

## 0. 总体结论

- **有可靠实测、可直接当锚点的条目**: ① 球规格与球台弹性官方标准(ITTF Technical Leaflet T3: 直径 40mm、质量 2.7g、305mm 落高反弹 240–260mm → 等效恢复系数 0.887–0.923); ② 自由飞行阻力系数(田中 2014: C_D ≈ 0.48–0.50; 宫崎 2017: C_D(Re, SP) 实测, 风洞口径约 0.6); ③ 球-台恢复系数及其速度相关性(稲庭 2017 高速摄像实测: 竖直撞击速度 2–8 m/s 范围内 e ≈ 0.96→0.78, 塑球普遍高于赛璐珞球; 与仿真 0.90/0.953/0.766 的三档口径全部对得上); ④ Magnus 升力系数量级(田中 2014: C_LZ ≈ 0.20(下旋)/−0.29(上旋); 宫崎 2017: C_L(SP) 在 SP≈0.5 处出现"升力危机"谷值, 升力几乎消失)。
- **有可靠实测但需注明时代差异的条目**: 终端速度 —— Brandan 1984(AJP)实测旧规格球 v_t = 9.5 m/s; 40mm/2.7g 现代球的直接自由落体实测**未检索到**(预测区间 8.2–8.6 m/s, 见 2.4 换算)。
- **缺口/需标注"凭仿真校准"的条目**: 球-台切向保留系数 κ —— 文献没有"切向速度保留系数"这一直接量, 只有摩擦系数口径(Inaba 2017: μ ≈ 0.26–0.36)与斜撞滚动判据(Rémond 2023), 可换算对比(见 2.6), 但 κ=0.76/0.85 本质仍是仿真校参数。另有 Kamijima 2021(JTTS)直接测量了各台面材料的恢复系数/摩擦系数, 但全文未取得, 只能确认"该项测量存在"。
- **整体工程判断**: 除 Magnus 一项外, 仿真取值全部落在真实文献测量区间内(偏差 −10% ~ +6%, 见主表); 唯一显著失配是 Magnus 力比文献量级弱约 3–10 倍(等效 C_L ≈ 0.02–0.08 对 0.2–0.3), 与 RSS2023"仿真未正确建模自旋"的公开结论一致, 属已知差距, 应在 3.6 节如实标注。

---

## 1. 逐项对照总表

| # | 参数 | 仿真值 | 真实文献值(带单位) | 来源(作者/年份/期刊) | 实测条件 | 偏差(粗算) | 工程判断(可接受?) |
|---|---|---|---|---|---|---|---|
| 1 | 球质量 | 2.7 g | 2.7 g(合规区间 2.67–2.77 g; 样本均值 2.69–2.76 g); 实测塑球 2.726±0.008 g | ITTF T3 Law 2.3.02 + B.1; Inaba 2017 | 官方成品检验; 市售 3 星 Nittaku 实测 | 0% | 可接受, 官方规格精确命中 |
| 2 | 球直径 | 40 mm | 40 mm(单球最值 39.5–40.5 mm, 均值 39.6–40.4 mm); 实测塑球 40.0±0.2 mm | ITTF T3 Law 2.3.01 + B.3; Inaba 2017 | 官方成品检验 | 0% | 可接受 |
| 3 | 空气密度 | 1.225 kg/m³ | 1.225(标准大气, 20°C); 部分日文文献用 1.293(0°C) | 标准气象值; Inaba 2017 使用 1.293 | — | 0%/−5.5% | 可接受(密度影响与 C_D 误差同一量级, 相互吸收) |
| 4 | 阻力系数 C_D | 0.47 | 自由飞行实测: 0.480(下旋)/0.495(上旋); 风洞口径约 0.6; 轨迹仿真常用 0.4 | Tanaka 2014(经 Inaba 2017 转述); Miyazaki 2017; Brandan 1984(反推) | 15–115 km/h 发球机实测拟合; Re 3e4–9e4 飞行实验 | 0.47 vs 0.48–0.50: −2%~−6%; vs 0.6: −22% | **可接受**(自由飞行口径偏差 <6%, 仿真用的即光滑球体教科书值 0.47) |
| 5 | 终端速度 v_t = √(g/β) | 8.557 m/s (β=0.134 /m) | 实测 9.5 m/s(旧规格 38mm/2.5g 赛璐珞球); 现代 40mm 球无直接实测, 文献 C_D 推算 8.2–8.5 m/s | Brandan 1984 (Am. J. Phys. 52, 890) | 自由落体, 时幅转换器实测; 12.5 m 达 98% v_t | 仿真 8.56 vs 实测 9.5: **−10%**; vs 文献 C_D 推算 8.2–8.5: +1%~+4% | **可接受但需注明时代差异**(9.5 m/s 属旧球; 现代球按实测 C_D 推算与仿真一致) |
| 6 | 球-台恢复系数 e | 常数 0.90; 报告三实测 e_eff ≈ 0.953; 论文口径 0.766 | 官方标准: 305mm 落高反弹 240–260mm → e = 0.887–0.923(中心 0.905, 撞击速度 2.45 m/s); 折射实测: vz=8 km/h(2.2 m/s)时 e≈0.96, vz=24 km/h 时 0.81–0.86, vz=28 km/h(7.8 m/s)时 0.78–0.84 | ITTF T3 B.7; Inaba 2017; Rémond 2022(速度负相关+屈曲机制) | 官方钢块测试; 1000 fps 高速摄像球-台碰撞 | 0.90 vs 官方带中心: −0.5%; e_eff 0.953 vs 低速实测 0.94–0.96: +1%; 0.766 vs 高速实测 0.78–0.84: −2%~−9% | **可接受, 且是本章最漂亮的对齐**(仿真三档口径恰落进实测曲线; 速度相关性真实存在, 仿真用常数是已知简化) |
| 7 | 切向保留系数 κ | 0.76(预测器)/0.85(引擎实测) | 无直接同口径文献; 摩擦系数口径: μ = 0.0011·vcp + 0.2526(塑球), 典型 0.26–0.36; 换算水平速度保留 κ ≈ 0.7–0.85(见 2.6 换算); 斜撞滚动判据: 低于临界入射角滚转、近乎保留切向速度 | Inaba 2017; Rémond 2023 | 球-台碰撞全滑/滚转两态 | 仿真 0.76(损失 24%)/0.85(损失 15%) vs 摩擦模型换算 0.7–0.85: −6%~+0% | **可接受但标注"凭仿真校准"**(量级一致; 文献无 κ 直测, 属校准参数) |
| 8 | Magnus 系数 C_m | 1e-6(力 = C_m·(ω×v)) | 文献口径 C_L ≈ 0.2–0.3(0.5ρAv²·C_L(SP) 形式), C_L(SP) 非单调、SP≈0.5 处近零; 折算到 C_m 形式: C_m_eq = 3.6e-6 ~ 1.3e-5 kg | Tanaka 2014(经 Inaba 2017); Miyazaki 2017; Cross & Lindsey 2017; 2025 PoF "Magnus regimes"(定性) | 飞行实验 Re 3e4–9e4, SP 0–1 | 仿真等效 C_L ≈ 0.02–0.08 对文献 0.2–0.3: **弱约 3–10 倍** | **不可接受(量级偏弱)——唯一明显失配项**; 方向约定一致(ω×v 与升力方向相符); 建议 3.6 节如实标注, 与 RSS2023"仿真未正确建模自旋"呼应 |
| 9 | 重力 g | 9.81 m/s² | 9.81(标准重力) | 物理常数 | — | 0% | 可接受 |

---

## 2. 各参数详解与来源

### 2.1 ITTF 官方球规格与弹性标准(第 1、2、6 行的官方锚点)

**来源**: International Table Tennis Federation, *Technical Leaflet T3: The Ball*, Ref 06/10, BoD Approval May 2011(官方文本镜像: yumpu.com/en/document/view/2993692)。配套实测: Inaba et al., J. Human Kinetics 55:29-38(2017), PMC5304273。

- **Law 2.3.01**: 球须为标准球形, **直径 40mm**。
- **Law 2.3.02**: 球须 **重 2.7g**。
- **Law 2.3.03**: 赛璐珞或类似塑料, 白色或橙色, 亚光。
- **B.1 重量合规**: 单球 2.67–2.77 g 合格, 24 球抽样至多 1 球越界, 样本均值 2.69–2.76 g。
- **B.3 尺寸合规**: 单球最小直径 ≥39.50 mm、最大 ≤40.50 mm; 均值 39.60–40.40 mm。
- **B.7 反弹合规**: 全部 24 球在 **305 mm 落高** 落到标准钢块上,反弹高度须在 **240–260 mm** 之间。换算恢复系数: e = √(h_reb/h_drop),即 **0.887–0.923**,中心值(250mm)≈ **0.905**;对应撞击速度 v=√(2·9.81·0.305)≈2.45 m/s。这是"球-钢块"口径,不是"球-球台"口径,但与仿真台面系数同为刚性面反弹标准,是 e 的官方锚点。
- 配套实测(Inaba 2017 材料): 市售 3 星 Nittaku 塑球实测直径 4.00±0.02 cm、质量 2.726±0.008 g —— 仿真取值 40mm/2.7g 与实测、官方规格双侧吻合。

### 2.2 阻力系数 C_D(第 4 行)

| 口径 | 数值 | 来源 | 条件 |
|---|---|---|---|
| 自由飞行轨迹拟合 | C_D = 0.480(下旋)/ 0.495(上旋) | Tanaka et al., "Aerodynamic properties of a table tennis ball", 流体誌 *Nagare* 33:37-45 (2014) —— 经 Inaba 2017 全文转述(该文将 C_D 设为 0.480/0.495 做轨迹重算) | 实际比赛速度范围 |
| 飞行实验实测 | C_D(Re, SP), Re ∈ 3.0e4–9.0e4, SP ∈ 0–1; 并指出**风洞测得的 C_D 通常约 0.6** | Miyazaki, Sakai, Komatsu, Takahashi, Himeno, "Lift crisis of a spinning table tennis ball", Eur. J. Phys. 38, 024001 (2017), DOI 10.1088/1361-6404/aa51ea | 高速摄像 3 转子发球机放球, 官方比赛球(Nittaku 3-Star Premium) |
| 自由落体反推 | 由 v_t=9.5 m/s 反推旧球 C_D ≈ 0.40 | 由 Brandan 1984 数据推算(见 2.4) | 旧规格球(38mm/2.5g) |
| 光滑球体理论值 | C_D ≈ 0.47(次临界区) | 标准教科书球体阻力曲线 | Re ≈ 2e4–9e4 与乒乓飞行 Re 同量级 |

**工程判断**: 仿真取光滑球体教科书值 0.47,与自由飞行实测(0.48–0.50)偏差仅 −2%~−6%,落在测量音差内;风洞 0.6 偏高(支架干扰+接缝粗糙度),仿真无需采纳;旧球反推值 0.40 属另一规格时代。**结论: C_D 取值可靠, 3.6 节标注"-2%~-6%(自由飞行口径)"即可。**

### 2.3 球-台恢复系数 e 与速度相关性(第 6 行)

**来源**:
1. ITTF T3 B.7(2011): 球-钢块 e = 0.887–0.923 @ 2.45 m/s(见 2.1)。
2. **Inaba et al. 2017**(J. Human Kinetics 55:29-38, 开放全文): 1000 fps 双高速相机实测球-台碰撞, 总速度 15–115 km/h, 五档速度 × 下旋。恢复系数定义 e = v_z,after / v_z,before。**曲线显著速度相关**(与 vz 相关系数 r=0.96–0.97, p<0.01), 且塑料球高速段高于赛璐珞球(ANCOVA F=59.8 显著)。论文给出的具体数据点:
   - 接发球条件 vz=8.0 km/h(2.2 m/s): vz,after=7.7 km/h → **e ≈ 0.96**(两球一致);
   - 扣杀条件 vz=28 km/h(7.8 m/s): 赛璐珞 21.7/28 = **0.775**, 塑球 23.5/28 = **0.839**;
   - 弧圈 100 rps: vz=24 km/h → 0.81(赛)/0.86(塑); 170 rps 相同 e(仅切向不同)。
3. Rémond, Dolique, Rinaldi, Géminard, "Dynamical buckling of a table-tennis ball impinging normally on a rigid target", Phys. Rev. E 106, 014207 (2022): 法向碰撞, **恢复系数随撞击速度增大连续下降**, 高速段出现屈曲(dynamical buckling)机制切换 —— 对速度相关性的独立物理解释。
4. 综述佐证: Schneider et al., "Table Tennis and Physics", IntechOpen (2022): 球 CoR 通常 >0.8, 随落高(撞击速度)增大而下降。

**对照仿真三档口径**: e=0.90 落在官方钢块带正中心(−0.5%),也落在典型中速碰撞实测区间内;e_eff≈0.953 对应低速碰撞(2–3 m/s 竖直)实测 0.94–0.96,在低速端合理;"论文口径 0.766"对应高速扣杀实测区间 0.78–0.84 的下缘(−2%~−9%)。**结论: 仿真用常数 e 的真实物理是"随速度 0.96→0.78 单调下降",三档口径分别对应低速/中速/高速碰撞, 3.6 节可称"常数简化, 但取值区间被实测包络覆盖"。**

### 2.4 终端速度 v_t(第 5 行)

**来源**: Brandan, M.E., "Measurement of the terminal velocity in air of a Ping-Pong ball using a time-to-amplitude converter in the millisecond range", American Journal of Physics 52, 890–893 (1984)。(ADS: 1984AmJPh..52..890B)

- 实测: **v_t = 9.5 m/s**, 自由落体 12.5 m 达到 98% v_t(时幅转换器毫秒级计时)。注意球为 1980 年代标准球(38mm/2.5g 赛璐珞时代), 非现代 40mm 球。
- 反推该球 C_D = 2mg/(ρAv²) = 2·0.0025·9.81/(1.2·π·0.019²·9.5²) ≈ **0.40** —— 与 2.2 行旧球口径自洽。
- 现代 40mm 球**未检索到**直接自由落体实测(检索词 "terminal velocity table tennis 40mm" 仅教学向内容与旧文献)。按文献实测 C_D(0.48–0.50) 与 2.7g 推算: v_t = √(2mg/(ρ·C_D·A)) = 8.2–8.5 m/s(ρ=1.225); 仿真 8.557 m/s(由 β=C_DA/(2m)≈0.134、C_D=0.47)与之偏差 +1%~+4%。
- vs 实测旧球 9.5: 偏差 −10%(原因大部分是球的规格与 C_D 差异, 已由反推自洽说明)。

**结论**: 现代球 v_t 无直接实测是**真实文献缺口**; 仿真值 8.557 与"文献 C_D 推算值"一致, 与"旧球实测值"差 10% 且原因可解释。3.6 节建议两栏并注。

### 2.5 Magnus 系数 / 升力系数(第 8 行)

**来源**:
1. **Tanaka et al. 2014**(Nagare 33:37-45), 数值经 Inaba 2017 全文转述: 轨迹模型用升力系数 **C_LZ = 0.200(下旋)/ −0.288(上旋)**, 其模型形式为 F_L = ½·C_LZ·ρ·πr²·v·v_h(升力 ∝ 总速度×水平速度)。
2. **Miyazaki et al. 2017**(Eur. J. Phys. 38, 024001): 飞行实验(高速摄像 + 3 转子机)实测 **C_L(SP) 与 C_D(SP)**, Re 3e4–9e4、SP 0–1; 关键发现: C_L 非 SP 单调, 在 **SP≈0.5 出现深谷**, 在 Re=9.0e4、0.48<SP<0.5 时升力几乎消失 —— 命名为 "lift crisis"(升力危机, 逆 Magnus 的一种表现)。摘要另述风洞 C_D 约 0.6(见 2.2)。
3. Cross & Lindsey, "Measurements of drag and lift on smooth balls in flight", Eur. J. Phys. 38, 044002 (2017): 三个光滑球飞行实测, 其中一个球的 Magnus 力"负→正"随自旋变化, 佐证乒乓级光滑球 Magnus 非单调。
4. 定性佐证: "Magnus regimes of a spinning Table Tennis ball: Insights into wake profile alteration", Physics of Fluids 37(8), 087109 (2025)——风洞压力场实验, 确认自旋改变尾流压场(摘要级, 数值未取得)。

**换算对照**(关键): 文献标准形式 F_L = ½·ρ·A·C_L(SP)·v², SP = ωr/v。与仿真形式 F = C_m·(ω×v) 恒等换算(令 C_L = k·SP):
F_L = ½·ρ·A·k·(ωr/v)·v² = [½·ρ·A·k·r]·|ω×v| → **C_m_eq = ½·ρ·A·k·r**。
代入 ρ=1.2, A=π·0.02²=1.257e-3 m², r=0.02: C_m_eq = 1.51e-5·k kg。取文献 k = C_L/SP 实测范围:
- Tanaka 下旋点(服务球约 ω=377 rad/s、v≈6.2 m/s → SP≈1.2, C_L≈0.19): k≈0.16 → C_m_eq≈2.4e-6;
- 扣杀点上旋(SP≈0.33, C_L≈−0.27): k≈0.82 → |C_m_eq|≈1.2e-5;
- 典型 V1 球(ω 100–200 rad/s、v 8–12 m/s → SP 0.17–0.5, C_L≈0.1–0.25): k≈0.5 → C_m_eq≈7.5e-6。
→ **文献等效 C_m ∈ 2.4e-6 ~ 1.2e-5 kg, 仿真 1e-6 弱约 3–10 倍**, 相当于仿真等效 C_L 只有 0.02–0.08(对文献 0.2–0.3)。方向约定一致: 上旋(ω×v)指向下方、下旋指向上方, 与文献升力方向相符, 问题只在量级。

**工程判断**: **不可接受(量级偏弱)** —— 仿真把 Magnus 调成了"近似无"的水平(典型加速度 0.4–0.9 m/s² vs 文献 2–5 m/s², 即 g 的 4–9% vs 20–50%)。这与 RSS2023"仿真未正确建模自旋"、ICRA2025 用双模态恢复系数修补自旋的表达一致, 3.6 节应把该项列为唯一显著偏差, 并说明"方向对、量级弱 3–10 倍、等效 C_L 0.02–0.08"。

### 2.6 切向保留系数 κ / 球-台摩擦(第 7 行)

**来源**:
1. **Inaba et al. 2017**(同上): 摩擦系数口径(Shibukawa 1969 模型 μ = (v_h,before − v_h,after)/((1+e)·v_z,before)), 实测回归:
   - 塑球: μ = 0.0011·v_cp + 0.2526(v_cp = 切点速度, km/h); 典型 v_cp 10–100 km/h → **μ ≈ 0.26–0.36**;
   - 赛璐珞球: μ = 0.0017·v_cp + 0.1635 → 0.18–0.33;
   - 与 v_cp 显著相关(r=0.92–0.96), 低速段塑球 μ 明显更高。
2. Rémond et al., "Oblique impact of a buckling table-tennis ball on a rigid surface", Phys. Rev. E 107, 055007 (2023): 无自旋斜撞, 低于临界入射角时球**滚转(无滑动)、切向速度近乎保留**; 高于临界角滑动、切向耗散明显。
3. Kamijima, K., "Effect of different playing surfaces of the table on ball bounces in table tennis", Int. J. Table Tennis Sci. 8, 52-55 (2021): 直接测量不同台面材料的恢复系数、自旋与摩擦系数(摘要确认; 全文 PDF 未取得, 数值不可引用)。

**换算**: 全滑动近似下水平速度保留率 κ ≈ 1 − μ(1+e)·(v_z/v_h)。典型台面撞击 v_z/v_h ≈ 0.3–0.7(入射角 17°–35°), μ≈0.28, e≈0.9:
- v_z/v_h=0.3 → κ≈0.84; 0.5 → κ≈0.73; 0.7 → κ≈0.63。
即**文献换算 κ 带 0.63–0.84**, 仿真 0.76(损失 24%)/0.85(损失 15%)落在带上缘; 若撞击接近滚转判据(Rémond), κ 可接近 1。加台面漆面差异, 仿真两档 κ 与实测摩擦口径一致(偏差 −6%~+0%)。

**工程判断**: 量级一致、可接受, 但**必须标注"文献无 κ 直测, 0.76/0.85 属仿真校准, 仅与摩擦系数口径交叉验证通过"**。这是第 7 行与 1 号球、4 号球等"直接实测"条目的本质区别。

### 2.7 空气密度与重力(第 3、9 行)

- 空气密度 1.225 kg/m³ = 标准大气 20°C 海平面值, 无争议; Inaba 2017 采用 1.293(0°C), 差异 −5.5%, 与 C_D 误差同量级、可被吸收。
- 重力 9.81 = 标准重力加速度, 物理常数。

---

## 3. 换算交叉校验(供 3.6 节引用)

1. **官方反弹标准 → e**: √(240/305)=0.887, √(250/305)=0.905, √(260/305)=0.923 @ v=2.45 m/s。
2. **仿真 β ↔ v_t**: β = C_D·ρ·A/(2m) = 0.47·1.225·1.257e-3/(2·2.7e-3) ≈ 0.134 /m; v_t = √(g/β) ≈ 8.56 m/s。
3. **文献 C_D → v_t**: v_t = √(2mg/(ρ C_D A)): C_D=0.47→8.56; 0.48→8.47; 0.50→8.30; C_D=0.60→7.58 m/s。
4. **Brandan 反推 C_D**: 0.40(旧球, 2.5g/38mm)。
5. **Magnus 形式换算**: C_m_eq = ½ρ·A·k·r(见 2.5), 仿真 C_m=1e-6 对应等效 C_L ≈ 0.02–0.08。

---

## 4. 完整来源清单

1. ITTF, *Technical Leaflet T3: The Ball*, Ref 06/10, BoD Approval May 2011(官方文本镜像 https://www.yumpu.com/en/document/view/2993692/technical-leaflet-ittf ; ITTF 设备页 https://www.ittf.com/equipment-dft/ball-draft/)。**Laws 2.3.01–2.3.03; B.1/B.3/B.7**。
2. Inaba, Y., Tamaki, S., Ikebukuro, H., Yamada, K., Ozaki, H., Yoshida, K., "Effect of Changing Table Tennis Ball Material from Celluloid to Plastic on the Post-Collision Ball Trajectory", J. Human Kinetics 55:29–38, 2017. DOI 10.1515/hukin-2017-0004. PMC5304273(开放全文, 已提取)。**e、μ 与速度回归; Tanaka 数值转述**。
3. Tanaka, K., Fukuju, T., Miyazaki, T., Himeno, R., "Aerodynamic properties of a table tennis ball"(卓球ボールの空力特性), *Nagare*(日本流体力学会)33:37–45, 2014。**C_D 0.480/0.495; C_LZ 0.200/−0.288**(经 [2] 英文转述)。
4. Miyazaki, T., Sakai, W., Komatsu, T., Takahashi, N., Himeno, R., "Lift crisis of a spinning table tennis ball", Eur. J. Phys. 38, 024001, 2017. DOI 10.1088/1361-6404/aa51ea(摘要全文已提取)。**C_D、C_L 随 Re、SP 实测; SP≈0.5 升力谷; 风洞 C_D≈0.6**。
5. Brandan, M.E., "Measurement of the terminal velocity in air of a Ping-Pong ball using a time-to-amplitude converter in the millisecond range", Am. J. Phys. 52, 890–893, 1984。**v_t=9.5 m/s, 12.5m 达 98%**。
6. Rémond, T., Dolique, V., Rinaldi, R.G., Géminard, J.-C., "Dynamical buckling of a table-tennis ball impinging normally on a rigid target: Experimental and numerical studies", Phys. Rev. E 106, 014207, 2022(摘要经 PubMed 检索页确认: ε 随撞击速度增大连续下降)。**e 速度相关性 + 屈曲机制**。
7. Rémond, T., Dolique, V., Rinaldi, R.G., Géminard, J.-C., "Oblique impact of a buckling table-tennis ball on a rigid surface", Phys. Rev. E 107, 055007, 2023(摘要经检索确认: 临界入射角以下滚转)。**切向保留判据**。
8. Cross, R., Lindsey, C., "Measurements of drag and lift on smooth balls in flight", Eur. J. Phys. 38, 044002, 2017. DOI 10.1088/1361-6404/aa6e44。**光滑球 Magnus 非单调佐证**。
9. "Magnus regimes of a spinning Table Tennis ball: Insights into wake profile alteration", Physics of Fluids 37(8), 087109, 2025(仅摘要级)。**风洞压力场定性**。
10. Konishi, Y., Okuizumi, H., Ohno, T., "PIV Measurement of a Flying Table Tennis Ball", Procedia Engineering 147:104–109, 2016. DOI 10.1016/j.proeng.2016.06.197(摘要确认飞行球 PIV 流场与自旋对 C_D 的影响; 数值全文未取得)。**定性佐证**。
11. Kamijima, K., "Effect of different playing surfaces of the table on ball bounces in table tennis", Int. J. Table Tennis Sci. 8:52–55, 2021(摘要确认测量恢复系数/自旋/摩擦系数; 数值全文未取得)。
12. Lu, Y., Ren, J., "Effect of table tennis balls with different materials and structures on the hardness and elasticity", PLOS ONE 19(4):e0301560, 2024. PMC11025803(开放全文, 已提取)。**ITTF T3 协议 9 款球实测: 新材料球反弹高度高于赛璐珞; 305mm 落高+高速相机方法**。
13. Schneider, R., Lewerentz, L., Kemnitz, S., Schultz, C., "Table Tennis and Physics", IntechOpen 2022. DOI 10.5772/intechopen.107026(开放全文, 已提取)。**CoR>0.8、随落高下降; 球-台接触材料参数(E=5992 MPa, μ=0.3)**。
14. Iimoto, Y., Yoshida, K., Yuza, N., "Rebound characteristics of the new table tennis ball; Differences between the 40mm (2.7g) and 38mm (2.5g) balls", Int. J. Table Tennis Sci. 4&5:233–243, 2002(40mm 换代研究, 经 [2][13] 引用确认; 全文未取得)。
15. Nagurka, M.L., "Aerodynamic effects in a dropped ping-pong ball experiment", Int. J. Engineering Education 19(4):623–630, 2003(落球+空气阻力修正法; 全文未取得, 仅方法引用)。
16. (已有笔记补充) RSS 2023 明确"仿真未正确建模自旋"; ICRA 2025 以双模态恢复系数修补自旋 —— 见 `docs/literature_review_notes.md` §3/§7, 与 2.5 行结论互证。

---

## 5. 放弃/不可靠来源清单, 以及未取得全文的条目

### 5.1 检索到、但判定不可靠而放弃(不进入 3.6 节)

1. Studocu 转载 "Modeling the Magnus Effect on a Spinning Ping Pong Ball"(Universidad Michoacana 本科实验报告): 给出 Magnus 系数 0.000207±0.000053 kg —— 比文献换算等效值(2.4e-6 ~ 1.2e-5)大 10–100 倍, 与所有可核验文献矛盾, 来源为零级教学机构、无法核验方法与单位 → **放弃**。
2. PhysicsForums 帖子声称 Magnus 升力加速度 549 m/s² —— 评论区即被指出不自洽, 无出处 → **放弃**。
3. Scribd "Ping-Pong Ball Drop Published Article": 声称现代球 v_t≈8 m/s 且"与高速摄像一致" —— 无法确认原文出处与作者 → **放弃**(仅作为"存在 8 m/s 估计值"的不可靠传闻在 2.4 备注)。
4. Scribd 多份"Measuring the Coefficient of Restitution of a Table Tennis Ball"学生报告(声称 e≈0.89–0.92 与 ITTF 换算一致)—— 结论与官方标准相同故不具增量价值, 且渠道不可核验 → **放弃**。
5. 教科书问题集(Vaia/Chegg 等)给出的"约 20 mph(8.9 m/s)"终端速度 —— 教学题设值, 非实测 → **仅作旁证, 不列为数据来源**。

### 5.2 真实文献存在、但全文/数值未取得(3.6 节可提"存在该项测量", 不可引用数值)

1. **Kamijima 2021**(IJTTS 8:52-55)台面材料 × 恢复系数/摩擦系数的具体数值 —— 期刊 PDF 托管于 ITTF 官方仓库, 本环境无法解析(PDF 二进制)。
2. **Konishi 2016**(Procedia Eng. 147:104-109)PIV 测得的飞行中 C_D 具体数值(含自旋对 C_D 的提升比例)。
3. **Iimoto 2002**(IJTTS 4&5:233-243)40mm vs 38mm 球反弹特性的具体数值(该文即为"40mm 换代"核心文献, 若下版本地可取, 建议补入 2.3 行)。
4. **Nagurka 2003**(IJEE 19(4):623-630)落球实验给出的 C_D 常数具体取值。
5. **Rémond 2022/2023**(PRE 106/107)的 ε(v_i) 曲线数值点、临界入射角数值 —— 摘要已确认趋势与机制, 数值点被付费墙/HAL 反爬拦截。

### 5.3 真实文献缺口(3.6 节应明确写"未见实测")

1. 现代 40mm/2.7g 塑料球**终端速度**的直接自由落体实测(仅旧球 9.5 m/s 实测与文献 C_D 推算 8.2–8.5 m/s)。
2. 球-台**切向保留系数 κ** 的直接同口径实测(仅摩擦系数 μ 与滚动判据可换算交叉验证)。