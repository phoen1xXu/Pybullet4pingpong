# HANDOVER 球-胶皮接触仿真能力边界与改进模型

- 编制: 2026-08-30(课题全链完成的当天)
- 定位: 球-胶皮接触仿真专项的完整移交, 从背景到论文初稿的全部素材、结论、口径与待办
- 一句话: 用可复现实验证明 PyBullet 参数组合在球-胶皮高速接触下弹性可用、切向半可用、旋转不可用, 并以事件注入的解析接触模型恢复后两个维度
- 主线零改动: 本专题全部产出为独立文件, env/控制器/URDF/权重未触碰; 接入主线一律待指令

## 1. 交付物清单

| 文件 | 说明 | 状态 |
|---|---|---|
| `tools/ball_scheme_bench.py` | 球基准实验 E1-E4(确定性/惯量/ITTF 弹跳组合/多球残留) | ✅ commit 4af84c5 |
| `tools/rubber_scheme_bench.py` | 胶皮基准实验 R1-R4b(弹性/摩擦/方案对比/旋转边界/极端μ) | ✅ d3565d7 |
| `tools/inject_model_bench.py` | 改进模型最小实现(V1 回归/V2 旋转传递/V3 μ 敏感) | ✅ f4ca527 |
| `tools/gen_contact_figs.py` | 论文 8 图生成(实时跑基准取数) | ✅ 14313e9 |
| `archives/.../urdf/ball/urdf/ball_hollow.urdf` | 方案三球: 基元几何+空心惯量 7.2e-7 | ✅ 4af84c5 |
| `archives/.../docs/pingpong_ball_survey.md` | 球参数调研(ITTF 规则/品牌/惯量/三方案) | ✅ 4af84c5 |
| `archives/.../docs/pingpong_ball_scheme_report.md` | 球方案敲定(推荐方案三, 接入状态标注) | ✅ 4af84c5 |
| `archives/.../docs/pingpong_rubber_survey.md` | 胶皮调研(官方规定/品牌型号/参数体系/对接方案) | ✅ 4af84c5 + d3565d7 |
| `archives/.../docs/pingpong_rubber_scheme_report.md` | 胶皮方案敲定(A/B/C 三套, e 主导) | ✅ d3565d7 |
| `docs/contact_paper_figs/*.png` | 论文图 1-8 | ✅ 14313e9 |
| `docs/球胶皮接触仿真课题大纲.md` | 课题大纲(P0-P3 全绿, 口径决议) | ✅ 5f17e19 |
| `docs/球胶皮接触仿真课题文献清单.md` | 文献 15 篇四组 + 3 篇精读 | ✅ c6d3222 |
| `docs/球胶皮接触仿真论文初稿.md` | 论文初稿 v0.1(摘要+6章+附录) | ✅ 5f17e19 |

## 2. 复现方式

```bash
cd robot-hitting
PYTHONIOENCODING=utf-8 .venv311/Scripts/python.exe tools/ball_scheme_bench.py    # 球 E1-E4
PYTHONIOENCODING=utf-8 .venv311/Scripts/python.exe tools/rubber_scheme_bench.py  # 胶皮 R1-R4b
PYTHONIOENCODING=utf-8 .venv311/Scripts/python.exe tools/inject_model_bench.py   # 注入模型 V1-V3
PYTHONIOENCODING=utf-8 .venv311/Scripts/python.exe tools/gen_contact_figs.py     # 重新生成 8 图
```

## 3. 核心结论速查

**边界三层(实验证据见 ball/rubber 报告)**

| 维度 | 结论 | 关键数据 |
|---|---|---|
| 弹性 | 可用 | 隔离场景三方案 40 次 std=0; 球-台 251.8 mm 落 ITTF 区间; 胶皮 e_eff 0.80~0.84 贴文献 0.78 |
| 切向 | 半可用 | μ<0.8 滑动区敏感(0.05→6.11 m/s), ≥0.8 完全饱和(4.88 m/s 恒定); 三套方案 μ 1.4~1.8 全在饱和区 |
| 旋转 | 不可用 | 入射旋转 0~120 rad/s 出射恒 -100; 单帧接触抹平 + 100 rad/s 角速度钳位 |

**改进模型(注入层)**
- 架构: PyBullet 只当飞行器(碰撞 pair 禁用), 几何重叠检测触发, 事件处解析结算
- 公式: Jn = m(1+e)(−vn); jt = min(μ·Jn, |u|·m_eff), m_eff = 1/(1/m + r²/I); ω′ = ω + (r_c×J)/I
- 验证: V1 弹性回归 0.1981 vs 原生 0.1988(0.3%); V2 出射旋转随入射旋转单调(133.8→105.2); V3 μ 0.05~0.8 连续响应、0.8 以上物理锁死
- 与前沿关系: 与 Sony Ace(Conti 2026)的点接触+残差同构, 本文免真实数据

**统一口径(写论文/续作必须遵守)**
- 回弹 e_eff = √(回弹高度/(H−r)), 接触瞬间球心已下落一个半径; 用 H 口径偏低 3%
- 组合律非取大非乘积, 标定一律实测工作点, 禁用理论推演
- 原生"-100"= 表面速度匹配 + 强切向冲量 + 角速度钳位三机制

**实验坑(pybullet 3.2.7, 续作别踩)**
- 球侧 rollingFriction ≥ 0.01 会在接触求解冻结切向与旋转 → 标定一律 rolling=0
- 240 Hz 下高速球每步位移超薄壁厚, 单帧深穿透产生伪反向反弹 → 标定需 960 Hz
- 3.2.7 无 CCD 参数(逐体/引擎级都不存在); getDynamicsInfo 字段序与旧文档不一致(restitution 位实为惯性张量)
- 100 rad/s 角速度钳位会让高旋场景截顶

## 4. 未完成与后续入口

| 项 | 说明 |
|---|---|
| 目标载体定稿 | 中文核心(系统仿真/体育工程)或英文(RA-L/CASE)决定定稿语言与引文格式化(GB/T 7714 或期刊模板) |
| 模型扩展 1 | 球-台屈曲(Rémond 2023)对 e 的速度相关修正, 与 Conti 同思路 |
| 模型扩展 2 | "超滚"修正(Goodwill 2004: 出射旋转可超滚动平衡值), 当前锁死上限未含 |
| 模型扩展 3 | 侧缘接触/多点接触的几何重叠检测完善 |
| 拍子 URDF 对接 | 已决议不做(2026-08-30); 若重启, 输入 = 三套胶皮方案参数表 |
| 颗粒胶混合模拟 | 已决议不做(2026-08-30); 调研文档 §5.6 结论留档 |

## 5. 分支与提交

主线分支 `refactor/p0` 上按序提交: 4af84c5(球)/ d3565d7(胶皮)/ f4ca527(注入模型+大纲)/ c6d3222(文献)/ 14313e9(图)/ 5f17e19(初稿)。全部与本专题相关, 与其他工作树改动无交叉。