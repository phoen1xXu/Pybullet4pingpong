# docs/ 文档地图

> 2026-09-01 整理建立。季度报告的写作/排版/表述规范见 `写作与排版规范.md`（先读 §0 表述总纲），
> 各篇进度与剩余开口见 `报告体系全景编排.md`。

## 季度报告交付（报告一已提交，源文件不在本仓库）

| 报告 | 正文源 | 单栏 PDF | 双栏定版 PDF | 大纲（决议日志） |
|---|---|---|---|---|
| 二 六自由度关节控制 | 第二次季度报告.md | 同名 .pdf | 第二次季度报告_双栏.pdf | 第二次季度报告大纲.md |
| 三 仿真场景层 | 第三次季度报告.md | 同名 .pdf | 第三次季度报告_双栏.pdf | 第三次季度报告大纲.md |
| 四 数值方法与仿真保真度 | 第四次季度报告.md | 同名 .pdf | 第四次季度报告_双栏.pdf | 第四次季度报告大纲.md |
| 五 RL 决策层环境与策略分析 | 第五次季度报告.md | 同名 .pdf | 第五次季度报告_双栏.pdf | 第五次季度报告大纲.md |

- 双栏定版由 `ieee_dual/qN_report_ieee.tex` 编译，命名固定 `第N次季度报告_双栏.pdf`。
- 编译脚本 `tools/build_qN_pdf.py`（单栏）/ 插图生成 `tools/gen_qN_figs.py`。

## 规范与编排

- `写作与排版规范.md` — §0 表述总纲（工程化/防御化/技术化禁入交付文本）、双轨模板、期刊插图风格、编译验收
- `报告体系全景编排.md` — 报告一至六的全景编排、拆分决议、各篇剩余开口（当前唯一开口 = 报告六：对打与评估）

## 球-胶皮接触课题（论文线）

- `球胶皮接触仿真论文初稿.md` / `球胶皮接触仿真课题大纲.md` / `球胶皮接触仿真课题文献清单.md`
- `contact_paper_figs/` — 论文插图
- `HANDOVER_球胶皮接触课题.md` — 课题交接

## 交接与训练记录（HANDOVER_*）

- `HANDOVER_gravity_selfcollide.md` — 重力/自碰撞问题排查
- `HANDOVER_training_findings.md` — 训练期发现
- `HANDOVER_q4_report_writing.md` — 报告四写作交接（写作硬偏好已上收至规范）

## 文献调研

- `survey/` — 七章综述（01 引言 … 07 结论）
- `literature_review_notes.md` — 综述笔记底稿
- `q2_literature.md` — 报告二文献引用清单（A 类实际依赖 + B 类方法出处 + 节次映射，全系列引用体例先例）
- `q4_literature.md` — 报告四外部锚点文献
- `轨迹预测算法课题文献调研.md` — 轨迹预测课题
- `reference_deepmind_pingpong_rss2023.md` + `Robotic_Table_Tennis_RSS2023.pdf` — V2 复现线对标论文

## V2 复现线（导师任务，仅维护）

- `SPEC_v2_reproduction.md` — 唯一权威规格（决策日志/验收口径）
- `probe_cold_start_report.md` / `probe_20hz_simplified_report.md` / `probe_velocity_controller_report.md` — 探针报告（SPEC 引用，勿挪）
- `viz_ball_distribution_*.png` — 发球分布校准图（`tools/viz_ball_distribution.py` 输出，保研 PPT 证据）

## 图组与排版产物

- `q2_figs/` … `q5_figs/` — 各报告插图（png + pdf 矢量 + tikz 三格式，生成器 `tools/gen_qN_figs.py`）
- `ieee_dual/` — 双栏 IEEE tex 源 + 编译产物

## 相关目录（docs 之外）

- `../archives/arch_v1_single_arm/` — 自研环境线本体（TRAINING_PIPELINE / runs/README 血缘地图）
- `../archives/model_lineage.png`（+ `draw_model_lineage.py`）— 全仓库模型血缘图
- `../archives/ppt_assets/` — 保研 PPT 讲稿
