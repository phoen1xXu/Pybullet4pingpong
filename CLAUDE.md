# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目概览

PyBullet 乒乓机械臂仿真仓库, 代码主体在 `robot-hitting/`。两条环境线, 现实任务地位不同:

| 线 | 路径 | 现实定位 |
|---|---|---|
| **自研环境线(当前投入重心)** | `archives/arch_v1_single_arm/`(V1, 单臂接球 v3 + 双臂对打 v4) | ✅ 自研 RL 环境, 进度好难度低; 四篇季度报告全部基于它, **计划用它主力做成果/水结论** |
| **V2 复现线(导师任务)** | `src/v2/`(DeepMind RSS2023 纯仿真复现, GoogleV1Env) | 🚧 老板要求"基于闭源论文搭自己的仿真平台"; 完整复现难度大(6B 步训练规模、网络细节缺失)进度慢, 当前非投入重心 |

**背景**: 导师要求基于 Google DeepMind 闭源论文(pingpong RSS2023)搭仿真平台 → 复现线(上表 V2)因此存在; 复现性价比低, 当前投入重心在自研线(进度好, 成果与报告都从这出)。**注意: 两条线后面都还有可能动, 不把任何一条当死线**——遇到涉及某一线的任务, 按任务实际处理, 不要假设某条线"冻结"。原"归档区只读、改逻辑去 V2 主树"只适用于以 V2 为唯一主力的历史时期, 现在两条线都活。

## 环境与命令(均在 `robot-hitting/` 下)

- **解释器**: `.venv311/Scripts/python.exe`(Python 3.11.9)。不要用 `python`/`python3`(微软商店空别名); 中文输出加 `PYTHONIOENCODING=utf-8`。
- **测试**: `.venv311/Scripts/python.exe -m pytest src/v2/tests/ -q`(全套 **143 测试**, ~36s); 单文件如 `... src/v2/tests/test_state_machine.py`。pytest 从 `robot-hitting/` 启动, conftest 自动加 sys.path。仓库惯例:**新增组件必须带测试**。
- **自研线(档案区)可直接跑**(脚本靠自身目录加 sys.path, 不必 cd; 权重就地放好):
  - GUI 平台: `archives/arch_v1_single_arm/run_platform.py`
  - 双臂对打: `archives/arch_v1_single_arm/eval_stage4_selfplay.py`; 五档泛化 `eval_generalization.py`
  - 重训单臂: `archives/arch_v1_single_arm/train_sac.py`(Stage 1 起步)
- **V2 线训练**(仅维护): BGS 主训练 `train_bgs_v5.py --workers N --n-iterations M --name xxx`; PPO 对照 `train_ppo_supervised.py -- --timesteps 100000 --name roundN`(`--` 后透传给 `src/v2/gym_env.py`, 监管父进程崩溃自动续跑)。
- **依赖锁版**: numpy≥2 / sb3==2.3.2 / gymnasium==0.29.1 / pybullet==3.2.7(Windows 无 wheel, 重装需 MSVC 源码编译), 勿乱升。

## 自研环境线(归档区 = V1 本体, 成果主战场)

一句话: 单臂 5 自由度机器人(# 2 滑轨 + 6 臂 = 8 关节, combined_robot_paddle.urdf)的**回合制单步 bandit**——预测来球轨迹 → 决策 9D 高层意图挥拍方案 → IK 落 8 关节 → 确定性执行管线 → 回击到对方半台 `return_target` 点; 奖励收官结算(命中对方半台为主)。策略无时间记忆、无多步信用分配——这不是缺陷, 是单拍任务下的合理选择(决策窗 ~0.3s 内无多步结构)。

- **训练阶段谱系**(详细权重血缘一律看 `runs/README.md`, ★必读单一真相源):
  Stage 0 预训 → Stage 1(基础单臂) → Stage 2a(泛化区间, 单臂链最强) → Stage 3(目标随机化, ⚠ 失败样本有教训) → Stage 4A/4B(双臂自对弈, 当前最强评估默认 = `sac_stage4b_spread`); 另有 diffusion 模仿学习线(scripts/)与 v4 诊断工具。
- **关键文档**: `TRAINING_PIPELINE.md`(训练管线/outcome 词表/奖励系数单一真相源)、`REFACTOR_PLAN.md`(已执行完的重构阶段记录)、`docs/single_arm_chain_analysis` 等分析文档。
- **分段约定**: 归档区原约定"只读、改逻辑去 V2 主树"是 V2 为唯一主力时期的规则, **当前两线皆活, 该约定不再自动适用**——遇到自研线开发任务按实际情况处理, 必要时与用户对齐改法。
- 该线代码用的是**真值观测 + Magnus 开 + 台 rest 0.90** 等 V1 口径(与 V2 复现线的论文口径不同), 报告三 §4.5 参数表是交叉核对基准。

## V2 复现线(`src/v2/`, 导师任务, 当前非投入重心)

完整规格见 [`docs/SPEC_v2_reproduction.md`](robot-hitting/docs/SPEC_v2_reproduction.md)(唯一权威文档, 含全部决策日志与验收口径), 此处只列维护必须知道的不变量:

- 核心数据流: 每 **40Hz**(`clock.py::ENV_HZ`) env.step → 8 帧观测窗 → 策略 → 8 维关节速度 → 50 个 1ms 物理子步。env 类 `GoogleV1Env`(`env.py`), 配置单一真相源 `src/v2/configs/*.yaml`。
- 模块: `ball.py`(风阻 0.47, Magnus 默认关, **spawn 时质量覆盖 2.7g**——URDF 遗留 3.31g 是坑) / `state_machine.py`+`referee.py` / `rewards.py`+configs / `observation.py`/`latency.py`/`domain_random.py`/`control.py` / `bgs.py`+`policy_net.py`+`policy_np.py` / `rollout.py`+`trainer.py` / `gym_env.py`(sb3 PPO)。
- **`gym_env.py` 顶部 OMP/OPENBLAS/MKL 单线程 env var 是 Windows 崩溃修复, 勿删**(torch vs numpy 双 OpenMP 互踩 → exit 139)。
- **核心决议**: solve 判定 = 纯 θ 评估钩子事件奖励均值 ≥ **1.95**(评估口径 2.0×97.5%, 只算 hit+land); 碰撞 = 软惩罚(触发步 -1, 不即刻 done, 持续 ≥20 连续步兜底终结); 训练路线已从 BGS 转 sb3 PPO(runs 里 `googlev1_ppo_40hz_*` 即证据); 默认关延迟+关域随机化, `--latency --randomize` 开论文口径。
- runs 命名: `runs/googlev1_bgs_<日期>_<名>/`、`runs/googlev1_ppo_{hz}hz_<日期>_{名}/`(PPO 必须标注决策频率——权重频率错配直接失效)。整个 `runs/` gitignore; 关键权重 `git add -f` 显式纳入。

## 季度报告体系(成果载体)

已交付五篇(报告一=二自由度滑轨, 二=六自由度关节控制, 三=仿真场景层, 四=高层意图决策层 RL, 五=RL 决策层环境与策略分析), 在 `docs/第二/三/四/五次季度报告.md` + 大纲文件; 定版交付形态为双栏 IEEE 版 `docs/第N次季度报告_双栏.pdf`(由 `docs/ieee_dual/qN_report_ieee.tex` 编译)。配套实验脚本 `tools/qN_exp_*.py`、图 `docs/qN_figs/`(由 `tools/gen_qN_figs.py` 生成)。报告素材根是**自研线**(v3 单臂), 非 V2 线。唯一剩余开口 = 报告六(强化学习: 对打与评估)。

- 叙事姿态: 以代码与运行数据为真相来源; 表述论文化学术化, 工程化/防御化/技术化表述禁入交付文本(规范 §0 表述总纲, 判据 = 读者是论文读者); 内部口径更正只进大纲决议日志, 不进交付文本。
- 写作偏好: 禁引号类比、禁破折号阐述、少括号; 正面叙事; 终端工具输出用单行 `\r` 刷新、只打印裸数值数组。
- 另有保研 PPT 交付件(archives/ppt_assets/, gitignore 的 pptx)与综述(docs/survey/)平行产物。

## 索引

- `archives/arch_v1_single_arm/runs/README.md` — 自研线权重血缘地图(单一真相源, 必读)
- `archives/arch_v1_single_arm/V5_PLAN.md` — V5 对抗比赛环境升级计划(出发点问题解决方案, 含路线图与关卡)
- `archives/arch_v1_single_arm/TRAINING_PIPELINE.md` — 训练管线/outcome 词表/奖励系数
- `archives/model_lineage.png` + `archives/draw_model_lineage.py` — 全仓库模型血缘图(根=Stage 0, v4 线从 Stage 3 fork)
- `docs/README.md` — docs/ 目录文档地图(报告交付/大纲/规范/课题/图组索引)
- `docs/SPEC_v2_reproduction.md` — V2 复现规格(权威, 含测试清单 §11、消融 §12)
- `docs/写作与排版规范.md` — 报告写作与排版规范(§0 表述总纲/双轨模板/期刊插图/编译验收)
- `docs/报告体系全景编排.md` — 六篇报告全景编排与各篇剩余开口
- `docs/第五次季度报告大纲.md` — 最新报告的口径决议与写作原则
- `docs/HANDOVER_*.md` — 交接/训练发现记录