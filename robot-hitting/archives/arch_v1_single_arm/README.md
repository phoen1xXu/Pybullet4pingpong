# arch_v1_single_arm — 单臂架构 V1 归档区

**一句话定义**: 单臂 5 自由度机器人(红/黑橡胶 paddle)的任务是——回合制单步 bandit: 预测来球轨迹
→ 决策一个挥拍动作 → 把球回击到对方半台指定 `return_target` 点。奖励在收官时结算(命中对方半台为主目标)。

**不是给你跑的 live 代码, 是打的包** —— 本文档所在目录 = V1 架构的快照, 含全部训练/展示脚本与关键权重,
**脱离 git 也能跑**; 若 git 是空的, 权重也能从旧提交恢复(见文末"还原方式")。

---

## 目录结构

```
arch_v1_single_arm/
├─ README.md                ← 本文件(备注入口)
├─ requirements-arch1.txt   ← V1 依赖锁定(同一套 .venv311)
├─ train_sac.py             ← Stage 1: 基础单臂 SAC(302k 步, 命中 83%)
├─ train_sac_stage2a.py     ← Stage 2a: 扩到 D/E 评估区间(35k 步, 命中 83%, 单臂链最强)
├─ train_sac_stage3.py      ← Stage 3: target 随机化(⚠ 失败样本, 教训见 TRAINING_PIPELINE §6)
├─ train_sac_stage4a.py     ← Stage 4A 复现脚本(血缘断链补漏, 未入库权重的重建口径)
├─ train_stage4_selfplay.py ← Stage 4A/4B 双臂自对弈(当前最强评估默认 = sac_stage4b_spread)
├─ eval_generalization.py   ← Stage 2a 五档泛化 A/B/C/D/E 对比
├─ eval_stage4_selfplay.py  ← 双臂对打可视化 + 落点统计
├─ eval_target_response.py  ← 判别模型对 obs.target 通道有无真实响应
├─ run_platform.py          ← GUI 仿真平台(随机发球 + 调参 + 实时曲线)
├─ gui/  scripts/  tools/   ← GUI 组件 / 模仿学习线(diffusion) / v4 诊断工具
├─ src/                     ← V1 环境与训练骨架(HittingEnvV3/V4SelfPlay、sb3_training.py)
├─ docs/                    ← 分析文档(single_arm_chain_analysis 等)
├─ TRAINING_PIPELINE.md     ← V1 训练管线(血缘/outcome 词表/奖励系数单一真相源)
├─ REFACTOR_PLAN.md         ← 重构计划(已执行完毕的阶段记录)
└─ runs/
   ├─ README.md             ← ★ 权重血缘地图(单一备注真相源, 必读)
   ├─ sac_20260709_212941/  ← Stage 0 预训(入职前基线)
   ├─ sac_stage1_ywide/  sac_stage2a_wide/  sac_stage3_target_random/
   ├─ sac_stage4_selfplay/  sac_stage4b_target/  sac_stage4b_spread/
   └─ diffusion_v2_relabeled/
```

权重血缘、各 run 的步骤数/命中率/父阶段, **一律以 `runs/README.md` 为准**, 本 README 不重复写第二套数字。

---

## 怎么跑(演示最优先)

环境: `robot-hitting/.venv311`(Python 3.11, 注意 numpy≥2 / sb3==2.3.2 / gymnasium==0.29.1, 见 requirements 顶部注释)。
从**归档根目录**启动脚本(脚本靠"自身所在目录"加入 sys.path, 不必 cd 特定位置):

```bash
.venv311/Scripts/python.exe archives/arch_v1_single_arm/run_platform.py          # GUI
.venv311/Scripts/python.exe archives/arch_v1_single_arm/eval_stage4_selfplay.py  # 双臂对打
.venv311/Scripts/python.exe archives/arch_v1_single_arm/eval_generalization.py   # 五档泛化
# 重训单臂任意阶段:
.venv311/Scripts/python.exe archives/arch_v1_single_arm/train_sac.py
```

PyCharm: 把 `archives/arch_v1_single_arm` 右键 **Mark Directory as → Sources Root**, 脚本里的
`from src.…` 才不标红(运行时靠脚本内 sys.path, 与 IDE 无关)。

---

## 与主树的分界

- **归档区 = V1 只读**。要改训练逻辑/换状态动作空间, 一律去主树新建(HittingEnvV5 起), 不要改动本目录。
- 主树 `src/`、`runs/` 已为 V2 新架构腾空; 新架构约定见主树 `README.md`。
- 主树 `.gitignore` 的 `runs/` 规则同样匹配归档区的 `archives/*/runs/` —— 归档权重靠 `git mv` 显式入索引才被跟踪。

## 还原方式

1. 前文已述: 本目录代码 + 关键权重在 git 中(committed), 用 `git checkout <commit>/<tag>` 或 worktree 均可。
2. 若只需要再跑: 直接在归档根跑(如上)。权重已在 `runs/` 就地放好。
3. 历史版本: 本目录曾被打 `arch-v1` 标签(见 git tag 列表)作完整冻结点。