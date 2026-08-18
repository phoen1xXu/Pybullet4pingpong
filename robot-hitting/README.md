# robot-hitting — 乒乓机械臂仿真仓库

> 当前 = **V1 单臂架构(全部归档)** + **V2 新架构(主树待建)**。

## 目录分界

| 路径 | 内容 | 状态 |
|---|---|---|
| `archives/arch_v1_single_arm/` | V1 全量快照: 训练/展示脚本、GUI、权重、血缘文档 | ✅ 只读归档(可跑, 见其 README) |
| `src/` | V2 新架构代码(新状态/动作空间, 如 `HittingEnvV5`) | 🚧 待创建 |
| `runs/` | V2 权重目录 | 🚧 放旧重构权重的空目录已迁至归档; 现在只剩未跟踪旧产物(可删, 见下) |
| `requirements.txt` | 环境依赖(当前基线, 不含归档区新增项) | 现行 |
| `.venv311/` | Python 3.11 虚拟环境(GUI/训练/评估共用) | 现行 |

## V2 新架构约定(避免和 V1 互相踩)

- **环境类名**: `HittingEnvV5` 起(替换/并存 V1 的 `HittingEnvV3`/`HittingEnvV4SelfPlay`)。
- **入口脚本**: 用新名 `train_sac_v5.py`、`eval_v5_*.py`、`run_platform_v5.py`——旧名已被归档区占用, 不要复用。
- **权重目录**: `runs/<arch2>_<阶段>_<日期>/`, 别写进旧 run 目录。
- **入库口径**: 未演示依赖的权重放 `.gitignore`(整个 `runs/` 默认忽略); 若 V2 演示脚本要默认某个权重,
  用 `git add -f runs/<…>/final_model.zip` 显式纳入(gitignore 不影响已写进索引的文件)。
- **别动归档区**: 改逻辑在 V2 区; 归档区是"新旧对照"的基准。

## 环境

- 解释器: `.venv311\Scripts\python.exe`(Python 3.11.9)。PyCharm 中把 `robot-hitting/` 设为 Sources Root,
  并把 `archives/arch_v1_single_arm` 也设为 Sources Root(或在 PyCharm 里单独打开归档区跑 V1 脚本)。
- 依赖版本约束(numpy≥2 / sb3==2.3.2 / gymnasium==0.29.1 / pybullet 3.2.7)见 `requirements.txt` 顶部注释, 勿乱升。

## V1 遗留的主树 `runs/` 未跟踪产物

归档区只带走了被 git 跟踪的 15 组关键权重; 主树 `runs/` 下还留着未跟踪旧产物
(`sac_stage3.5_short_focus`、`stage4_selfplay_20260730_193930`、`diffusion_v1` 及部分 checkpoint/日志),
占 ~几百 MB, 已无代码引用。确认不需要后可直接删掉释放空间(想误删恢复? 它们不在 git, 删前想清楚)。