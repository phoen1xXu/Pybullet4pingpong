# 乒乓球机器人 · 模型训练迭代流程文档

> 对应代码库: `robot-hitting/`
> 覆盖内容: SAC 课程式强化学习主链(单臂 → 双臂自对弈)、扩散策略模仿平行线、评估工作流与经验教训。
> 配套图片: `../model_lineage.png`(模型迭代路线图),`draw_model_lineage.py`(绘图脚本)。

---

## 0. 概述

项目目标是让机械臂在 PyBullet 物理仿真中学会**接球 → 挥拍回球**,并最终具备**双臂对打**能力。训练采用两条互补的技术路线:

| 路线 | 算法 | 现状 | 最强产物 |
|---|---|---|---|
| RL 主链 | SAC(Stable-Baselines3)+ VecNormalize | 训到 4B 阶段,单拍命中 97.7% | `runs/sac_stage4b_spread` |
| 模仿平行线 | Conditional DDPM(扩散策略) | 独立评估命中 79% | `scripts/runs/diffusion_v2_relabeled` |

环境与策略的关键设计:**策略只输出高层击球意图**(期望击球点 + 拍面法向 + 挥拍速度,9D),底层执行(逆运动学、三段式挥拍)由 `robot_controller.py` 完成,不占用策略容量。

---

## 1. 环境层设计

### 1.1 单臂击球环境 `HittingEnvV3`(src/hitting_env_v3.py)

- **动作空间(9D)**:`hit_point(3) + paddle_normal(3) + swing_velocity(3)`
  - `hit_point` ∈ x[-1.0,1.0], y[-1.8,-0.5], z[0.85,1.50]
  - `paddle_normal` 自动归一化
  - `swing_velocity` ∈ x,y,z[-3~3, 1~6, -1~3] m/s
- **执行流程**:找球到达击球点时刻 → 计算 pre/post hit 位姿 → 四段运动(接近 → 加速击球 → 跟随 → 观察结果)
- **命中结果(outcome)枚举**(单一真相源:`src/training/sb3_training.py::OUTCOME_KEYS`,8 类):`hit_and_land_opponent / hit_but_land_self / hit_but_net / hit_but_out / hit_but_no_land / missed / missed_far_from_traj / missed_insufficient_time`
- **奖励系数(节选)**:命中对方半台 +50、精准落点 bonus(scale 30)、漏接 -50、下网/出界 -3、渐进 shaping(scale 10, decay 8)

### 1.2 双臂自对弈环境 `HittingEnvV4SelfPlay`(src/hitting_env_v4_selfplay.py)

两个机械臂镜像布置于 Y=±2.5,单个共享策略轮流发拍,Agent B 的 obs/action 自动做 180° 坐标镜像,保证策略永远看到"自己在南侧"的视角。**一个 episode = 一整轮对打,直到失误**;episode 上限 20 拍(`MAX_RALLY_STEPS`)。

奖励为对打专项重设计(与 v3 完全不同,故不得复用 v3 的 replay buffer,见 §6):

| 项 | 值 | 说明 |
|---|---|---|
| 合法回球(过网落对方半台) | +14 | 每拍 |
| 成功击球 | +7 / 拍 | 叠加 |
| 回合数线性 bonus | 4×(rally+1),封顶 +20 | 让"延续对打"成为优先目标 |
| 漏接 | -18 | 最深惩罚 |
| 打到但下网/出台/落自己半台 | -7 | |
| 靠近击球点 shaping | 10·exp(-12·d) | 只引导不主导 |

---

## 2. 训练管线总览

SAC 主链是**课程式单链迭代**:每一步从上一个 `final_model.zip` 热启动(权重 + VecNormalize 统计,部分连 replay buffer 一并继承)。可视化血缘图见 `../model_lineage.png`。

```
零起点训练(早期脚本已删)
└─ sac_20260709_212941        ▸ 基础单臂,302k 步,命中 83%
   └─ sac_stage1_ywide        ▸ 加宽来球 Y,382k 步,命中 69%(任务变难)
      └─ sac_stage2a_wide     ▸ 扩到 D/E 评估区间,35k 步,命中 83%
         ├─ sac_stage3_target_random  ▸ target 随机化,80k 步,命中 24%(⚠ 失败)
         ├─ sac_stage3.5_short_focus  ▸ 短球专项,110k 步,命中 35%(⚠ 中下)
         └─ ▸▸▸ 环境切换 v3→v4,奖励重写 ▸▸▸
            ├─ stage4_selfplay_20260730  ▸ 早期自对弈,500k 步,rally≈2.2
            │  └─ sac_stage4_selfplay     ▸ 修正 VecNorm 加载,rally 2.7
            │     └─ sac_stage4b_target   ▸ target 化,150k 步,命中 84.7%
            │        └─ sac_stage4b_spread ★ 当前最强,80k 步,命中 97.7%,rally≈12
(平行支线)扩散模仿: sac_20260709 采数据 → 重标定 → diffusion_v1 / diffusion_v2(79%)
```

**训练脚本与产出关系对照:**

| 运行目录 | 生成脚本 | 状态 |
|---|---|---|
| `sac_20260709_212941` | (早期脚本,已删) | 存档 |
| `sac_stage1_ywide` | `train_sac.py` | 现行 |
| `sac_stage2a_wide` | `train_sac_stage2a.py` | 现行 |
| `sac_stage3_target_random` | `train_sac_stage3.py` | 现行 |
| `sac_stage3.5_short_focus` | (脚本已删) | 断点 |
| `stage4_selfplay_20260730` / `sac_stage4_selfplay` | (旧名 `train_stage4_selfplay_fixed.py`) | 已改名 |
| `sac_stage4b_target` | (前身 RUN_NAME) | 断点 |
| `sac_stage4b_spread` | **`train_stage4_selfplay.py`** | 现行主线 |

---

## 3. 各阶段详情

### Stage 0 — 基础能力(`sac_20260709_212941`)

- 目的:从零获得"接住来球并打上对方台"的最小能力,作为后继所有阶段的起点与**扩散线的 expert 来源**。
- 结果:训练末段单拍命中 **83%**、漏接 8%、出界 6.5%。

### Stage 1 — 泛化加宽 Y(`sac_stage1_ywide`, `/train_sac.py`)

- 目的:把来球 Y 分布从训练点(-1/3L)拓宽,改善 Y 分布外泛化(评估档位 C)。
- 配置:`TOTAL_TIMESTEPS=80k`(注释注明原版 300k+ 已完成)、`N_ENVS=4`、`LR=3e-4`、`BUFFER=200k`、`NET=[256,256]`、`CHECKPOINT_EVERY=10k`;从 Stage 0 热启动(SAC+VecNorm)。
- 结果:更宽任务下命中 69%,D 档远 OOD 从 76.7% 目标提升、E 档目标 90%+(见 §5 档位说明)。

### Stage 2a — 一次性扩到评估区间(`sac_stage2a_wide`, `train_sac_stage2a.py`)

- 目的:直接将 launch 分布扩到最终评估档 D/E——X:±0.48W、Y:-0.45L~-0.20L,覆盖 A/B/C/D/E 全档。
- 配置:`TOTAL=35k`(replay 冷启动补偿)、`CHECKPOINT_EVERY=5k`;从 Stage 1 热启动。
- 曲线特征:热启动后因分布突变先跌到 -17,随后 35k 步内爬回并最终命中 **83%**。

### Stage 3 — target 通道激活(`sac_stage3_target_random`, `train_sac_stage3.py`)⚠

- 目的:让 obs 后 3 维 target 从"死通道"变成"活通道",实现**指哪打哪**;每次 reset 随机 target ∈ X[-0.4,0.4], Y[0.3,1.3];`R_LANDING_PRECISION_DECAY 3→5` 逼精度。
- 配置:`TOTAL=80k`、`LR=2e-4`、从 Stage 2a 热启动(含 replay buffer 300k)。
- 结果:**失败样本**——命中率跌至 24%、出界飙到 40%。教训见 §6(目标通道在 v3 奖励下难以激活,该方向在 v4 奖励设计下才成功)。

### Stage 3.5 — 短球专项(`sac_stage3.5_short_focus`)

- 目的:近网短球训练,(推测)承接 Stage 3 权重,生成脚本已删除。
- 结果:命中 35%、出界 35%,中等偏差;被自对弈线取代。

### Stage 4A — 双臂自对弈(早期三连)

- **`stage4_selfplay_20260730_193930`**(旧脚本):首个自对弈训练,500k 步,monitor 25.6 万回合,rally 1.65→2.15。
- **`sac_stage4_selfplay`**(旧名 `train_stage4_selfplay_fixed.py`):**关键修复——必须加载继承链上的 VecNormalize**,否则策略收到未归一化 obs,出现 90% missed(见 §6 教训 1);不加载 v3 replay(奖励语义不同)。命中 75.3%,rally 2.7、max 20。
- **`sac_stage4b_target`**(前身 RUN_NAME):target 化自对弈,150k 步,命中 **84.7%**,rally 5.2。此时 target 通道在 v4 奖励下被成功激活。复现脚本 `train_sac_stage4a.py`(P1.4 补入,历史权重随链入库)。

### Stage 4B — 当前最强(`sac_stage4b_spread`, `train_stage4_selfplay.py`)

- 目的:`TARGET_X∈[-0.50,0.50], TARGET_Y∈[0.45,1.05]` 的 spread 化训练,从 `sac_stage4b_target` 热启动(`RESUME_FROM` 硬编码确认)。
- 配置:`TOTAL=80k`、`N_ENVS=4`、`LR=1e-4`(热启动别冲太猛)、`BUFFER=300k`。
- 结果(训练曲线,未跑正式评估):单拍命中 **97.7%**,漏接 0.7%,**平均 rally ≈ 12 拍**,p90 封顶 20 拍,rally 上界触到 `MAX_RALLY_STEPS`。落点跟踪 `land/std_x≈0.11m`、`land/std_y≈0.20m`。

---

## 4. 扩散策略模仿平行线(scripts/)

与 SAC 链完全独立,把最强早期 SAC 模型当"教师"采数据,走行为克隆 + 扩散去噪路线,目标是拿到一条不依赖 RL 的轻量策略线。

```
sac_20260709_212941 (expert)
└─ scripts/collect_expert_data.py   → data/expert_demos.npz (12 000 球,deterministic)
   └─ scripts/relabel_demos.py      → data/expert_demos_relabeled.npz(用轨迹预测器重标定 goal)
      ├─ scripts/train_diffusion.py → scripts/runs/diffusion_v1/(未重标定数据)
      └─ scripts/train_diffusion.py → scripts/runs/diffusion_v2_relabeled/(重标定数据,ep100/200/300+final)
```

- **网络与训练**:Conditional DDPM(DenoiserMLP,hidden 256×4 层,DDPMScheduler 100 步,AdamW lr 2e-4,300 epochs,batch 256,仅 filter 成功样本),条件为归一化 obs(含 target)。
- **评估(v2,`scripts/runs/diffusion_v2_relabeled/eval_data.npz` 确认)**:200 球中 158 球命中对方半台 = **79%**、2 出界、40 漏接;落点中位误差 **0.156m**。
- 扩展方向:迁移更强 expert(如 `sac_stage4b_spread`)重新采数据,大概率继续涨点。

---

## 5. 评估与监控工作流

### 5.1 训练期指标(写入各 run 的 `SAC_*/events.out.tfevents.*`,TensorBoard)

- `rollout/ep_rew_mean / ep_len_mean`
- `outcome/hit_and_land_opponent` 等 8 类 outcome 分布(OutcomeLogger callback, 见 `src/training/sb3_training.py`)
- `landing_dist_mean / median`,自对弈期 `land/corr_* / std_* / track_err`、`rally/mean / p90 / max`

> 注意:早期多数 run 未落盘 Monitor CSV(仅 `stage4_selfplay_20260730` 有),训练期曲线只能从 TensorBoard 复盘。

### 5.2 正式评估脚本

| 脚本 | 用途 | 默认/参数模型 |
|---|---|---|
| `eval_generalization.py` | A/B/C/D/E 五档分布外评估 | A 训练点(Baseline 85%)/B X 插值(75%)/C Y OOD(8.3%)/D 远 Y/E 边线 X |
| `eval_target_response.py` | 检测 target 通道是否"活" | 固定来球,3 个 target 各自打 30 球,看落点是否随 target 移动 |
| `eval_stage4_selfplay.py` | 自对弈可视化 + 逐拍命中率/rally/落点 | 加载 `sac_stage4b_spread` 类模型 |

**当前缺口**:Stage 3 之后的模型均未跑上述正式评估(`eval_target_response.py` 默认路径还指向效果最差的 `sac_stage3_target_random`);当前最强模型的 97.7% 来自训练曲线而非评估脚本。

---

## 6. 关键经验教训

1. **VecNormalize 状态必须随权重一起继承**(Stage 4A 曾因漏加载导致 90% missed——策略拿到未归一化 obs 行为直接崩坏)。
2. **环境奖励语义改变时不得复用旧 replay buffer**(v3→v4 奖励完全不同,旧 reward 标签会毒化 critic)。
3. **target 通道的激活依赖奖励设计**:在 v3(单臂)里 target 随机化训到命中仅 24%;换到 v4(对打)奖励体系后,target 化顺利收敛(84.7%→97.7%)。
4. **热启动后分布突变会产生训练跌幅**,需留足步数回爬(Stage 2a 先跌 -17 再 35k 内爬回)。
5. **"命中了"≠"指哪打哪"**:命中率高不代表落点精度好,须以 `landing_dist` / target 相关性单独评估。

---

## 7. 当前状态与建议下一步

**现状**
- 最强模型 `runs/sac_stage4b_spread/final_model.zip`(命中 97.7%,rally ≈ 12),`train_stage4_selfplay.py` 可直接热启动继续训。
- 扩散线 v2 有独立评估量化(79%),是数据证据链最完整的一条。
- 可视化平台 `run_platform.py` 仍加载最老的 `sac_20260709_212941`,未跟上主线。

**建议**
1. 用 `eval_stage4_selfplay.py` 对 `sac_stage4b_spread` 跑正式评估,把 97.7%/rally 12 落到可复现的评估报告。
2. 修复 `eval_target_response.py` / `run_platform.py` 的默认模型路径到 4B 线。
3. 扩散线替换 expert 为 `sac_stage4b_spread`,重采数据二次训练挖掘上限。
4. 整理资料库:补齐被删脚本继承关系(stage3.5 / stage4 前身)的训练记录,避免血缘断点继续丢失。

---

*文档维护说明:模型迭代/血缘关系随时间变化,更新时同步维护 `../model_lineage.png`(`py -3.11 ../draw_model_lineage.py`)。*