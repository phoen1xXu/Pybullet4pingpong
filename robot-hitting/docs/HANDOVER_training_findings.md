# 交接文档: 训练路径实证(round1-4)与摆动问题解剖

> 生成时间: 2026-08-20 · 分支: refactor/p0。
> 接手人请先读本文件, 再读 `docs/SPEC_v2_reproduction.md`(§5 奖励 / §8.2 PPO 入口)
> 与 `docs/HANDOVER_gravity_selfcollide.md`(重力补偿/自碰撞, 已被本文件 §4 扩展)。
> **一句话现状**: 四轮 PPO 全部零触球; 已定位是**奖励塑造与任务目标错位**
> (税把策略塑进"安静站姿/悬高摆动"盆地), 不是观测不足也不是频率问题;
> 下一步杠杆 = 执行层平滑 + 缺口式平滑税 + 奖励密度(§6)。

## 1. 本会话已落地并提交(干净历史)

| commit | 内容 |
|---|---|
| 24b6a6a | 频率 20→40Hz + clock.py 单一旋钮(hz 实例级派生子步/超时/步长/奖励时基)+ runs 目录标频率 + PPO 崩溃自动续跑监管(单线程 OpenMP + PeriodicSaveCallback + train_ppo_supervised.py) |
| 7f6ead5 | base_rotate 阈值 -2.0→-0.2 激活 + **修 _base_idx 索引错位**(URDF 全局索引→config 可控序, 曾误读 x_slide)+ 拍高探针改 black_rubber_link 盘心 + GUI 拍面标注与高度比对 |
| 1320ef7 | 拍面朝向惩罚 paddle_orientation_penalty(w=0.5, cone_cos=0.7071 线性缺口, 每步) |

**崩溃根因(已确认)**: torch libiomp5md 与 numpy OpenBLAS 在 Windows 双 OpenMP 互踩内存
→ round2/2b 分别崩于 68,608/42,496 步(exit 139, 无 traceback); round2c 单线程化
(`OMP/OPENBLAS/MKL_NUM_THREADS=1`) 80k 步全通。已 `setdefault` 固化在 gym_env.py 顶部。

## 2. 当前工作区未提交改动(接手时先审/先提交)

```
M src/v2/env.py                   碰撞软惩罚(hz=None 归一 + collision_grace_steps=20)
M src/v2/tests/test_env_robot.py  软碰撞两测试(grace 内不 done / 持续 ≥grace 兜底负)
M src/v2/tests/test_rollout.py    20 集冒烟断言放宽(软碰撞+税下单集可为负, 界 -400)
M docs/SPEC_v2_reproduction.md    碰撞软惩罚决议(§3/§5)
M src/v2/replay_gui.py            --ckpt 缺省自动选最新 runs/*/ppo.zip(直接运行即回放)
```

## 3. 四轮训练实证(同一配方指针: 全部零触球)

| 轮 | 配方差异 | 结局 |
|---|---|---|
| round1 | 20Hz, 延迟开, 随机化开, 硬碰撞 done | 100k 步 ep_rew 平台 1.2-1.4, hit/land 全 0, std 恒 0.77 |
| round2/2b | 同上 + 伺服/自碰撞新语义 | 崩于 68k/42k(双 OpenMP) |
| round2c | + 单线程 OpenMP | 80k 全通, **ep_len 冻结 3.02**, std 0.55, 零触球(硬 done 截断) |
| round3 | 40Hz, 延迟关, 随机化关, 硬碰撞 + 朝向税/base 税 | **6.5k 步内塌缩**: ep_len 5.5→3.0 冻结 30k+, std "假学习"(1.0→0.75 行为不动), 零触球 |
| round4 | 40Hz, 延迟关, **碰撞软惩罚** + 全税 | ep_len 3→46(存活窗口打开), 但 100k 步固化: ep_len 31-33 冻结, ep_rew −0.1 平坦, std 0.72→0.70, ev=+0.43, hit 恒 0 |

**实证结论(机制链, 已闭环)**:
1. 硬碰撞 done 的截断效应 = round1-3 的元凶: 任何挥拍在到达 P1_PADDLE 前被腰斩,
   正例不可达, 策略只有"冻结"一条逃生路;
2. round4 软碰撞把存活窗口打开(ep_len 46), 但策略钻进**"quiet 盆地"**: 拍心 z 悬高
   0.94-1.64(躲拍高税)、自碰 0 步(避碰完美)、朝向税全躲 —— 但和球路完全错位;
3. 行为学实测(round4 确定性回放 8 集): 终止全是状态机事件 —— `ROBOT_BODY`(球弹起
   打臂身)或 `GROUND`(落地无人接), 零碰撞零超时零触拍;
4. 判定固化参数: ep_rew 斜率(20-30k 窗口 <+0.05/10k 且 hit=0)、std×行为联动假学习、
   ev、确定性评估(缺仪表, 建议加 TaskMetricsCallback)。

## 4. 摆动问题解剖(重要: 惩罚"触发了但结构性失效")

排除法顺序: 观测空间充足性 → 频率一致性 → 惩罚结算结构(最终定位):

1. **决策/环境频率 1:1 一致**(40Hz = 25ms/步, sb3 predict 每 tick 一次)。
   伺服在 tick 内保持目标速度、边界跳变 —— 奖励采的 acc 正是这个跳变, 口径无错位;
2. **观测充足性被否**: 关节角+速度含全部碰撞/姿态信息(信息论充分), round4 全量观测
   下仍固化 → 非观测问题;
3. **惩罚真账本**(round4 回放实测): **acc 违规占比 95.5-97.9%, jerk 90.9-95.8%**,
   动作符号翻转 22-36% 步 —— 惩罚不是没触发, 而是:
   - 结算结构封顶 0.6/集 + 计次无幅度边际(98% 与 5% 违规近等)→ "反正封顶"固定税, 与决策正交;
   - 40Hz 下 acc 限换算逐 tick Δv ≈ 0.06 rad/s, 对活跃追踪天然不可达 → 只罚"活不活跃"不罚"抖不抖";
   - 账面性价比: 封顶 0.6 vs 事件 +2 → 挥动仍是"净赚 1.4 的赌博";
4. **提升频率无效(已论证+已有对照)**: acc 测量对同一物理运动 Hz 不变(限值随 dt 同比例缩放);
   20→40Hz 实证摆动形态原封不动; 更高 Hz 决策环对球跟踪更积极 → 违规更多;
   且决策成本 ×2.5、8 帧历史窗口时间跨度减半。**论文口径 20-100Hz 对学击打差异不大。**

## 5. 已生效的奖励组件全景(以 40Hz/评估口径为准)

hit +1 / land +1(评估 2.0 只此两项); 限值型 vel0.4/acc0.3/jerk0.3/angle1.0 done 补全结算;
bad_collision **-1/触发步, 不 done**(软, 持续 ≥20 步兜底); base_rotate **-1/步 @<-0.2m**(已激活+修索引);
paddle_height **-1/步 @黑胶盘心 z<0.885**; multi_joint -0.02×Σu(免罚前3);
paddle_orientation **-0.5×max(0, 0.7071−n_y)/步**(锥面缺口)。

## 6. 下一步待办(建议顺序, 一次动一个变量)

1. **执行层平滑(首选)**: 伺服将 40Hz 方块速度目标在 25ms 内线性/低通插值下发(1ms 子步),
   从执行端削掉 tick 边界跳变 —— acc 违规占比预期断崖回落、摆动机械性压小(不动奖励不动观测);
2. **缺口式平滑税**: `-w×mean_j max(0, u_j−1)²`, u_j=|Δv_j|/dt/acc_limit_j,
   w≈0.1 起步 —— 给暴力程度加边际梯度, 补"反正封顶"漏洞(每步结算, 评估口径不受污染);
3. **奖励密度**: 球在本侧台时给"拍心靠近球"连续加成(负指数), 把"去球路"做成连续梯度
   (round4 证明"别做坏事"型税只会造 quiet 盆地);
4. 发球课程/慢球档(velocity_offset)作为后续替代;
5. 观测增强(归一化/拍位显式化/link 距离)**暂缓** —— 证据指向奖励错位而非观测;
6. 仪表补全: TaskMetricsCallback 加碰撞率 + 确定性评估(判固化最干净探针)。

## 7. 关键文件与数据

- `src/v2/clock.py` hz 单一旋钮; `src/v2/gym_env.py` PPO 入口+监管; `train_ppo_supervised.py` 监管循环
- `src/v2/env.py` 软碰撞/拍面法向/奖励接线; `src/v2/rewards.py` 组件; `configs/rewards_return.yaml` 权重单一真相源
- `tools/joint_velocity_gui.py` 拍面标注+高度/朝向比对; `src/v2/replay_gui.py` 零参数回放最新权重
- 训练日志: `runs_train_ppo_round{1..4}.log`; runs 目录 `googlev1_ppo_*`(40Hz 起目录名带频率)
- 旧交接: `docs/HANDOVER_gravity_selfcollide.md`; 记忆 `v2-reproduction-plan.md`(BGS→PPO 决断)