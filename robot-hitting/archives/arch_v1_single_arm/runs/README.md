# runs/ 模型血缘地图

> 权重按演示/评估依赖的 final_model.zip + vec_normalize.pkl 入库(.gitignore 忽略其余产物);
> 完整血缘图见仓库根 `model_lineage.png`。stage 规范名见 REFACTOR_PLAN §3.5。

## 单臂链 (v3, HittingEnvV3)

```
sac_20260709_212941              ← Stage 0 预训(入职前的基线)
    └─ sac_stage1_ywide        ← Stage 1: Y 扩到 (-1.04,-0.77), 35k 步
          └─ sac_stage2a_wide ← Stage 2a: 扩到 D/E 评估区间, 83%, ★单臂链最强(v3 演示默认)
                └─ sac_stage3_target_random ← Stage 3: 回球目标随机化 y>0, 80k 步
                └─ sac_stage3.5_short_focus ← legacy: 3.5 临时中间 run, 未进入主链
```

## 双臂自对弈链 (v4, HittingEnvV4SelfPlay) ★当前主线

```
sac_stage4_selfplay      ← Stage 4 前身: 修复 VecNormalize 继承, 75.3%
    └─ sac_stage4b_target ← Stage 4A: target 化, 150k 步, 84.7%, rally 5.2
          └─ sac_stage4b_spread ★ 当前最强: 97.7%, rally≈12(评估默认)
```

`stage4_selfplay_20260730_193930` 为早期自对弈分支(500k 步,**已放弃**)。
> 血缘实证(2026-08-18 余弦判别): v4 主线(s4→4a→4b)与 proto 分支**都从 v3 链 fork,
> 父节点 ≈ Stage 3**(s4↔s3=0.82, s4↔proto=0.46); 全仓库模型同宗, 根 = Stage 0。
> 详见 TRAINING_PIPELINE §8。

## diffusion 线 (v3 demo 数据)

```
runs/diffusion_v1             ← legacy: 旧扩散产物
runs/diffusion_v2_relabeled   ← 现行: relabel 后专家数据(ep300 为 eval 默认 ckpt)
```

## 入库口径

- 每个 node 入库 `final_model.zip`(≈3.2MB)+ `vec_normalize.pkl`;replay_buffer/ckpts/TB 事件不入库
- 血缘断点(曾不在 git): `sac_stage1_ywide`、`sac_stage4_selfplay`、`sac_stage4b_target`
  已补入库(commit `P1.4`);4A 复现脚本 = `train_sac_stage4a.py`
- **fresh-clone 可重训完整主链**: stage0 → 1 → 2a → 3 / →(v4)- 4A → 4B