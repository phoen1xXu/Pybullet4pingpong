# 代码结构重构方案 · REFACTOR PLAN

> 配套文档:[TRAINING_PIPELINE.md](TRAINING_PIPELINE.md)(训练迭代过程)/ `../model_lineage.png`(模型血缘图)
> 本方案针对项目: `robot-hitting/`
> 状态: **评审完成;P0 已实施**(commit `4405365`,分支 `refactor/p0`) · P1/P2 待实施,顺序建议不变
> P0 冒烟复核结论见文末 **§6 P0 收尾记录**(2026-08-18)

---

## 1. 审查过程与说明

本方案由 6 个独立代理并行精读源码产出(5 个维度审查 + 1 个综合)：

| 审查维度 | 聚焦 |
|---|---|
| 命名契约 | 类/模块/函数/变量命名质量、拼写、语义不对称、版本号渗入 |
| 模块与包结构 | src/ 内部职责分层、超大文件、单一职责违反 |
| 训练脚本家族 | 4 个 train 脚本的重复代码占比、配置漂移 |
| 依赖与引用 | 孤儿文件、硬编码路径、sys.path hack、死代码 |
| 环境领域内聚 | v3/v4 重复面、monkey-patch 约定、双物理常量 |

> **注意**:文中行号为审查快照时的位置,实施前请以 `grep` 现场核对;所有"删除"动作执行前需先确认零外部引用。

---

## 2. 核心诊断

项目真正的复杂度不在物理/RL 逻辑(约 30 文件、7000 行的小仓库),而在于**缺少三条纪律**——"一个概念一个名字、一个量单一来源、一条血缘结构化映射"。四个根因:

### 根因 1:演化方式只有"复制后修改"
v3→v4 复制出第二份环境、`PingPongServer`→`_urdf` 复制出第二份服务、4 个 train 脚本复制出四套骨架。每次分叉都悄悄漂移而一致性只靠注释和手动同步,不存在任何代码层强制机制。

**已抓到的漂移实例**:
- v4 的 obs 上界从 v3 的 `1.5` 漂成 `2.1`,docstring 却宣称"与 V3 完全一致"
- `PingPongServer_urdf` 把碰撞事件 position/velocity 存成 `tuple(f'{x:.4f}')` 字符串,基类存 float 元组——启用即崩
- train 用奖励常数 `3.5/35.0`,eval 用 `5.0/16.0`

### 根因 2:配置注入用"运行时改写类属性"
`RandomBallLauncher.TARGET_X/Y_RANGE` 等被 **9 处脚本 monkey-patch**。后果:全局副作用、同一进程容不下两套分布、**"来球落点"与"回球目标"两个概念共用 `TARGET_X_RANGE` 一个名字**、训练和评估各打一枪。

### 根因 3:血缘链不可复现
课程式 RESUME 链完全由注释和相对路径维持;`sac_stage4b_spread` 的直接父辈 `sac_stage4b_target`、`sac_stage1_ywide` **不在 git 里**;`train_sac.py` 在 RESUME 缺失时**静默从零重训**(以路径写错制造一条不可比的假 stage)。任何重构者都活在"一动就断链"的恐惧里。

### 根因 4:删除不是工作流的一部分
近 **40% 的最大文件是死代码**,其中还嵌着必崩样本(见 §3.1)。历史演进债没有回收机制。

---

## 3. 主题分组改进方案

### 3.1 死代码与必崩实现清算(消化演进债,P0 为主)

**问题**
- `robot_controller.py` 45%(~370/816 行)是零引用的轨迹执行子系统:`JointTrajectoryExecutor`/`MotionSequencePlayer`/`ScheduledTrajectoryExecutor` 三类 + 5 个 `create_*`/`calculate_fk_trajectory` 工厂,grep 确认只在文件内部自引
- 该子系统内含**必崩样本**:`JointTrajectoryExecutor.step()`(:52-65)return 后死代码 + `current_angles` 未定义 → `NameError`;`start_joint_trajectory`(:506-509)关键字参数与 `__init__`(:20)签名不匹配 → `TypeError`;:8 残留无用 `scipy splprep/splev` 导入
- `PingPongServer_urdf`(231-424)全库零引用,事件结构从 float 漂移成 str(:399-400),一旦启用会打爆 `np.array(event['position'])`
- `IntelligentBallLauncher`(427-519)零引用,未导入 SB3 的文件里调 `SAC.load`(:469) → `NameError`;`MODEL_PATH` 指向不存在的 `trained_model/far_left_right_mid_2.zip`(:435)
- `KinematicsManager` 在 `RobotController.__init__`(:196-199)无条件 `get_instance()` 建 DIRECT client,唯一消费方是死代码 → **每个训练/评估进程白付一个从不 disconnect 的物理引擎客户端**
- `ServingEnv` 全仓库零 import,`POSSIBLE_TARGETS` 14 个目标 13 个被注释,`reset` 的 `np_random.integers(0,1)` 恒等,且硬编码整套桌台常量
- `TrajectoryVisualizer`(685-818)零引用;v3 `_on_step_cb` 死钩子(:226-227/:368-369);v4 死常量 `POST_HIT_MAX_STEPS`(:78)
- 孤儿/空壳文件:`scripts/222.py`、`scripts/runs/1.py`(数字名探测草稿)、`platform/policy_agent.py`(0 字节)、`platform/widgets/` 4 个零 import 文件、`scripts/eval_visual.py`(孤儿且硬编码 stage0)

**动作**
- 删 `robot_controller.py` 全部 executor/player 类 + 工厂 + `move_with_normal_vector` + scipy 导入(816 → ~350 行);保留 `set_joint_positions`/`get_joint_states`/`_identify_parts` 等核心
- 删 `scene_setup.py` 的 `PingPongServer_urdf` 与 `IntelligentBallLauncher`;删 `RandomBallLauncher` docstring 中"兼容 IntelligentBallLauncher"的提法
- 删 `kinematics_manager.py` 与其 `get_instance()` 依赖
- `serving_env.py` → 移 `docs/archive/`,头注释写明废弃原因与替代者(`HittingEnvV3`/`RandomBallLauncher`)
- 删 `TrajectoryVisualizer`;删 v4 死常量与 v3 死钩子(v3 的 50+ 行 DIAG 打印块 285-345 一并撤出);v4 `check_mirror_symmetry`(865-903)移 `tools/diagnose_v4.py`
- 删 `scripts/222.py`、`scripts/runs/1.py`、`platform/policy_agent.py`、`platform/widgets/`、`scripts/eval_visual.py`
- **每步验证**:`grep` 零外部引用 + `python -c 'import src.robot_controller, src.scene_setup, src.trajectory_calculator, src.config'` 冒烟通过;改前打重构分支标签

### 3.2 命名契约统一:一个概念一个名字

**问题**
- **"落点目标"至少 6 种拼写且 y 符号相反**:`current_target_2d`(v3:60,y>0 对侧)、reset options `'target'`(v3:132)、wrapper `'target_2d'`(env_wrapper:42)、v4 info `'target_2d'`(:788)、发球器 `target_point_2d`(scene_setup:477/766,y<0 是机器人侧来球落点)、工具引用不存在的 `env.target_2d`(check_ready_pose.py:15)——**一处是回球目标、一处是来球落点**,跨模块接线必然写错(工具脚本已写错)
- `GoalHittingEnv` 引用 `HittingEnvV3` 中不存在的 `OPPONENT_TARGET_2D`(env_wrapper.py:30,全库仅此一处)→ 裸构造即 `AttributeError`;options 键 `'target_2d'` 与基础环境实际读的 `'target'` 不匹配 → diffusion 重标定管线整体断裂
- 核心类拼写错误 `PhysicsConstants_caculate`(config.py:33)是空子类,却在代码库传播错误拼写;`trajectory_calculator` 还 `getattr` 防御基类已定义字段(:33-34)
- `RobotController` 用 `ll/ul/jr/rp` 四字母缩写承载关节边界,且经 `_ik_solve` 泄漏到两个环境;private 的 `_calculate_orientation_from_normal` 被 v3:269/v4:274 跨模块调用
- `hitting_env_v3.py:70/142` 的 `intelligent_launcher` 实际指向 `RandomBallLauncher`;`Intelligent` vs `Random` 不构成对称对照(真实对立是 learned vs ballistic),两 Launcher 的 `TARGET_POINTS_2D` 内容还不一致(2 vs 4 点)
- 环境类名带版本号 `HittingEnvV3`/`HittingEnvV4SelfPlay` 与文件名版本双体系;`create_swing_motion_player(_v2)` 的 v2 不表达参数差异;`[V2.1 ROBUST]`/`[V4.0 NEW]` docstring 连不成版本线
- 三个 executor 的 `step()` 返回契约互不兼容(bool/status_str/pose),状态词表 `"EMPTY"`/`"WAITING_SEQUENCE"`/`"SEQUENCE_DONE"` 与自身 docstring `"WAITING/MOVING/DONE"` 不符

**动作**
- 回球目标统一为 **`return_target_2d`**(env options 键、v4 info 键、环境属性的唯一规范名);发球器参数改为 **`serve_landing_point_2d`**;action 接触点保持 `hit_point`——同步 v3/v4/scene_setup/env_wrapper/`TargetRandomizeWrapper`/`eval_target_response.py`/`check_ready_pose.py`(修掉幽灵属性)
- 修复并收编 `GoalHittingEnv`:删 `OPPONENT_TARGET_2D`,reset 改调 `base_env.reset(options={'return_target_2d': ...})` 后回读(最终去留见 §3.6)
- 删 `PhysicsConstants_caculate`;`trajectory_calculator` 直连 `PhysicsConstants`,去掉 getattr 兜底
- 关节边界改 `lower_limits/upper_limits/joint_ranges/rest_poses`;`RobotController` 提供公共 `solve_ik(target_position, target_orientation)`,`_calculate_orientation_from_normal` 去下划线公共化,两 env 删除各自 `_ik_solve` 副本统一调 controller
- v3 的 `intelligent_launcher` 改名 `self.launcher`(与 v4 一致);`RandomBallLauncher` → `BallisticBallLauncher` 并抽 `BallLauncher` 基类统一 `TARGET_POINTS_2D` 语义
- 按语义改名环境:`HittingEnvV3` → **`SingleArmHittingEnv`**、`HittingEnvV4SelfPlay` → **`DualArmRallyEnv`**;旧模块路径保留 re-export 兼容垫片(见 §3.4 血缘约束)
- 未来重建执行器时定义统一 `TrajectoryStepResult` namedtuple 与单一状态枚举(`IDLE/WAITING/MOVING/DONE`)

### 3.3 几何/物理单一真相源(消除互相矛盾的常量)

**问题**
- 台面几何 **≥5 处内联重写**:`table_bounds`(scene_setup:27-32)、`_TABLE_WIDTH`(716-717)、`serving_env`(:31-34)、v3:56、v4:100-103;**而 `config.TableConstants`(41-45)定义后被零引用**
- 网高自相矛盾:`table_bounds['z_net']=0.83625` 与 `TableConstants` 派生的 `0.9125` 相差 **7.6cm**,v4 不得不用 `_measure_net_top_z`(213-230)动态测量绕开常量;`table_bounds` 整块定义后无任何读取(死块)
- 同一套 drag+magnus 空气动力学实现两遍:`PingPongServer.update_aerodynamics` 实时读取(`scene_setup:84-141`,被 monkey-patch 时立即生效),`TrajectoryCalculator` 却在 `__init__` 快照成实例属性(`trajectory_calculator.py:28-34`,保留旧值)→ 改常量后仿真与预测器静默漂移
- 三种积分器中**欧拉 `calculate_trajectory` 占无后缀名**(默认 dt 0.01),精度最高的 RK4 才有后缀——读者默认选到最粗糙积分器;活代码只使用 rk4 包装,欧拉仅被死类 `TrajectoryVisualizer` 引用
- 唯一的预测-vs-仿真核对脚本 `validate_physics.py` 是手工一次性脚本,未接入测试/CI,还重复硬编码 `table_z=0.76` 与 bounds;4 个 train 脚本再次硬编码 `TABLE_W/TABLE_L`(train_sac.py:21-22 等)
- `trajectory_calculator.py` 混装纯数学积分器与 GUI 画线职责

**动作**
- `src/config.py` 新建 **`TableGeometry` dataclass**(length/width/height/net_height=动态测量覆写),作为 TableLoader/PingPongServer/发球器/v3/v4/4 个训练脚本的唯一消费源;删除 `table_bounds` 死块(含错值)、serving_env 与各处内联几何,训练脚本改 `from src.config import TableGeometry` 派生
- `TrajectoryCalculator` 收敛为 `src/physics/ball_trajectory.py`:只留 RK4 系列 + analyze + 距离/对齐度静态方法,删欧拉/semi-implicit 死积分器,dt 统一为模块常量,快照型常量改调用时读取(消除 monkey-patch 惯例下的漂移)
- `validate_physics.py` 固化为 pytest 回归测试(`src/tests/test_physics_parity.py`),env 构造时打印一次物理一致性残差,纳入 CI

### 3.4 env 层解耦与基类抽取(消灭 v3/v4 复制演化)

**问题**
- `HittingEnvV4SelfPlay`(906 行)不继承 v3(456 行)而是**副本演进**:`_execute_joint_interp`/`_generate_observation`/`_find_contact_step`/`_ik_solve`/obs/动作空间逐行雷同(difflib 实测 `_find_contact_step` 相同度 95%),且已实际分叉——clip 距离 0.20 vs 0.12、reward 分支 `hit_but_no_land` 0 分 vs `-R_HIT_BUT_FAIL`
- 观察空间宣称"与 V3 完全一致"但 `obs_high[2]` 已是 2.1(v4:151)vs 1.5(v3:87),v3 不裁剪(v4:776 才 clip)→ v3→v4 复用同一 VecNormalize 热启动时静默破坏迁移信任
- 场景搭建(v3:66-107 / v4:124-189 重叠 33%)与 IK 求解(v3:201-212 / v4:505-516 相同 58%)各复制一份,IK 绕过控制器公共接口直接调 private 方法与缩写字段
- **`v4.reset` 完全忽略 options**(:352-395),而 `eval_target_response.py:70` 与 `TargetRandomizeWrapper` 依赖"指定 target 评估"契约 → 对 v4 永远改不了目标
- 镜像变换在模块函数 `mirror_pos/mirror_vec`(v4:51-58)与类方法 `_world_to_local/_local_to_world` 两处重复;906 行单类还内嵌 `check_mirror_symmetry` 调试器与大量 verbose 分支
- **全部 `[PATCH 1..7]` 只落在 v4**,v3 永久停在 PATCH 0——两个环境的 bugfix 进度不可比对,任何 swing/奖励改动需同步两份

**动作**
- 新建 `src/envs/hitting_env_base.py` 承载公共骨架:`setup_scene`、`_find_contact_step`、三相 `_execute_joint_interp` 模板方法(active_agent 归属与 clip 距离提为可覆写类常量,消除 0.20/0.12 分叉)、`build_obs_7d`、裁决钩子(v3=仿真空转、v4=预测交接,作为可注入策略)
- v3 → `SingleArmHittingEnv(HittingEnvBase)`、v4 → `DualArmRallyEnv(HittingEnvBase)`,只覆写 `_observe_post_hit`/`_generate_observation`/`_calculate_reward`/`mirror` 四钩子;`OBS_LOW/HIGH` 单一常量(以 v4 的 2.1 为准——归一化统计量固化在各 `vec_normalize.pkl`,改动只影响未来新训的归一化起点)
- **v4.reset 补读 `options['return_target_2d']`**:仅未提供时才随机采样,对齐 v3 契约,并加断言式测试
- `mirror_pos/mirror_vec/_world_to_local/_local_to_world` 收敛为单一 `MirrorTransform`;`_calculate_orientation_from_normal` 提升为 `RobotController` 公共方法
- `check_mirror_symmetry` 移 `tools/diagnose_v4.py`;v3 的 DIAG 打印块撤出热路径;v4 verbose 分支同样抽走
- **【血缘硬约束】**:被 `vec_normalize.pkl` 反序列化引用的类按 `module+名称` 解析——`src/hitting_env_v3.py` 与 `src/hitting_env_v4_selfplay.py` **必须保留为一行垫片**(`from src.envs... import SingleArmHittingEnv as HittingEnvV3`),保证 pickle 的 `__module__` 路径可解析;**验收 = `pickle.load(runs/sac_stage4b_spread/vec_normalize.pkl)` 通过**

### 3.5 训练血缘链与配置注入框架化

**问题**
- 4 个 train 脚本 ~35-45% 为复制骨架:`OutcomeLogger` 三份逐字复制 + stage4 fork 成 `RallyLogger`;outcome 词表 4 处重复且 `hit_but_no_land` 只存在于 stage4
- **RESUME 语义不一致且 train/eval 奖励 patch 值不同**:`train_sac.py` 在 RESUME_FROM 缺失时静默退化全新 SAC(:113 else 分支)→ 从零训出不可比的假 stage;train 用 `3.5/35.0` 而 eval 用 `5.0/16.0`
- 配置注入的 monkey-patch 通道:`RandomBallLauncher.TARGET_*` 被 9 处脚本 patch,`train_stage4:120-123` 同一段代码里 `TARGET_X_RANGE` 指两个不同概念
- **血缘链不可复现**:`git ls-files runs/` 只跟踪 4 目录,当前最强模型的直接父辈 `sac_stage4b_target`、`sac_stage1_ywide` 都是未入库的手工 run,`fresh clone` 后 stage2a/stage4b 链直接断
- stage 身份自相矛盾:`train_stage4_selfplay.py` 文件头自称 `_fixed`、docstring 说 Stage 4A、RESUME 是 4B target、RUN_NAME 是 4B spread、日志前缀 `[stage4]/[stage4b]` 混用;`eval_generalization` 标题"Stage 1"却指向 stage2a 权重
- 路径锚点脆弱:RESUME 用相对 cwd 的 `runs/` 字面量,sys.path 却用脚本绝对路径,GUI/演示仍硬编码 6 阶段前的 stage0 模型
- 继续训练语义靠注释传话:`reset_num_timesteps` 三选一不同、`RESUME_REPLAY_BUF` 指向从未保存的文件、链式契约只存在于人脑

**动作**
- 新建 `src/training/sb3_training.py`:`OUTCOME_KEYS`/`OUTCOME_KEYS_V4` 常量、`OutcomeStatsMixin` + `OutcomeLogger`/`RallyLogger` 合一、`make_vec_env`、`setup_vecnormalize`、**`resume_sac_with_overrides`(统一硬失败:RESUME 存在必加载,缺失且未显式 `FRESH_START=True` 抛错)**、`build_callbacks`、`run_dir()`、`save_run_artifacts`;train_*.py 瘦身为 ≤70 行薄启动器
- 新增 `src/training/launch_config.py`:`LaunchConfig`/`RewardConfig` dataclass,经 env 构造参数注入,废除 `RandomBallLauncher.TARGET_*` 类属性 patch 通道(9 处调用点同步改)
- 每次训练写 `run_manifest.json`(RUN_NAME/脚本路径/git SHA/CONFIG/RESUME 源/父 run 校验结果),启动时打印血缘链;RESUME 按阶段标签引用(`resume_from=sac_stage2a_wide`)
- **修复血缘断点**:补 `train_sac_stage4a.py` 入库(产生 `sac_stage4b_target` 的脚本)或在 TRAINING_PIPELINE.md 记录其临时训练命令与超参;把未入库的 `sac_stage1_ywide`/`sac_stage4b_target` 权重纳入备份机制
- 固定课程规范名 `Stage 1/2a/2b/3/4A/4B`;改文件头真路径、docstring、日志前缀统一;删 `_fixed`/`_short_focus` 临时后缀;runs/ 旧别名标注 legacy;eval/平台默认模型统一提升到 `sac_stage4b_spread`(或 `LATEST_RUN` 常量),`SimRunner` 加 `--model/--vecnorm` CLI
- `reset_num_timesteps/learning_starts/save_replay_buffer/reuse_replay_buffer` 提为配置 dataclass 显式字段;`RESUME_REPLAY_BUF` 缺文件打警告继续而非靠注释
- **验证**:fresh-clone 演练——逐脚本 import + eval(4b 权重)与重构前一致 + 短训 20k steps 从 stage3 RESUME 跑通;各子步骤独立 commit 可回退

### 3.6 diffusion 平行线收编或下线

**问题**
- `src/diffusion/env_wrapper.py` 的 `GoalHittingEnv` **必崩**:读取不存在的 `base.OPPONENT_TARGET_2D`(:30)→ `test_goal_env.py:28-29` 裸构造即 AttributeError;且主链(cat `/train_diffusion.py:75`、`eval_diffusion.py:41`)直接使用 `HittingEnvV3`,wrapper **从未接入训练**,是断层死代码
- diffusion 路径 cwd 敏感且互相不一致:`train_diffusion.py` 只对 data_path 用 `_resolve`,`output_dir` 是裸 `'runs/...'`(:115-117),从 scripts/ 跑实际落 scripts/runs/;`eval_diffusion.py:17` 的默认 ckpt `diffusion_final.pt` 实际不存在(只训到 ep100/200/300)
- `collect_expert_data.py` 用 stage0 模型采 12000 球作专家数据,与 RL 主链 97.7% 相显著脱节;`eval_visual.py` 孤儿且同样硬编码 stage0

**动作**
- **决策优先**:若 diffusion 未重启 → 删 `env_wrapper.py` 与 `test_goal_env.py`,在 TRAINING_PIPELINE.md 标注废弃原因与替代线;若重启 → 修 wrapper 读 env 真实 `return_target_2d`,统一 reset options 键后收编为 diffusion 标准 env factory
- 统一路径锚点:`output_dir`/`ckpt_path` 全改经共享 `_resolve`,`scripts/runs/` 旧产物迁顶层 `runs/`,eval 默认 ckpt 改为实际存在的 `diffusion_ep300.pt` 或补训至 final
- `collect_expert_data` 数据源升级决策(v3 接口选 `sac_stage3_target_random` 并注明理由,或适配 v4 9D 升 `sac_stage4b_spread`);删 `eval_visual.py`
- **验证**:仓库根 `python -m scripts.eval_diffusion` 跑通(不再 FileNotFoundError);重采一次对比落点分布

### 3.7 仓库卫生、注释考古与入口规范

**问题**
- 代码库并存 ≥6 套临时注释标签:`[改]`/`[FIX]`/`[CRITICAL FIX]`/`[MODIFIED]`/`[REFACTORED]`、版本标签 `[V1.0]~[V7.1]`(V5/V6/V7.1 无对应发布)、修复清单 `[PATCH 1-7]`、`[DIAG-fix1]`、`【新增】`——是拷贝历史的化石,无法检索排序
- 文件头残留旧路径:`train_stage4_selfplay.py:1` 自称 `scripts/train_stage4_selfplay_fixed.py`(实际在仓库根)、`eval_stage4_selfplay.py:4` 引导去找不存在的文件;stage4.py 重复 print 与残留占位符
- 16 个入口脚本各自重复 `sys.path.insert` 样板(裸/守卫/变量 3 种写法),掩盖真正的 cwd 依赖
- `TRAINING_PIPELINE.md:31` 只记录 5 类 outcome,与代码 6/7 键词表不一致

**动作**
- 清理考古式标签(动机回归 git 提交信息);确需保留统一为可 grep 的 `#CHANGE-<id>` 格式并配脚本索引
- 修正文件头残留(真实路径、删重复 print 与占位符)
- 新建 `src/paths.py`(ROOT + `resolve(*rel)`),4 处 `PROJECT_ROOT` 推导与 2 处 `_resolve` 改为 import 复用;确立仓库根 `python -m <module>` 入口惯例,分批评删 16 处 `sys.path.insert`
- 写 **`NOMENCLATURE.md`**(记录 `return_target_2d`/`serve_landing_point_2d`/`hit_point`/`TableGeometry`/`lower_limits` 等规范名防再漂移);`TRAINING_PIPELINE.md` 的 outcome 词表与代码单一来源同步

---

## 4. 实施路线图

### P0 — 止血(低风险高收益;删死的/修必崩/对齐事实,完全不动已保存模型与 RESUME 路径)

1. **清杀必崩死代码**(全部零引用):`robot_controller.py` 删三类 executor + 工厂 + scipy import(816→~350 行);`scene_setup.py` 删 `PingPongServer_urdf` 与 `IntelligentBallLauncher`;`trajectory_calculator.py` 删 `TrajectoryVisualizer`;删 `kinematics_manager.py` 及其 `get_instance()` 依赖(修复 per-process DIRECT client 泄漏)。验证:grep 零外部引用 + import 冒烟 + 改前打重构分支标签,`git log -S` 可回溯
2. **孤儿与杂物**:`serving_env.py` 移 `docs/archive/`;删 `222.py`/`1.py`/`policy_agent.py`(0 字节)/`platform/widgets/`/`eval_visual.py`;v4 删死常量、v3 撤 DIAG 块、v4 `check_mirror_symmetry` 移 tools。验证:import 冒烟 + 重跑 eval_stage4_selfplay 与删除前一致
3. **修复 train/eval 奖励与目标区间实质错位**(不改模型,只把评估对齐训练现实):`eval_stage4_selfplay.py:31-32` 覆盖值改训练实际 `3.5/35.0`、`TARGET_Y_RANGE=(0.45,1.05)`,删"必须手动同步"注释;`check_ready_pose.py` 幽灵属性修复。验证:重跑记录 outcome 表
4. **GUI/演示默认权重提升**:`run_platform.py:11-13` 与 `gui/sim_runner.py:100-102` 的 stage0 → **`sac_stage2a_wide`**。注意:全程最强 `sac_stage4b_spread` 是双臂自对弈 v4 环境产物,与单臂 v3 演示环境的 obs/动作空间不兼容,**无法在单臂 demo 加载**;故选单臂链最强 `sac_stage2a_wide`(83%)为准;`SimRunner` 加 `--model/--vecnorm` CLI。验证:启动 run_platform / `python gui/sim_runner.py` 确认加载 2a_wide 权重（另注:冒烟期发现 `platform/` 顶层包名与标准库 `platform` 冲突导致 GUI 入口不可运行,已改名 `gui/`,见 §6.1）
5. **关闭静默失败模式**:`train_sac.py` 的 `else: model = SAC()` 静默回退改硬失败(缺失且未显式 `FRESH_START=True` 抛 FileNotFoundError)。验证:伪造路径触发报错;正常 RESUME 短训 5 分钟热启动可用
6. **diffusion 止血**:`train_diffusion.py` output_dir 经 `_resolve` 锚根;`eval_diffusion.py` ckpt 默认改 `diffusion_ep300.pt`;`scripts/runs/` 产物迁 `runs/`。验证:`python -m scripts.eval_diffusion` 跑通

### P1 — 结构重组(核心工作;每子步骤独立 commit、逐项以 eval 结果与原模型一致性验收,勿断 RESUME 链)

1. **命名契约统一**(机械改名,不做行为变更):回球目标 `return_target_2d`/发球落点 `serve_landing_point_2d`/接触点 `hit_point`;删 `PhysicsConstants_caculate` + getattr 兜底;`ll/ul/jr/rp` → 全名 + 公共 `solve_ik`;`intelligent_launcher` → `launcher`;`RandomBallLauncher` → `BallisticBallLauncher`。验证:每子步 import 冒烟 + eval(4b)outcome 表与改名前 diff ≤1%,全部可 revert
2. **env 基类抽取**(血缘最敏感):新建 `src/envs/hitting_env_base.py`;v3/v4 只覆写 4 钩子;`OBS_LOW/HIGH` 单一常量;v4.reset 补读 options;镜像收敛 `MirrorTransform`。**硬约束**:`hitting_env_v3.py`/`hitting_env_v4_selfplay.py` 留 pickle 兼容垫片。验证(硬性):`pickle.load(runs/sac_stage4b_spread/vec_normalize.pkl)` + SAC zip 通过;同 seed eval 200 集 a±1%;短训 20k steps 从 stage3 RESUME 跑通
3. **训练骨架共享抽取**(纯搬移不改语义):`sb3_training.py` + `launch_config.py` dataclass;废除 TARGET_* monkey-patch 通道(9 处调用点同步);train_*.py → 薄启动器;写 `run_manifest.json`。验证:fresh-clone 演练逐脚本 import + eval 一致 + stage2a→3 短训链
4. **血缘链完整性与 stage 命名收敛**:补 `train_sac_stage4a.py` 入库(或文档记录临时命令与超参)、补齐 `sac_stage1_ywide`/`sac_stage4b_target` 权重备份;修正文件头/docstring/日志前缀;`eval_target_response` 默认模型提升 4b;runs/ 旧别名标 legacy。验证:grep 全库 stage 名收敛规范集合
5. **几何/物理单一真相源**:`TableGeometry` dataclass + 删 `table_bounds` 死表与内联几何;`trajectory_calculator` 收敛 `src/physics/ball_trajectory.py`;physics parity 固化为 pytest。验证:pytest 全绿 + 短训无异常
6. **scene_setup.py 拆包**(纯搬移,可延后):`src/scene/{table_loader,robot_loader,ball_server}.py` + `src/serve/launcher.py`,原文件保留 re-export 兼容层。验证:import 冒烟 + eval 一致

### P2 — 框架化与长期(防护措施,可并行)

1. **统一入口与路径规范**:`src/paths.py` 落地后回收 16 处 `sys.path.insert`,确立 `python -m` 惯例
2. **配置驱动链式管线**:全阶段 CONFIG 收敛 `train/configs.py` dataclass;新建 `chained_runner.py`(或 Makefile)串 stage1→2a→3→4A→4B→eval;eval 三脚本共享 `load_model_and_env` + `ResultReporter`,默认模型统一 `LATEST_RUN`
3. **platform 补全**:实现 `policy_agent.py` 的 Agent 接口并接入 main_window(或确认不接后删除);默认模型从 `LATEST_RUN` 读取并支持多模型切换
4. **diffusion 最终决策**:下线则归档 wrapper;上线则收编为标准 env factory;`collect_expert_data` 数据源升级决策
5. **测试与护栏基建**:`src/tests/` 最小 pytest 套件——import smoke、physics parity、reset(options) 契约断言、**pickle 血缘回归(pickle.load 全部 vec_normalize.pkl + SAC zip)**;把"删代码"固化为 grep + git 流程
6. **注释考古清理与命名词典**:删版本/修复标签注释(确需保留用 `#CHANGE-<id>`);写 `NOMENCLATURE.md`;`TRAINING_PIPELINE.md` 词表单一来源同步

---

## 5. 实施纪律(所有阶段通用)

1. **血缘红线**:任何模块移动/类改名不得破坏 `vec_normalize.pkl` 的反序列化(约定:旧路径留一行垫片);每阶段用 `pickle.load` + `SAC.load` 冒烟验证
2. **行为指纹**:每步重构后用同一 eval 脚本、同 seed 复测命中率/outcome 分布,与重构前 diff ≤1% 才算通过
3. **小步提交**:每个子步骤独立 commit,信息可 `git revert`;涉及删除的重构先打分支标签再动手
4. **删除前证明**:任何删除动作执行前 `grep` 全库证明零引用,并保留在 git 历史中可 `log -S` 追溯
5. **行号以现场为准**:本方案行号为审查快照,实施时先 `grep -n` 复核

---

## 6. P0 收尾记录 · 冒烟复核(2026-08-18)

### 6.1 环境重建(运行级冒烟的前提)

原 `.venv` 基解释器 Python 3.13 已被卸载且**从未装入任何依赖**(仅 pip),本机从未存在可用全量环境;训练权重为外部产出后拷入。已重建:

- 新建 `.venv311`(Python 3.11.9,`py -3.11 -m venv`),写入 [requirements.txt](requirements.txt)
- 关键版本决策:`stable-baselines3==2.3.2`(代码用 `reset_num_timesteps=`,2.4.0 起移除)、`gymnasium==0.29.1`、**`numpy>=2.0`**(各 `vec_normalize.pkl`/SAC zip 内含 numpy 2.x 格式 RNG,实测 1.26.4 反序列化报 `PCG64 is not a known BitGenerator module`)、`torch 2.13.0+cpu`
- **pybullet 3.2.x 官方不再发布 Windows wheel**(仅 manylinux + sdist),Windows 必须源码编译(pip 会自动用 MSVC Build Tools);`pybullet_data` 非独立 PyPI 项目,由 pybullet 包内置提供

### 6.2 冒烟结果(全部通过)

| 项 | 结论 |
|---|---|
| py_compile(系统 3.11)全库 33 文件 | 通过 |
| src + gui + 14 个 train/eval/scripts/tools 模块 import | 通过 |
| `eval_stage4_selfplay`(4b,10 集,无渲染) | 每拍命中 97.4%(A 96.1%/B 98.6%),rally avg 14.7 → 与文档 97.7%/≈12 同量级 |
| `gui.sim_runner` CLI(sac_stage2a_wide,20 集) | success 95%,outcome `hit_and_land_opponent 0.95 / missed 0.05`,落地 err 0.25m |
| `train_sac` RESUME 缺失 | 正确抛 `FileNotFoundError`(未静默从零),报错文案与预期一致 |
| `python -m scripts.eval_diffusion` | 跑通,落对方台率 80.5%,落地误差中位 0.165m,无 FileNotFoundError |

### 6.3 冒烟抓到的真实问题(已顺手修复)

1. **`platform/` 顶层包名与标准库 `platform` 冲突 → 已改名 `gui/`**:缺 `__init__.py` 时 `platform` 永远解析到标准库模块(`run_platform.py` 的 `from platform.sim_runner import ...` 根本无法运行,自初始提交即坏);补 `__init__.py` 后 torch 内部的 `platform.machine()` 又反过来被本地包抢占报 AttributeError。双向必崩,只能改名。`git mv platform gui` + 更新 `run_platform.py`(仅此一处引用)+ 三处文件头注释。
2. **numpy 版本错配导致模型产物反序列化失败**:见 §6.1,已将 requirements 锁定 `numpy>=2.0`。

### 6.4 遗留观察(非阻塞)

- `scripts/eval_diffusion.py` 的「Miss 分区」统计块因缩进位于每次挥拍循环内,每次 miss 都重复整块打印(29 次),最终统计数值正确,仅打印冗余;建议后续 P1/P2 顺手修复
- 中文输出在控制台呈现为乱码(GBK 终端 vs UTF-8),仅显示问题无碍逻辑
- 旧 `.venv`(3.13 空壳)待确认后可删除回收空间
- **Stage 0 产生脚本缺失**(TRAINING_PIPELINE §8 余弦实证 2026-08-18 确认全仓库同根,
  根节点 `sac_20260709_212941` 的产生脚本不在 git)——如需"根到根"复现需补 `train_sac_stage0.py`,暂缓非阻塞

---

## 7. 实施进度跟踪(2026-08-18 起)

| 步骤 | 状态 | 提交 |
|---|---|---|
| P1.0 正式基线 | ✅ | `89aaabf` |
| P1.1 命名契约统一(1a/1b/1c) | ✅ | `c7f3c63` |
| P1.5a 几何单一真相源 TableGeometry | ✅ | `736ea92` |
| P1.5b 轨迹计算器收敛 + physics parity pytest | ✅ | `bc0f058` |
| P1.3a LaunchConfig 废除 monkey-patch | ✅ | `7de5e60` |
| P1.3b sb3_training.py + 薄启动器 | ✅ | 步骤1 `ae9f6b9`, 步骤2 `dfde771` |
| P1.4 血缘链完整性 + stage 命名收敛 | ✅ | (本提交) |
| P1.3b sb3_training.py + 薄启动器 | ⬜ | |
| P1.2 env 基类抽取 | ⬜ 推迟(改 env 行为前再做) | |
| P1.4 血缘链完整性 + stage 命名收敛 | ⬜ | |
| P1.6 scene_setup 拆包 | ⬜ 可延后(纯搬移) | |

> 偏差注记: trajectory_calculator **未迁移** `src/physics/ball_trajectory.py`(纯搬移,零功能收益且引入 import 链变更,遵循"可延后"条款);死积分器(欧拉/semi-implicit)已删除。P1.2 环境类改名随基类抽取一并处理(避免双次churn)。