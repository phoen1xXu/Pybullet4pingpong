# ABB 控制器层保真度改进清单

- 状态: **清单全绿**(2026-08-30): 三模式 + 并行 URDF + 梯形调度 + 摩擦阻尼注入 + 重复定位散布 + 路径精度滞后 + 路径平滑 + 奇异规避全部落地, 全套 37 项测试通过(pytest 实收; 早前记录的"74 项"为误记)
- 关键结论: 腕部 5/2.9 N·m 力钳的落地形态 = **规划层加速度限制**(电机饱和在 pybullet 位置环/速度环下均不可行, 静态力钳仍真实生效); 并行 URDF 必须 flags=URDF_USE_INERTIA_FROM_FILE 加载
- 范围: 控制器层与参数体系, 不动训练层面; 主线 `RobotController`/env 一字未改
- 依据: `E:\2506\PDFs\ABB\3HAC064993 PS IRB 1100-en.pdf`(产品规格, 权威)、`IRB-1100-Presentation_Rev.B`、`IRB1100_datasheet.pdf`
- 结论基线: 仿真臂 = ABB IRB 1100 4/0.475 型号; URDF 六轴限位/最大轴速与文档逐项精确一致(2026-08-30 核对)

## 0. 定位(2026-08-30 重定)

**交付物是一套独立封装的新版控制接口**, 供后续调整/改写训练环境时直接接入; 不是对现有 env/RobotController 打补丁。接口特性:

- 自包含: 关节识别、逐轴位置环驱动、轴速感知插值调度全部内置, 不 import 任何 env 模块
- 双 profile 并存: `legacy` 与主线写死驱动参数逐比特一致; `abb_fidelity_v1` 走 ABB 规格
- 主线零改动: `RobotController`/三套 env/`hitting_env_base` 均未触碰(删除了早先的 profile 透传试验性改动)
- 测试全在独立小世界: 不依赖 env, 见 `src/tests/test_fidelity_controller.py`

接入示意(未来 env 改写时):

```python
ctrl = FidelitySwingController(robot_id, cid, profile="abb_fidelity_v1")
plan = ctrl.plan_three_phase(q_current, q_pre, q_hit, q_post,
                             approach_steps=80, half_swing_steps=17)
for i in range(plan.steps):
    ctrl.set_joint_positions(plan.targets[i])
    ...  # env 自己的物理步与裁决(球/碰撞监视归 env)
```

## 1. 接口能力(三模式齐全, 均已落地)

`src/fidelity_controller.py` — `FidelitySwingController`, 8 自由度(2 滑轨 + 6 臂):

| 能力 | 方法 | 说明 |
|---|---|---|
| 关节状态读取 | `get_joint_states()` | (位置, 速度), 顺序 = `joint_names` |
| **位置控制模式** | `set_joint_positions(q)` | 逐关节 `setJointMotorControl2`, kp/kd/force/maxVelocity 自 profile |
| **速度控制模式** | `set_joint_velocities(qd)` | 逐轴 VELOCITY_CONTROL, 目标速度钳到轴速上限, force 自 profile |
| **逆向 IK 模式** | `solve_ik(tcp_pos, tcp_orn)` | TCP(红胶皮)位姿 → 8 关节角(限位内), 结果接任意模式执行 |
| **奇异检测** | `singularity_margin(q)` / `is_singular(q, thr)` | 腕部奇异距离 = min(\|joint6\|, π−\|joint6\|), 默认 10° 阈值; 供 IK 解后的规避判断 |
| 轴速可行步数 | `feasible_steps(q0, q1, v0, v1)` | 梯形(轴速+轴加速度)口径, 无钳 profile 返回 None |
| 梯形插值调度 | `plan_linear(q0, q1, n, v_start, v_end)` | 梯形速度剖面(accel-hold-decel), 时长不足自动拉长(`exceeded_requested`) |
| 挥拍两段拼接 | `plan_swing(q_pre, q_hit, q_post, half_steps)` | swing 末速自动衔接 follow 首速(速度连续) |
| 完整挥拍规划 | `plan_three_phase(cur, pre, hit, post, ap, half)` | approach(静止起止)+swing+follow 一键 |
| **拐角平滑** | `smooth_trajectory(targets)` / `corner_smooth_s` | 梯形换挡加速度阶跃斜坡化(jerk 削减, 端点保持, 超速自动拉长用时代价); 整条统一平滑覆盖拼接点 |
| **重复定位散布** | `repeat_accuracy_tcp_m` | 位置模式目标噪声: 手册 0.01 mm 按 TCP 杠杆换算各轴 σ, 与运动状态无关(静止同样散布), 每步独立采样 |
| **路径精度滞后** | `path_accuracy_tcp_m` | 位置模式跟踪滞后: 目标沿运动反方向偏移 指令速度·τ, τ=1.03 mm/(轴速·杠杆), 全速下 TCP 偏差≈手册 1.03 mm; 静止时为零 |

`src/physics_profiles.py` — `JointDriveProfile` dataclass + 注册表: `legacy`(全等主线写死值) / `abb_fidelity_v1`(轴速 = ABB 表 [460, 380, 280, 560, 420, 750]°/s ↔ URDF 字段; 滑轨 2/4 m/s; 轴加速 = TCP 144 m/s² 杠杆派生保守值 111.5/128.5/135.5/208/337.5/433 rad/s², 滑轨 72; 重复定位精度 0.01 mm; 拐角平滑 20 ms 工程值).

## 2. 已验证行为(测试证据)

### 2.1 插值调度 = 目标侧钳制, 主轴执行侧完全贴合

任意大步阶下, 计划轨迹每步目标速度 ≤ 各轴限速(数学断言, 20 组随机)。物理执行挥拍(先 approach 80 步到位): **各轴实际峰值转速 ≤ ABB 上限 ×1.05** —— 主轴与腕部都成立(默认 profile 腕部力为名义值)。

注意: 插值调度要求调用方先 approach/settle 到位再发大步阶(与主线 env 流程一致); 从零位姿瞬时发大步阶会以巨大位置误差喂给 PD, 属人为放大, 不在语义内。

### 2.2 legacy 分支逐比特不变

`legacy` profile 与主线 `setJointMotorControlArray` 写死参数(kp/kd/force)全等; 插值不缩放; 物理对照实验证明同场景下 legacy 轴速可远超 ABB 上限(~2 倍以上), 而 fidelity 受钳。

## 3. 边界结论(2026-08-30 完整证据链)

### 3.1 腕部极限环根因 = URDF 惯量标定错误(已定位, 已有修复验证)

曾把 ABB 轴4/5=5.0、轴6=2.9 N·m 放进位置环后腕部失控(bang-bang 极限环, 实测恒 ~4900-5200°/s)。逐层排除后因果链闭环:

1. **腕链有效惯量过小**: 恒定 0.1 N·m 沿 joint6 轴施加, 40 步(0.167 s)内即被加速到 pybullet 速度上限 100 rad/s → 实测有效 I ≈ 3e-5 kg·m²; 而该轴要转动的拍子(0.2 kg, 半径 ~0.1 m)物理惯量至少 ~0.001 kg·m², **差约 30 倍**。URDF 给出的腕链惯性张量(link6/ee_link ~0.0001-0.0005)本身远低于实物, 且 ee_link 惯性张量触发 `Bad inertia tensor ... setting inertia to zero`(importer 清零)。
2. 5 N·m 对如此小的惯量是"超强": α = 5/3e-5 ≈ 1.6e5 rad/s² → 单物理步(1/240 s)Δv ≈ 667 rad/s, 位置环误差符号每步翻转 → 饱和力满幅交替 → 极限环。贪增益扫描/(kp, kd) 全部无效、VELOCITY_CONTROL/阻尼注入无效, 均被此覆盖。
3. **修复验证**: 运行时把腕链惯量提高到 0.002 kg·m²(changeDynamics 注入, 与拍子几何相符), 同样 5 N·m + maxVelocity 560°/s 的位置环: 刹停收敛到 0°/s, 阶跃(0.5 rad)峰值仅 63°/s、147 步到位 —— 力矩钳与轴速钳全部真实生效。
4. **结论**: 控制器参数无错; 腕部力钳落地的前置 = 并行 URDF 惯性/质量标定(见 §4 P2-2)。此前的"maxVelocity 需求侧突破""腕部 5730°/s"等旧结论回归本根因, 主轴(惯量正常、力充足)行为一直正确。

### 3.2 规划层加速度限制(P3-1, TCP 144 m/s² 落地)

- **TCP 144 派生轴加速度**: 杠杆静态 r_j(q=0 姿态到拍心: 0.644/0.560/0.531/0.346/0.213/0.166 m) → α_j=144/r_j 单轴口径; **多轴同挥时 TCP 切向分量叠加实测超限(188 m/s²)→ 系数 2 保守化**(111.5/128.5/135.5/208/337.5/433 rad/s²), 双轴同挥 FK 校验通过(≤144×1.15, 滑轨 72 m/s²)。
- **梯形剖面实现坑**(均已修并测试): (a) 三角剖面最短时长公式含 v0≠0 时用积分式 (2vpk−v0−v1)/amax, 错误线性化会低估时长致公共 T 过短 → 判别式<0 → fallback 线性 → 首帧速度跳变放大到 TCP; (b) N=ceil(T/dt) 末帧晚于剖面到达点 → 位置过冲 → _ab_pos 减速段末端 clamp 到总位移; (c) 零位移轴线输出静态目标(否则梯形退化 vpk→0); (d) 段间速度衔接: follow 段 v_start=swing 末速; (e) FK 校验必须 computeForwardKinematics=1(pybullet 默认返回缓存姿态, 曾产生 640 m/s² 伪尖峰)。
- **legacy 语义不变**: max_accel=None → 原线性插值 + 轴速拉长(测试锁定)。

### 3.3 pybullet 3.2.7(Windows)底层事实

- **URDF `<dynamics damping/friction>` 不被读取**: 极简与同构写法均验证 getDynamicsInfo damping=0(关节摩擦需运行时/驱动侧实现)。
- **惯性张量解析敏感**: 极小张量或缺失 rpy 的 origin 可能触发 importer 清零(`Bad inertia tensor` / `No inertial data` 警告); 三角不等式不过也报 bad(handle 平移项只加 izz 曾触发)。
- **`VELOCITY_CONTROL` 的 `force=0` 语义 = 不限力**(非关 motor), 轻惯量下会向目标速度强力追逐, 探测脚本易被污染。
- 主轴(link2-5 惯量正常 + force 充足)验证: 位置环 + 插值调度后执行侧峰值 ≤ ABB 上限 ×1.05, 结论不受腕部问题影响。

### 3.4 重复定位散布 / 路径精度滞后 / 路径平滑(边际保真项, 2026-08-30)

三个"更真不打折"的边际项, 各自独立 profile 字段, 默认开、置 None 即关, legacy 完全不受影响:

**重复定位散布 0.01 mm**(手册 §1.8.4 前精度表, `repeat_accuracy_tcp_m=1e-5`): 以位置模式**目标侧噪声**建模"同一指令到达位置的散布"——与运动状态无关, 静止时同样存在(这正是散布语义)。σ_j = 0.01 mm / r_j, 杠杆表与 amax 推导同源(joint2..joint7: 0.644/0.560/0.531/0.346/0.213/0.166 m; 滑轨直线运动直接取 0.01 mm)。每步独立采样, 固定 `noise_seed` 可复现。量级对行为无扰动: 腕部 σ ≈ 5e-5 rad, 相对阶跃 0.5 rad 与收敛残差 1e-2 小三个量级, 全回归通过。

**路径精度 1.03 mm**(ISO 9283 类, `path_accuracy_tcp_m=1.03e-3`): 动态跟踪误差以**一阶跟踪滞后模型**落地 —— 位置模式下目标沿运动反方向偏移 指令速度·τ_j, τ_j = 1.03 mm/(轴速_j·杠杆_j)(滑轨直接除轴速), 使**全速时每轴 TCP 偏差峰值为手册值**; 指令静止时滞后趋零(与散布分量正交, 一静一动两个误差源分开建模)。方向性恒为滞后(运动反侧), 是真实伺服跟踪误差的稳态主导项, 动态瞬态分量忽略(工程口径)。对执行的影响: 全速时目标被后移 ~1e-3 rad 量级, 位置环追得上, 峰值轴速/收敛/挥拍全部回归通过。

**路径平滑(拐角加速斜坡化)**: 梯形剖面在每个换挡点有加速度阶跃(物理上等价关节 jerk 无穷大), 平滑把阶跃展开为时长为 `corner_smooth_s`(工程值 20 ms, ABB 未公开 jerk 参数)的 hann 窗斜坡。实现要点(均已测试锁定):
1. **加速度低通 → 重新积分 → 端点残差三次多项式分布**(3u²−2u³): 两端修正与修正速度均为 0, 保持 v_start/v_end 语义与段间拼接的速度连续性;
2. **超速自动拉长**: 平滑轮廓峰值速度若超 profile 轴速(低通边缘+残差纠正的组合效果), 以全轴最大超速比统一时间拉长再采样 —— 各轴长度一致(公共时长语义), 用时代价等价 S 曲线;
3. **整条统一平滑**: `plan_swing`/`plan_three_phase` 对拼接后的整段轨迹只平滑一次, 覆盖 q_hit 拼接点(逐段独立平滑会在拼接点产生加速度断点);
4. **实测效果**: 大步阶(6 rad, 197 步)jerk 峰值 79/95 → 21/20 rad/s³ 级(削减 ~75%), 步数 197 → 209(+6% 用时代价), 速度/加速度/TCP FK 约束全部保持。
5. 注意: 平滑会微移 q_hit 中间点(击球时刻位置), 训练环境接入时若追求击球几何精确, 可把 corner_smooth_s 调小或按需求关停。

### 3.5 奇异规避(2026-08-30)

腕部奇异 = 球形腕轴 4/6 共线(URDF joint6 ↔ ABB 轴5 为 0 或 ±π), TCP 姿态降 1 自由度。落地为**解析检测**: `singularity_margin(q) = min(|joint6|, π−|joint6|)`, `is_singular(q, threshold)` 默认阈值 10°(ABB 未公开奇异区半径)。语义为报告型不拒绝: IK 模式接入方拿到解后用 margin 判断, 必要时换 restPose 重解或交给规划层。注意 **URDF 零位(READY_POSE)恰为奇异位形**(joint6=0), 工作区间(挥拍三段)全程远离 ≥10°(测试回归保护)。实测 6×6 雅可比条件数在奇异点仅 29→36(区分度差, 与理论无穷不符——pybullet 数值雅可比原因待考), 故不设条件数阈值, 以解析 margin 为准。

## 4. 待办

| 项 | 内容 | 状态 |
|---|---|---|
| P2-2 | **并行 URDF 标定**: 已完成 —— `combined_robot_paddle_fidelity.urdf`(生成器 `tools/make_fidelity_urdf.py`): 质量 21.1 kg、腕链惯量按拍子几何预埋平移项、修 ee_link 坏写法(izz="1.6e-0"→1e-4)、FK 几何不变(已验); **加载必须 flags=URDF_USE_INERTIA_FROM_FILE**(默认 flags 下 Bullet 改写惯量) | ✅ |
| P3-1 | 腕部 5/2.9 N·m 力钳的正确形态 = **规划层加速度限制**(非电机饱和): 位置环饱和→极限环、速度环小力→45 rad/s 平台(均实测); ABB "允许扭矩"是结构强度口径, 伺服内环力矩能力更足。插值升级梯形速度剖面 + max_accel(杠杆派生保守系数 2), TCP 144 FK 校验通过 | ✅ 2026-08-30 |
| P1-3 | 摩擦/阻尼 profile 化: URDF `<dynamics>` 在 pybullet 不生效(关节零摩擦), 驱动侧注入 —— `joint_damping/joint_friction` 字段 + 每步 LINK_FRAME 沿 URDF 关节轴施加 τ=−b·v−f·sign(v)(低速死区 1e-3); fidelity 值 = URDF 声明值(滑轨 28/12、18/5; 臂 5/5), legacy 不注入; 相对位置环力矩占比 ~1%, 不破坏已验证行为(刹停/阶跃/挥拍全回归) | ✅ 2026-08-30 |
| P1-4 | **精度三件套**: `repeat_accuracy_tcp_m=1e-5`(重复定位散布, 杠杆换算) + `path_accuracy_tcp_m=1.03e-3`(路径精度跟踪滞后, −指令速度·τ) + `corner_smooth_s=0.02`(拐角加速斜坡化, jerk 削减 ~75%, 超速自动拉长); 各自 profile 字段独立开关; 见 §3.4 | ✅ 2026-08-30 |
| P2-1 | 速度控制模式(`set_joint_velocities`, 目标速度钳到轴速上限, 400°/s 追踪/1000°→460 钳验)与 IK 模式(`solve_ik`, 回代误差 <2cm), 三模式齐全 | ✅ 2026-08-30 |
| P2-5 | ~~轴6 出厂默认 ±242°~~ **已核实为误读(2026-08-30)**: 手册 p49 原文 "Default value ±400° Axis 6 / Maximum revolution value ±242" —— ±242 是 revolution(旋转累计)限制, 非工作范围; 轴6 默认工作范围 ±400° 与 URDF ±6.981 rad 精确一致(另见 datasheet p2 "Axis 6 turn +400° to -400°"); URDF 无需改动, 仿真角度域无 revolution 语义 | ✅ 核实闭口 |

## 附录A 单臂 env 挥拍目标被闲置臂 hold 覆盖(已修复)

- 现象: 单臂 env(`SingleArmHittingEnv`)下, `_execute_joint_interp` 内每步先 `set_joint_positions(挥拍目标)`, 随后 `_hold_ready(idle_agent)` 以 READY_POSE([0]*8) 覆盖同一台机器人的 8 关节目标 → 实测挥拍期间手臂完全不动(全部关节峰值 0°/s, outcome=missed); 屏蔽 `_hold_ready` 后同一动作真实挥动(j2-j7 峰值 512~1055°/s)。
- 根因: `_execute_joint_interp` 的闲置臂回位逻辑(PATCH 2, 为 v4 双臂引入)只适合多臂 env; 单臂 env `_active_agent()='A'` 使 idle='B', `_get_controller('B')` 返回同一台机器人 → 覆盖自拍。
- 时间线(2026-08-30 复核): 抽取前 v3 单体 `hitting_env_v3.py` 的 `_execute_joint_interp` 无任何回位逻辑, 单臂一直正常; 缺陷由 env 基类抽取(commit 2330522, 2026-08-29 12:44)引入并静默存在。之前评估/权重血缘均产自抽取前的 v3 单体, 故"之前跑通"与"现在冻结"不矛盾。
- 影响面: 抽取后任何走 HittingEnvBase.step 的单臂评估(eval_target_response.py / eval_generalization.py, Stage 0-3 权重)挥拍目标会被清零; v4 双臂/对抗 env 的 controller_a/b 分离, 不受影响。
- 修复(2026-08-30): `SingleArmHittingEnv._hold_ready` 覆写为 no-op(回位由 reset 的 `_reset_robot_pose` 负责), 一次覆盖挥拍期 hold 与回合末 `_hold_ready_all` 两处调用。验收: 真实 step 冒烟 3/3 局挥拍峰值 854~928°/s(与屏蔽对照同量级); 新增回归测试 `test_single_arm_swing_not_frozen`。
- 评估口径复测(2026-08-30, 真实权重 sac_stage3_target_random, 60 局/目标): center **100%** / right_deep 70.0% / left_short 8.3%(该目标通道本就 WEAK, 与冻结无关); 对比 8-18 基线(4b 双臂 96.7% / 2a 单臂 sim_runner 99%)—— 基线均产自抽取回归之前, 不受冻结污染。注: 早期冒烟的"落自己半台"系手搓动作参数, 不代表评估口径, 以策略动作评估为准。
- 遗留: 按 8-18 基线流程重跑对照 **已完成(2026-08-30)**: `gui/sim_runner.py` 200 集, success 0.985(基线 0.99, −0.5% 在 ±2% 内)、reward 74.30±13.53(基线 73.9±12.5)、landing err 0.252(基线 0.269) —— 修复后单臂行为与抽取前指纹一致, 无行为漂移。

## 5. 明确不做

- 训练脚本 / 权重 / `runs/` 血缘
- 几何臂长复核(0.475 与 0.58 混搭疑点; 模型层正确性问题, 改动连锁 FK, 需独立立项走并行 URDF)
- 电机级动力学(手册不公开电机扭矩/惯量/饱和曲线; 公开的 5/2.9 N·m 是结构强度口径, 规划层限制已是可到最深的落地)
- 路径精度 1.03 mm 的瞬态分量建模(已做稳态跟踪滞后, 见 §3.4; 动态瞬态成分对单拍无意义)
- 过温保护、ISO 10218 停止距离、气路/IO 接口、噪声等级、防护等级、功耗、手动模式速度限制
- 腕部 5/2.9 N·m 作为电机饱和钳(位置环/速度环均不可行, 实测; 正确形态 = P3-1 规划层加速度限制)

## 6. 产品文档参数盘点(2026-08-30)

手册数据 → 仿真状态全表。图例: ✅ 已实现 / ♻️ 隐含覆盖 / ⚠️ 记录未做(可做, 精益或预留) / ✖ 明确不做。

| 手册参数(3HAC064993) | 值 | 状态 | 落地 |
|---|---|---|---|
| 最大轴速 | 460/380/280/560/420/750 °/s; 滑轨 2/4 m/s | ✅ | profile 钳制 + 插值调度 + 执行侧未超限(×1.05) |
| 轴运动范围/限位 | 轴1-5 固定表; 轴6 默认 ±400° | ✅ | URDF 与手册逐项一致(轴6 = ±6.981 rad = ±400°); ±242 为 revolution 累计限制非工作范围(P2-5 已核实) |
| 腕部允许扭矩 | 轴4/5=5.0、轴6=2.9 N·m | ✅ | 数据留档; 落地形态 = 规划层加速度限制(§3.1/§3.2) |
| TCP 最大加速度 | 144 m/s²(受控运动) | ✅ | 杠杆派生轴 amax × 保守系数 2, FK 校验 ≤144×1.15(§3.2) |
| 本体总质量 | 21.1 kg | ✅ | 并行 URDF 重标定 + 腕链惯量预埋(§4 P2-2) |
| 关节阻尼/摩擦 | URDF 声明值(28/12/18/5…) | ✅ | 驱动侧注入(URDF `<dynamics>` 不生效)(P1-3) |
| 重复定位精度 | 0.01 mm | ✅ | 目标侧散布噪声(静止同样存在), 杠杆换算各轴 σ(P1-4, §3.4) |
| 路径精度 | 1.03 mm | ✅ | 一阶跟踪滞后: −指令速度·τ, 全速 TCP 偏差 ≈ 手册值; 瞬态分量 ✖ 不做(P1-4, §3.4) |
| 控制周期 | OmniCore 4 ms 伺服 | ♻️ | 仿真 1/240 s ≈ 4.17 ms, 同量级未显式建模 |
| 路径平滑 | 实际运动 Smoothing/zone | ✅ | 拐角加速斜坡化(工程值 20 ms), 等价 S 曲线用时代价(P1-4) |
| 姿态/腕部限制 | 腕部奇异规避(控制器层行为) | ✅ | `singularity_margin`/`is_singular`, 解析轴对齐度 + 10° 阈值(§3.5); 轴6 默认范围 ±400° 已核对一致(P2-5) |
| 电机级动力学 | 未公开 | ✖ | 手册无电机扭矩/惯量/饱和; 规划层已是可到最深(§3.2) |
| 过温保护/ISO 10218 停止距离/气路/IO/噪声/防护/功耗/手动模式 | 运维语义 | ✖ | 纯仿真无对应语义 |