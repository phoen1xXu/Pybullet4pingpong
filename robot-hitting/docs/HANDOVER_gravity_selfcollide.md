# 交接文档: 重力补偿保留 + 自碰撞改手动检测(排除 j3/j4)

> 生成时间: 2026-08-20 · 会话因网络故障中断, 工作区为半完成状态。
> 分支: refactor/p0。接手人请先读本文件, 再读 `src/v2/control.py` 与 `src/v2/env.py` 相关段。
> **收尾(2026-08-20 接手会话完成, 见 §9)**: §4 卡点已解决(根因=pybullet 马达
> 语义, 详见 §9), 待办全部落地并分 4 提交。

## 1. 背景与目标(负责人要求)

1. **保留重力补偿**(方案1: 重力补偿进控制层, env/GUI 统一走): 解决"纯 VELOCITY_CONTROL 零动作时臂重力下坠, 末端 j4-j7 0.8s 下坠 0.024-0.035 rad"。
2. **回退 pybullet 自碰撞 flag**(`URDF_USE_SELF_COLLISION`): 因开启后默认姿态 link3/link4 既有静态接触变成物理硬约束, 阻碍运动(详见 §5 纠偏)。
3. **自碰撞改手动检测**: pybullet 层 `getContactPoints(robot, robot)` 在无 flag 时恒空, 故用手动几何(`getClosestPoints`)检测, **排除 j3/j4**(其 child link = URDF link 索引 6/7)。

## 2. 本对话已完成并已提交(7 个 commit, 干净历史)

| commit | 内容 |
|---|---|
| f5a3cd4 | fix(replay_model): GUI 回放按 20Hz 实时节流(慢速修正) |
| fff8859 | fix(env): 构建即摆到初始位姿(消除 GUI reset 全零→预设突变) |
| f9015b7 | feat(rewards): 多关节协同乱动惩罚(免罚前3个, 罚第4..8名归一化速求和×0.02) |
| 1f2bda8 | fix(env): 开 pybullet 自碰撞+只判新自碰(中风险——**已被本会话后续推翻, 见 §5 回退**) |
| a99bc4d | feat(gym_env): PPO 训练接 TensorBoard + TaskMetricsCallback |
| 0e4d1de | chore(replay_model): CKPT 指向 round1 |
| 39c47ce | tools: probe_joint_mobility.py + joint_velocity_gui.py(自碰撞诊断工具) |

另外: 记忆已更新(BGS 暂时抛弃转 PPO 训练, 见 auto-memory `v2-reproduction-plan.md`)。

## 3. 当前工作区未提交改动(重点!!)

```
M robot-hitting/src/v2/control.py            (+48)  GravityCompensatedServo(新增, 见 §4 卡点)
M robot-hitting/src/v2/env.py                (~99 行改动):
   - loadURDF 已回退 flag(无 URDF_USE_SELF_COLLISION)
   - _self_overlap_pairs()/ _resting_self_pairs(): 手动几何自碰撞(getClosestPoints)
   - _MANUAL_EXCLUDE_LINKS = {6,7}(j3/j4 child link) + _SELF_PEN_TOL = 0.0
   - _robot_collision = 台面接触 + (当前重叠对 - 复位快照) 非空
   - 重力补偿接线: _servo / _ctrl_target / _apply_control() / _send_action_now() 改造
   - reset: 置零目标+伺服保持 10 子步安定后快照 resting_pairs
   - step 子步循环: 每子步 else 分支 _apply_control()(无新动作也刷新重力补偿)
M robot-hitting/tools/joint_velocity_gui.py   (+8)  每帧控制改走 env._send_action_now(软限位+伺服链路)
?? robot-hitting/tools/_tmp_diag_servo.py    临时诊断脚本(见 §4, 可删)
```

## 4. 卡点(接手后第一件事): 重力补偿伺服的"速度跟踪矛盾"

**症状**: 同一份"重力补偿+速度闭环"逻辑, 两种写法结果相反:
- ✅ 诊断脚本 `_tmp_diag_servo.py`(手写 `hold + kp*(vt-v)` 用 TORQUE_CONTROL 下发): j6 完美跟踪(位移 0.7499, v=+3.000), kp=200/2000 皆可, 含重力补偿项也正常。
- ❌ `GravityCompensatedServo.step_control`(control.py:68-89): **8 关节位移全 +0.0000**, 无论经 `_apply_control` 还是直接调用。

**已做二分(可复现)**: 直接调 `env._servo.step_control(q,v,target)` → 0; 手写同逻辑 → OK。已确认 trace: softlimit 未清目标(2.175 通过)、computed tau[6]=86.2 N·m、joints=[1,2,5,6,7,8,9,10]、q/v 顺序与诊断一致、clip 到 force 均正常。

**两段代码逐行对照的差异(候选根因, 未验证)**:
1. 诊断只把驱动项加在 j6:`t[6] += kp*(vt-v[6])`, 其余 7 轴只有 hold; servo 是全向量 `kp_vel*(v_target - v)` —— 但不应让 j6 归零。
2. servo 用 `self.pb.TORQUE_CONTROL`(self.pb 即 pybullet 模块)——应相同, 未验证。
3. **强烈建议的第一步**: 在 `step_control` 返回前打印 `tau` 与诊断逐字节对比; 或在诊断脚本里把 torque-gc 分支替换为 `env._servo.step_control(...)` 直接二分。若 servo 仍 0, 二分缩小到 servo 内部两行差异(`v_target-v` 全向量 vs 单轴; clip 上下界类型)。

**注意**: 之前还有一段结论要复查——"纯 1000 N·m TORQUE_CONTROL 只到 0.105 rad/s"(非单调) 现在被诊断脚本推翻(torque 驱动其实正常), 应以诊断脚本为准, 别被旧结论带偏。

## 5. 重要纠偏记录(别重蹈)

- **j3/j4 不是被自碰撞硬卡死**: 短脉冲测试(0.15×lim, 150 子步, 不碰限位)8 关节全部正常响应(j3 +0.101, j4 +0.171)。之前的"j3=0.14/j4=0.0 卡死"是**硬限位假象**: 命令 0.5×lim 跑 0.4s, j4 上限不对称(+0.96)很快撞到限位停下。
- 自碰撞 flag 的真实副作用(短脉冲对照): j3 无影响(on/off 位移相同 0.2250); j4 轻微受阻 20%(0.2250→0.1808)。**不是硬卡死**, 但足够成为回退理由。
- 开启 flag 后默认姿态误报(bad_collision 每集 step1 终局)也已由"复位快照容忍既有对"解决, 与回退无冲突。
- 折叠位姿(旧的"穿透配置" [0.274,-0.921,-3.672,-1.936,0.078,3.302,0.427,2.754])在手写检测下判 False 是**正确**的: 该位姿重叠对全是设计性重叠(rail↔y_slider, handle↔rubber 堆叠), 都落在复位快照里被容忍。**还没验证"真正新出现的、非 j3/j4 的"自碰撞能触发**, 下一个会话需补此用例(例如摆动到拍/EE link 10-14 撞到臂 link 4/5/8 且不在快照)。

## 6. 已实现但**未跑回归**的部分

- env.py 控制语义已从 VELOCITY_CONTROL 改为伺服 TORQUE_CONTROL(若 servo 修好后)——**改变训练/评估物理口径, 需全量回归**: `pytest src/v2/tests/`(当前 132 例, 修改后可能挂, 需逐一评估是否合理)。
- 训练闭环(GUI/PPO)在 servo 修好前不要开新训练轮。

## 7. 待办清单(建议顺序)

1. 解决 §4 速度跟踪矛盾(修好或改实现, 以"能跟踪命令速度"为准)。
2. 补"真实新自碰撞"的正向用例 + 全量测试回归。
3. joint_velocity_gui.py 软限位路径回归(每帧 _send_action_now)。
4. 按语义分开提交:
   - a) env/control 重力补偿伺服(中风险标记, 改变控制语义)
   - b) env 自碰撞手动检测 + 回退 flag(推翻 1f2bda8 的中风险提交, 提交说明里注明)
   - c) joint_velocity_gui.py 走控制链路
   - d) 删除 _tmp_diag_servo.py
5. 更新 SPEC/文档与记忆(自碰撞结论 + 控制层变更)。

## 8. 关键文件

- `src/v2/control.py`: SoftLimitVelocity(旧) + GravityCompensatedServo(新增, 卡点所在)
- `src/v2/env.py`: _load_scene(无flag) / _self_overlap_pairs / _resting_pairs / _robot_collision / _servo·_ctrl_target·_apply_control / reset 安定快照 / step 子步 else 刷新
- `tools/diag_servo_motor_semantics.py`: 马达语义决定性实验(本轮改名保留; 原 _tmp 诊断脚本已删)
- `tools/probe_joint_mobility.py`, `tools/joint_velocity_gui.py`: 诊断工具(已提交)
- 记忆: `v2-reproduction-plan.md`(BGS→PPO 决断已记)

## 9. 收尾状态(2026-08-20 接手会话完成)

§7 待办全部落地, 分 4 个提交(均为干净历史, 分支 refactor/p0):

| commit | 内容 |
|---|---|
| 61335dc | b) 回退 URDF_USE_SELF_COLLISION + 手动几何自碰撞(推翻 1f2bda8) |
| b7b85c6 | a) 重力补偿伺服(b7b85c6) |
| 390f161 | c) GUI 走控制链路 |
| b7f6d03 | d) 临时脚本清理(保留马达语义诊断) |

**§4 卡点的真正根因(与原文档所有候选假设不同)**: pybullet 的 `TORQUE_CONTROL`
**不切断 VELOCITY 马达**。关节加载后默认处于 vc 马达模式(URDF effort 上限,
target=0), 只发 torque 时关节被钉住(实测 ~600 N·m 纹丝不动); 且纯扭矩速度闭环
无阻尼会发散(v 冲至 ±100)。原版 diag "成功" 只因先跑过 vc 模式武装了马达。
**最终实现 = 每子步 vc 马达(目标=软限位后速度, F=URDF effort) + 重力补偿扭矩
叠加**: 零目标 2s 各关节位移 ~0(消除下坠); j6 目标 3 rad/s 稳态 v=+3.000。
验证依据: tools/diag_servo_motor_semantics.py(T1 钉住 / T2 马达驱动 / T3 混合)。

**§5 遗留项已闭合**: 网格搜索确认 "真实新出现的、非 j3/j4 的" 自碰撞可触发
(j7/j8=-3.0 → link5↔拍全 link, `_robot_collision()=True`)。
**回归**: 全量 137 例通过(132 原有 + 3 自碰撞 + 2 伺服); GUI 冒烟 20s 无异常。

**后续增强(9632ba1)**: GUI 自碰撞显示同步改手动几何(此前 flag 回退后
`getContactPoints(robot,robot)` 恒空, GUI 显示是死代码)——env 新增
`_self_overlap_detail()`(明细含最近点坐标/深度, 单一真相源, 去正反重复对),
GUI 每帧在碰撞点连线中点贴红字(link 名+深度)、1cm 内接近贴黄字。全量 138 例通过。