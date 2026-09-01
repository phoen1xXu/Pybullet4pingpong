# 交接文档: 第四次季度报告 —— 可直接执行的写作规格书

> 2026-09-01 改序注记: 本报告(球体轨迹预测)由原第五次季度报告平移为第四次季度报告,
> 素材前缀 tools/q4_*、data/q4/、docs/q4_figs/ 已更名, 图表号改为章节基编号
> (图 4-1..8-2 / 表 4-1..9-1); 本文件正文中的旧图号台账已同步重编。
> 全文交付已完成: md + 单栏 PDF + docs/ieee_dual/q4_report_ieee.tex 双栏 PDF。
> 2026-09-01 表述总纲升级(用户拍板, 最高优先级): 季度报告表述论文化学术化,
> 工程化/防御化/技术化表述禁入交付文本——附录路径清单与内部口径对照表形态废止,
> 交付 PDF 零流程语言("样张/写作轨/md 口径"不出现), 正名改 docs/第N次季度报告_双栏.pdf;
> 三禁对照与替代见 docs/写作与排版规范.md §0, 硬偏好清单已同步收紧。

> 生成时间: 2026-08-29 · 代码级事实已全部核实(预测器实现/验证原型/发球器 API/绘图惯例)。
> 本文件 = **报告大纲 + 技术实现说明 + 绘图说明**。接手的 agent 读完本文件即可开始做实验与写作,
> 无需再做前期调研。唯一遗留的外部输入 = 第 3 章外部锚点对照表的文献数字(§3.3 给了调研起点)。
>
> 工作目录: `robot-hitting/` · 解释器: `.venv311/Scripts/python.exe`(禁用 python/python3)
> 中文输出: `PYTHONIOENCODING=utf-8` · 数据落盘: `data/q4/*.npz` · 图: `docs/q4_figs/`

---

# 第一部分 报告大纲

标题: 第四次季度报告, 副标题: 乒乓球轨迹仿真实现与轨迹预测算法选型调优(数学建模、参数敏感性与误差分析)。
交付件: `docs/第四次季度报告大纲.md`(可按本文件直接生成)与 `docs/第四次季度报告.md`。

**定位一句话**: 报告三保证世界物理正确, 本报告保证预测算得准, 报告五保证策略学得会。
预测器在报告五中只是决策管线的一个组件(只交代了接口口径), 本报告把它当作研究对象:
模型形式、数值方法、误差归因、参数精调、算法选型。

**范围边界声明**(放开篇, 照报告三模板):
1. 物理参数的标定过程(缺口→实验→锁定)归报告三, 本文引用其结论与数据, 只从验证视角重组;
2. 预测器的接口消费(10D 观测、hit_point 轨迹对齐门禁)归报告四 §4.2, 本文引用一句;
3. 决策训练、奖励、课程链不在范围;
4. 实验主线用 V1 自研线(`archives/arch_v1_single_arm/`, 预测器与参数口径都在这条线);
   V2 复现线无独立预测器(策略从 8 帧窗口自行隐式推断), 只作口径对照提及。

## 章节组织

### 1 问题提出
- 正问题 = 轨迹仿真: 给定初始状态与物理参数, 求完整轨迹(环境侧);
- 反问题 = 轨迹预测: 在决策窗内由一次状态观测外推未来轨迹(预测器侧);
- 为什么两者是决策成立的前提(引用报告四的消费链一句话);
- 综述背景: 轨迹预测是乒乓机器人体系的感知子问题(引 Tebbe ICRA2020 三法对比,
  素材见 `docs/literature_review_notes.md` 第 180 行)。

### 2 动力学模型与推导(引用章, 统一符号系)
- 向量方程 m·ẍ = mg − ½ρC_DA|v|v + C_m(ω×v), 逐项推导;
- β = ρC_DA/(2m) = 0.1340 /m 数值代入; 终端速度 v_t = √(g/β) = 8.557 m/s;
- 一维闭式解两组: 水平纯减速 v(t)=v₀/(1+βv₀t), x(t)=ln(1+βv₀t)/β;
  竖直自落 v(t)=v_t·tanh(gt/v_t), z(t)=z₀−(v_t²/g)·lncosh(gt/v_t);
- 弹跳冲量模型: 法向 e=−v'_n/v_n, 高度比 h'/h=e², 能量损耗 1−e²; 切向保留系数 κ;
- **素材来源**: 全部引用报告三 §4.1/§4.2 的推导与参数表, 不重做实验;
  明确声明三维耦合飞行下二次阻力无闭式解(闭式解只作基线, 不作改进项, 见 §2.3 红线)。

### 3 仿真保真度验证(给外行看的章, 新增为主)
逐质疑点组织, 每点 = 已有证据(引用) + 直觉展示(新增图):
- 3.1 弹跳: e_eff(V) 三带实测 + 落高法互证(引用报告三 §4.2, 数据在 `data/q3/paddle_probe.npz`);
- 3.2 摩擦: 斜向入射 16.7°→出射 14.2° + 自旋接触吸收(引用报告三 §4.4, 复用图 4-4);
- 3.3 能量损失: 高度比 e² 关系 + **新增多弹跳衰减曲线图**(仿真连弹, 理论衰减线对仿真散点,
  并从衰减曲线反测 e 与落高法互证);
- 3.4 风阻: 闭式解对数值解 <2cm(引用) + **新增有无风阻轨迹对比图**;
  附加素材: 弹道反解发球器按无阻力解算初速, 仿真开风阻后实际落点系统性偏移,
  该偏移量即风阻影响的现成量化(实验 §2.3.1);
- 3.5 离散可信度: 穿透判据 + 1ms 子步 + CCD 验证(引用报告三 §4.3);
- 3.6 **外部锚点对照表(新增, 需文献调研)**: 仿真取值对真实乒乓球文献实测值逐项对照,
  列 = 参数 | 仿真取值 | 文献实测值(注明来源) | 偏差 | 可接受性论证。
  调研起点: 先查 `docs/literature_review_notes.md`, 再补查真实球的阻力系数、球-台恢复系数、
  终端速度实测文献。每条数字必须有来源, 禁止凭记忆填写;
- 3.7 已留档偏差的正面交代: e 有效值比论文 Tuned 等效高约 24%/23%(报告三决议 b),
  按"维持现值、量化明示"口径写给外行。

### 4 数值方法比较与改进(数学核心章, 全新增)
- 4.1 积分器族: 欧拉、显式中点(RK2)、经典 RK4(现行)、自适应 RKF45; 共享同一力模型;
- 4.2 收敛阶实验: 误差对步长的双对数图, 实测阶数对理论阶数(1/2/4 阶);
- 4.3 两项改进:
  - 改进 A: 触台速度律修正。现行实现把弹跳律作用在步末速度上(见 §2.2 预测器解剖),
    改为作用在触台瞬间速度上, 量化落点误差收益;
  - 改进 B: 触台时刻精化。现行落点线性插值, 可升级为触台区间二分或子步积分求根,
    与改进 A 分开计量;
- 4.4 性价比曲线: 单次预测耗时对误差, 说明自适应步长的位置;
- 误差归因方法学(必须写明): 第一层以极小步长数值解为参考测积分器离散误差;
  第二层以 PyBullet 仿真为真值测模型失配误差。两层分开, 不把引擎伪影算到积分器头上。

### 5 仿真精调(参数敏感性, 全新增)
- 对象: β(风阻)、台面 e、切向 κ、Magnus 系数, 各按 ±10%/±20% 扰动;
- 响应量: 预测落点偏移、飞行时间偏移; 归一化敏感系数排序;
- 结论方向: 哪个参数最值得精调(预期风阻与 e 主导, Magnus 因系数 1e-6 且旋度接触清零而近零,
  以实测为准)。

### 6 预测器选型对比(全新增)
- 两轴矩阵: 模型形式(抛物线/仅风阻/风阻+Magnus) × 数值方法(欧拉/中点/RK4);
- 真值 = PyBullet 批量仿真(框架见 §2.2);
- 指标: 落点误差、飞行时间误差、最高点误差、过网速度误差、轨迹级 ADE/FDE(定义见 §2.2);
- 批量设计: 弹道反解发球器网格化扫描(§2.3.4), 固定种子。

### 7 调优与鲁棒性(全新增)
- 7.1 κ 与 e 数据驱动重标定: 从批量仿真触台前后速度对拟合, 替换现行经验值 0.90/0.76,
  复测第 6 章矩阵对比前后;
- 7.2 输入噪声传播: 预测输入(位置/速度)注高斯噪声, 落点误差对噪声幅度曲线。
  注意口径: 噪声只加在预测器输入端, 不改环境观测管线(环境真值观测口径维持不变)。

### 8 结论与附录
- 编号贡献列表; 已知偏差清单(照报告三 §7.5 体例);
- 附录口径对照表: 预测器 κ=0.76 对引擎实测 κ=0.85、DEFAULT_DT 0.05 对环境 1/240、
  重力 -9.8 对 -9.81 等, 旧口径进表, 正文不采取纠错式叙事。

---

# 第二部分 技术实现说明

## 2.0 脚本模板与运行惯例

新脚本一律放 `robot-hitting/tools/`, 命名 `q5_exp_*.py`, 模板照 `tools/q3_exp_aero.py`:
- 开头 docstring 写明: 报告四 + 实验编号 + 日期 + 三行内说明 + 输出路径;
- `ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))` 加 sys.path;
- pybullet 一律 `p.connect(p.DIRECT)`;
- 输出 `data/q4/*.npz`(先 `os.makedirs(exist_ok=True)`);
- 终端输出: 单行 \r 刷新, 只打印裸数值数组, 不用 name=val 多行格式(批量进度例外);
- 单次实验目标分钟级; 全部可用固定种子复现。

## 2.1 可直接复用的代码资产(全部已核实)

**预测器** `archives/arch_v1_single_arm/src/trajectory_calculator.py`:
- `TrajectoryCalculator(constants=None)`, 常量来自 `src/config.py` 的 `PhysicsConstants`,
  一律调用时读取(不做 __init__ 快照, 防漂移);
- 力模型 `_get_acceleration(velocity, angular_velocity=None)`: 重力(成员 `self.g = -9.81` 写死)
  + 二次风阻 `0.5ρC_DA|v|²` 反向 + Magnus `C_m·(ω×v)`(系数 1e-6, ω 为 None 或系数为 0 时关闭);
- `calculate_trajectory_rk4(start_pos, initial_vel, table_z, max_duration=3.0, dt=0.05,
  max_bounces=1, initial_ang_vel=None)` 返回 `(trajectory, first_landing_point, bounce_count)`;
- `analyze_trajectory(...)` 返回字典: `first_landing_point / flight_time / max_height /
  max_height_position / landing_position / total_distance / average_speed / bounce_count`。

**预测器解剖(改进点的根据, 行号为 2026-08-29 版本)**:
- 触台检测: 球底 `z − R` 穿越 `table_z`, 落点用穿越线段线性插值(231-232 行), 这一项已精确;
- **近似点一**: 弹跳律作用在步末速度 `next_vel` 上(238 行), 不是触台瞬间速度。
  差异量级约 g·dt·(1−t), dt=1/240 时约 4cm/s 量级, 经弹跳放大进落点。改进 A 的对象;
- **近似点二**: 触台时刻只有线性插值, 未考虑风阻弯曲。改进 B 的对象;
- 弹跳律: 法向 `v_z = −v_z·TABLE_RESTITUTION(0.90)`, 切向 `v_x,v_y ×= TABLE_TANGENTIAL_RETENTION(0.76)`;
- Magnus 用恒定 ω(不建模自旋衰减, 代码注释已声明); `max_bounces` 默认 1, `z < −1` 提前终止。

**场景与发球** `archives/.../src/scene_setup.py`:
- `TableLoader(client).load()` 加载球台; `PingPongServer(client)` + `setup_ball_shapes()`;
- `server.serve(start_position, linear_velocity, angular_velocity=None)` 生成球并设速度;
- `server.update_aerodynamics()` 每物理步调用一次: 对无接触且速度 >0.1 m/s 的球施加
  风阻 + Magnus(`applyExternalForce`, WORLD_FRAME);
- `server.remove_ball(ball_id)` 清理;
- `BallisticBallLauncher(server)`: `launch_ball(serve_landing_point_2d=None, mirror_y=False, rng=None)`;
  起点在 SERVING_AREA(x∈[-0.4,0.4], y∈[1.0,1.3], z∈[0.9,1.1]) 均匀随机,
  初速按无阻力弹道反解: `vx=(tx−sx)/T, vy=(ty−sy)/T, vz=(0.90−sz)/T+0.5gT`, T=0.55s。
  **关键素材**: 反解按无阻力假设, 仿真开风阻后落点系统性前偏, 该差即风阻影响的量化;
  实验里也可直接给定 `serve_landing_point_2d` 做网格扫描, 或绕过发射器自行解算初速。

**验证原型** `archives/.../scripts/validate_physics.py`:
RK4 预测对 PyBullet 的 5 组落点对比(阈值 12cm), 真值侧的穿越检测插值写法可直接抄。
已知记录: 稳定用例残差 2.5~4cm; Case 4(高速球 [0,1.5,0.9],[0,-6,1.5])固有偏差约 0.58m,
留作诊断, 报告里可作为"高速区误差放大"的引子。

**已落盘数据**: `data/q3/paddle_probe.npz`(e_eff/出射/组合律), `data/q3/aero.npz`(闭式解验证)。
复用不重跑。

## 2.2 评估框架(所有实验共用的真值滚球骨架)

以下骨架由 `validate_physics.py` 泛化而来, 第 6 章的 `q4_exp_pred_matrix.py` 先实现它,
其余脚本引用同一模块(建议落 `tools/q4_common.py`):

```python
import os, sys
import numpy as np
import pybullet as p
import pybullet_data

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARCH = os.path.join(ROOT, 'archives', 'arch_v1_single_arm')
sys.path.insert(0, ARCH)
from src.config import TABLE_GEOMETRY
from src.scene_setup import TableLoader, PingPongServer
from src.trajectory_calculator import TrajectoryCalculator

DT = 1.0 / 240.0          # 与 V1 环境 SIM_TIME_STEP 一致
TABLE_Z = TABLE_GEOMETRY.height

def new_world():
    cid = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)     # 与验证原型和预测器一致; 环境用 -9.8, 差异进附录口径表
    p.setTimeStep(DT)
    p.loadURDF('plane.urdf')
    TableLoader(cid).load()
    server = PingPongServer(cid)
    server.setup_ball_shapes()
    return cid, server

def truth_roll(cid, server, start, vel, ang_vel=None, max_steps=720):
    """滚一条真值轨迹, 返回 dict: 全轨迹/首落点(插值)/飞行时间/最高点/过网速度/触台前速度。"""
    ball = server.serve(start, vel, ang_vel)
    R = server.constants.BALL_RADIUS
    target_z = TABLE_Z + R
    prev = np.array(start, float)
    out = dict(traj=[prev.copy()], landing=None, t_land=None,
               max_z=prev[2], net_vel=None, v_in=None)
    for k in range(max_steps):
        server.update_aerodynamics()
        # 触台前一步记录速度, 供第 7 章重标定
        vel_now = np.array(p.getBaseVelocity(ball, physicsClientId=cid)[0])
        p.stepSimulation(physicsClientId=cid)
        cur = np.array(p.getBasePositionAndOrientation(ball, physicsClientId=cid)[0])
        out['traj'].append(cur.copy())
        out['max_z'] = max(out['max_z'], cur[2])
        if prev[1] > 0 >= cur[1] and out['net_vel'] is None:     # 过网平面 y=0
            s = prev[1] / (prev[1] - cur[1])
            out['net_vel'] = vel_now                              # 近似取步初速度
        if prev[2] > target_z >= cur[2] and out['landing'] is None:
            s = (target_z - prev[2]) / (cur[2] - prev[2])
            out['landing'] = np.array([prev[0] + s*(cur[0]-prev[0]),
                                       prev[1] + s*(cur[1]-prev[1]), TABLE_Z])
            out['t_land'] = (k + s) * DT
            out['v_in'] = vel_now
            break
        prev = cur
    server.remove_ball(ball)
    return out
```

**指标定义**(第 6 章, 写进报告):
- 落点误差 = ‖预测首落点 − 真值首落点‖ 的 xy 分量;
- 飞行时间误差 = |预测 − 真值|(真值用插值后的 t_land);
- 最高点误差、过网速度误差同理;
- ADE: 两条轨迹按时间对齐(真值轨迹插值到预测器的 t 网格)后逐时刻位移误差均值;
- FDE: 共同终止时刻(取两者较早的落台/终止时刻)的位移误差;
- 预测侧过网速度: 沿预测轨迹扫 y=0 穿越并插值(报告四口径)。

**批量设计**: 起点取 SERVING_AREA 内 4×4 网格, 落点在对方半台可达区 5×5 网格,
共 400 发 × 固定种子 `np.random.default_rng(seed)`; 需要更大样本时加密网格即可。
全部结果存 `data/q4/<脚本名>.npz`, 数组字段加注释说明形状。

## 2.3 实验脚本逐个说明

### q4_exp_fidelity.py(第 3 章)
1. 有无风阻轨迹对比: 同一初速两条预测轨迹(风阻开/关)叠画; 另跑一组弹道反解发球
   (目标落点已知), 仿真落点与目标落点之差即风阻造成的落点偏移统计;
2. 多弹跳能量衰减: 竖直落球(或低速斜抛), `max_bounces` 加大到 12~15, 记录各次触台时刻与
   反弹峰值高度; 理论线按 h_n = h_0·e^(2n)(e 取台 0.953 实测值与预测器 0.90 两条);
   从仿真峰值序列反测 e(相邻峰值比开方)与落高法互证;
3. 输出 `data/q4/fidelity.npz`: 轨迹对、落点偏移数组、峰值高度序列、反测 e。

### q4_exp_integrators.py(第 4 章)
1. 积分器族实现为独立函数(不改 `trajectory_calculator.py` 原文件), 共享力模型:
   从 `TrajectoryCalculator` 实例借 `_get_acceleration`, 或照抄为模块级函数(常量来源一致);
   - 欧拉: `p += v·dt; v += a(v)·dt`;
   - 显式中点: `v_m = v + 0.5dt·a(v); p += dt·v_m; v += dt·a(v_m)`;
   - RK4: 照抄现行;
   - 自适应 RKF45: 标准 Butcher 表(系数: c=[0,1/4,3/8,12/13,1,1/2];
     a21=1/4; a31=3/32,a32=9/32; a41=1932/2197,a42=−7200/2197,a43=48000/2197;
     a51=439/216,a52=−8,a53=3680/513,a54=−845/4104;
     a61=−8/27,a62=2,a63=−3544/2565,a64=1859/4104,a65=−11/40;
     四阶权 b=[25/216,0,1408/2565,2197/4104,−1/5,0], 五阶权 b*=[16/135,0,6656/12825,
     28561/56430,−9/50,2/55]; 误差=‖两解之差‖, 步长更新 `dt ← 0.9·dt·(tol/err)^0.2`);
   - 全部积分器配同一个弹跳处理(先用现行版本, 改进版另写函数);
2. 收敛阶: 无弹跳纯飞行段(可关弹跳或取触台前段), 参考解 = dt=1e-4 的 RK4;
   dt ∈ {1/30, 1/60, 1/120, 1/240, 1/480}, 误差取终点位置差, 双对数拟合斜率即实测阶数;
   竖直一维情形参考解改用闭式解(报告三公式), 双参照互证;
3. 改进 A: 触台速度律修正。在触台步用 `v_imp ≈ v + t*·(next_v − v)`(或子步 RK4 积到 t*)
   代替 next_v 作用弹跳律, 对比落点误差;
4. 改进 B: 触台时刻二分求根(对 z(t)−(table_z+R) 在穿越区间二分 3~4 次), 对比落点误差;
5. 耗时: 每积分器 × 每步长各跑 400 发批量, `time.perf_counter` 记总耗时;
6. 输出 `data/q4/integrators.npz`: 各阶误差曲线、改进前后落点误差、耗时表。

### q4_exp_sensitivity.py(第 5 章)
1. 以第 6 章同一批发球为输入(或自生成 100 发), 分别扰动预测器参数:
   β(经 C_D 缩放)、TABLE_RESTITUTION、TABLE_TANGENTIAL_RETENTION、MAGNUS_COEFFICIENT,
   各 −20%/−10%/+10%/+20%(Magnus 因系数极小可加密扰动档);
2. 扰动方式: 构造新 `PhysicsConstants` 副本改字段传入 `TrajectoryCalculator(constants=...)`
   (该类支持注入, 不动全局);
3. 响应量: 落点偏移、飞行时间偏移; 归一化敏感系数 = (Δ量/基线量)/(Δ参数/参数);
4. 输出 `data/q4/sensitivity.npz`: 参数 × 档位 × 响应矩阵。

### q4_exp_pred_matrix.py(第 6 章)
1. 实现 §2.2 骨架 + 批量设计;
2. 模型形式轴: 抛物线(关风阻关 Magnus, 解析推进即可)、仅风阻、风阻+Magnus;
   数值轴: 欧拉/中点/RK4; 3×3 格加"闭式解基线"(一维分离近似, 只作对照并在报告中说明局限);
3. 每格输出 400 发的指标分布(均值/中位数/95 分位);
4. 输出 `data/q4/pred_matrix.npz`。

### q4_exp_recalib.py(第 7 章)
1. 重标定: 跑 400 发真值滚球, 收集每次触台前的 `v_in`(truth_roll 已记录)与触台后首帧速度
   `v_out`(触台步后再取一次速度), 计算逐次 `e_i = −v_out_z/v_in_z`,
   `κ_i = ‖v_out_xy‖/‖v_in_xy‖`, 取中位数作标定值; 与现行 0.90/0.76 对照;
   用标定值构造 constants 副本, 复测第 6 章核心格(风阻+Magnus × RK4)的误差变化;
2. 噪声传播: 对预测输入位置加 σ_p ∈ {0,1,2,5,10}mm、速度加 σ_v ∈ {0,0.02,0.05,0.1}m/s
   高斯噪声(每档 200 发 × 5 噪声实现取均值), 落点误差对噪声幅度曲线;
3. 输出 `data/q4/recalib.npz`。

### gen_q4_figs.py(绘图, 见第三部分)

## 2.4 口径与红线

1. **不改现行实现**: `trajectory_calculator.py` 与 `hitting_env_base.py` 原文件不动,
   改进版与新积分器一律新函数新文件; 避免 `tools/regress_eval.py` 行为指纹回归报警;
2. V1/V2 不混: 重力 −9.8 对 −9.81、Magnus 有对无、rest 0.93/0.90/0.95 对 1.0、
   发球语义弹道反解对分布采样。实验单线进行, 对照只进表格;
3. 闭式解不做主改进项(三维耦合二次阻力无干净闭式), 只作基线并写明局限;
4. 已留档偏差照实写: e 高 24%/23%(报告三决议 b)、κ=0.76 对 0.85(报告四明示);
5. 外部对照表数字必须带文献来源;
6. 实验结论以实测为准: 本文档中的"预期"只供实现后对照, 不得未跑先写进报告。

---

# 第三部分 绘图说明

生成器 `tools/gen_q4_figs.py`, 模板照 `tools/gen_q3_figs.py`, 头部约定原样沿用:

> 图风格统一走 `tools/figstyle.py`(IEEE 单栏 3.5 in/通栏 7.16 in 按印刷尺寸设计,
> Okabe-Ito 色板, 7-9 pt 字号, 加粗 (a)/(b) 面板标签); `save()` 自动输出
> png+pdf+tikz 三格式, LaTeX 侧嵌 pdf 矢量版; 架构图/流程图规则见
> `docs/写作与排版规范.md` §2.9(语义色注册表/正交连接/容器分组)。

```python
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 200
# 数据 load('xxx.npz') 读 data/q4/, save(fig, 'fig_5-x_name') 写 docs/q4_figs/, 200dpi
```

| 图号 | 内容 | 数据 | 布局说明 |
|---|---|---|---|
| 图 4-3 | 有无风阻轨迹对比 | fidelity.npz | FULL_W 双面板: 侧视轨迹叠画 + 反解落点偏移分布 |
| 图 4-2 | 多弹跳能量衰减 | fidelity.npz | FULL_W 双面板: 峰值高度对理论衰减线两条(0.953/0.90) + 反测 e 序列 |
| 图 4-1 | 出射角偏折 | 复用报告三图 4-4(png+pdf 复制) | 不重画 |
| 图 5-1 | 收敛阶双对数图 | integrators.npz | COL_W, 显式刻度 30-480 防对数标签重叠, 实测阶标注 |
| 图 5-2 | 改进前后落点误差 | integrators.npz | FULL_W 双面板柱状: 首落点地板 / 弹跳后窗收益, 标 95 分位 |
| 图 5-3 | 耗时对误差性价比 | integrators.npz | COL_W, 线尾直接标注法名(印刷尺寸下图例压线), RKF45 tol 档 |
| 图 6-1 | 敏感性响应曲线 | sensitivity.npz | FULL_W 2×2 子图, 面板标题带敏感系数 S, Magnus 子批按 x 排序 |
| 图 7-1 | 模型×数值误差矩阵 | pred_matrix.npz | COL_W 热图; imshow 触发 tikzplotlib 多页碎片 bug, 无 tikz 仅 png+pdf |
| 图 8-1 | 重标定前后对比 | recalib.npz | FULL_W 双面板: 直方图对叠(中位文字置图例下方防叠压) + 标定值表(显式列宽防裁切) |
| 图 8-2 | 噪声传播曲线 | recalib.npz | FULL_W 双面板, σ_p 与 σ_v 均值带 95 分位 |
| 表 4-1 | 外部锚点对照表 | 文献调研 | 正文表格, 列见 §3.6 |

---

# 第四部分 写作与验收

**写作硬偏好**(用户已多次重申; 2026-09-01 表述总纲升级后全面收紧):
0. **表述总纲(最高优先级)**: 季度报告表述论文化学术化, 工程化/防御化/技术化表述
   禁入交付文本(正文/图注/附录一体适用), 交付 PDF 零流程语言; 判据 = 读者是论文
   读者不是仓库协作者, 只对协作者有意义的话一律不写(详见规范 §0);
1. 禁引号类比、禁破折号阐述、少括号, 正面叙事;
2. 内部口径更正不进交付文本, 只记大纲决议日志; 与文献/方法的实质差异以局限性
   论证正面陈述(原"旧口径进附录口径对照表"形态废止);
3. 每条参数三选一出处: 论文引用/模型实测/决定性标定实验;
4. 实验小节四段模板: 目的/设置(含步长 Δt)/过程与结果/小结;
5. 行文用论文式学术表述或大白话, 不用仓库自造黑话;
6. 代码符号不进交付文本: 文件路径/函数与类名/commit 号/测试名/数据文件名
   正文与附录均不出现; 正文用中文概念名, 确需对应时在首次出现处括注接口名
   (如"基线档(legacy)"); 可复现性以数据可用性声明一句带过;
   三轮扩充: 配置档名/枚举字段名/常量链节名一并中文化(thrower2→高速档、
   hit_and_land_opponent→命中落对方台、READY_POSE→预定义初始位形);
7. 防御性从句改写为设计动机或设计决策; 内部史实澄清句("仓库中曾记录/
   与现象不矛盾")不进正文; 范围声明用正面句式(表格写"未建模:", 不写"不做:");
   软件叙事(行为回归/架构重构/基类/生产形态/逐位一致)改客观表述;
8. 仓库黑话禁用: Q1/V1/V2 → 第一次季度报告/现行训练环境;
   "写死/一字未改/逐比特一致/一键/回读/钳到" → 固定/无需任何修改/完全一致/
   一体化/限速至/限制于;
   三轮扩充词族(落地/管线/根因/下沉/探针/审计/地板/性价比/口径超预算等)
   替换对照见规范 §5.1 第 9-13 条与 §5.2 词表; 缩写首现括注(SAC/CCD/
   RKF45/bandit/roll-pitch-yaw/ITTF);
   交付前必过 tools/scan_register_pdfs.py(PDF 文本层含图内文字零命中);
9. 定版排版统一参照报告二双栏 IEEE 版式: 每篇交付
   docs/ieee_dual/qN_report_ieee.tex 编译的双栏论文形态 PDF, 正名
   docs/第N次季度报告_双栏.pdf("双栏样张"名废止); md 为写作源, 移植口径
   (全角标点/\tag 公式编号/\ref 交叉引用)见 docs/写作与排版规范.md §1。

完整写作与排版规范(模板双轨制/期刊插图风格/双栏浮动排版/编译验收三件套/
学术化润色守则)见 `docs/写作与排版规范.md`, 每次写报告前先读该文件。

**引用对照**(写报告时照此引):
| 本文位置 | 引用来源 |
|---|---|
| 第 2 章推导与参数 | 报告三 §4.1/§4.2/§4.5 参数表 |
| 第 3 章内部证据 | 报告三 §4.2/§4.3/§4.4 + `data/q3/*.npz` |
| 第 1/2 章消费链 | 报告四 §4.2/§4.3 一句话 |
| 综述背景 | `docs/literature_review_notes.md` |

**验收口径**:
- 交付 = 大纲 + 正文 + 约 10 图表 + 6 个可重跑脚本(`q4_common` 算其一) + `data/q4/` 数据;
- 全部实验一键可复现, 每个结论对应脚本与数据文件;
- 开篇范围边界声明写清与报告三/四的引用关系;
- 新增组件若进 `src/` 需配测试; 本计划产出全部留 `tools/`, 按探针脚本惯例免测试。

**实验脚本状态表**(接手人更新):

| 脚本 | 章 | 状态 |
|---|---|---|
| tools/q4_common.py | 共用 | ✅ 完成(真值滚球双通道落点检测/400 发批次/积分器族含改进 A/B/闭式解/指标) |
| tools/q4_exp_fidelity.py | 3 | ✅ 完成(data/q4/fidelity.npz) |
| tools/q4_exp_integrators.py | 4 | ✅ 完成(data/q4/integrators.npz) |
| tools/q4_exp_sensitivity.py | 5 | ✅ 完成(data/q4/sensitivity.npz) |
| tools/q4_exp_pred_matrix.py | 6 | ✅ 完成(data/q4/pred_matrix.npz) |
| tools/q4_exp_recalib.py | 7 | ✅ 完成(data/q4/recalib.npz) |
| tools/gen_q4_figs.py | 全篇 | ✅ 完成(docs/q4_figs/ 图 4-1..8-2, figstyle 期刊化三格式) |
| 外部锚点文献调研 | 3.6 | ✅ 完成(docs/q4_literature.md) |

**实现期间的偏差记录(相对本文件规格)**:
1. **真值落点检测升级**: 原几何穿越检测对快球存在采样相位漏判(步内弹起, 采样点落台面之上, 400 发中约 7% 受影响, 曾把地面落点误记为首落点), q4_common.truth_roll 增加首次接触通道(接触帧 + 触台前速度回推), 慢球与几何插值逐位一致;
2. **改进实验度量口径**: 弹跳律不影响首落点(结构性事实), 改进 A/B 的收益改在"弹跳后 0.25 s 轨迹段误差"上度量(以真值触台时刻为锚), 与首落点地板分开报告;
3. **发球批次修正**: 起点网格 4×4×4=64 会得到 1600 发, 按 §2.2 原文改为 16 起点(x,y 网格 + z 均匀抽样) × 25 落点 = 400 发;
4. **v_out 采样修正**: 触台帧步末速度尚未含恢复冲动结算, e/κ 标定的 v_out 改为"恢复冲动结算后首个速度转正帧";
5. **β 数值**: 正文中 β=0.1340 /m 来自报告三口径(与 V1 预测器一致); RKF45 位置按嵌入式四阶阶段速度推进(初始实现的三阶位置误差达 50 mm, 已修);
6. **Magnus 旋度专项结论**: 旋度口径(±50 rad/s)下加入 Magnus 项略劣(13.9 vs 11.3 mm), 归因于量级过小无法与模型误差区分, 正文如实呈现。
