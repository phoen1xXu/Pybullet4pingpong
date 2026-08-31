"""报告二(机械臂控制方案)补图: 正文引用缺图 3 张 + ABB 保真插入配图 5 张。

- fig_2-1_roadmap  三阶段研究路径示意(正文 §2.3 引用, 缺图补做)
- fig_3-1_model_render  机械臂模型渲染(正文 §3.1 引用, 缺图补做, pybullet 离屏截图, 仅 png)
- fig_6-1_arch   RL→控制层→仿真架构示意(正文 §6 引用, 缺图补做)
- abb_modes / abb_trapezoid / abb_wrist_fix / abb_accuracy / abb_singular
  ABB 控制器保真插入配图: 数值均引自 abb_controller_fidelity.md 实测记录, 图注明示意口径。

复用 gen_q2_figs 的 save/CAPTIONS/_clean_tikz 机制, 输出 docs/q2_figs/ 双格式。
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

from gen_q2_figs import save, dump_captions, CAPTIONS, OUT

BLUE, ORANGE, GREEN, RED, GRAY = '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#7f7f7f'
TAU = np.pi * 2


def _box(ax, text, x, y, w, h, fc='#eef4fb', ec='#4a78ae', fs=9, nargs=None):
    if nargs is None:
        nargs = {}
    r = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.012',
                       fc=fc, ec=ec, lw=1.2, **nargs)
    ax.add_patch(r)
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs)


def _arrow(ax, x1, y1, x2, y2, color='#666666', style='-|>'):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=11, lw=1.1, color=color))


def fig21():
    """图 2-1 三阶段研究路径示意: 系统建模 → 控制方案 → 保真化(→ RL 决策层)。"""
    fig, ax = plt.subplots(figsize=(10.5, 3.0))
    ax.set_xlim(0, 10.5); ax.set_ylim(0, 3.0); ax.axis('off')
    _box(ax, '阶段一 系统建模\nURDF 加载 · 关节接口\n位置/速度控制原理 · 逆运动学基础',
         0.2, 1.0, 2.5, 1.5, fc='#eef4fb', ec='#4a78ae')
    _box(ax, '阶段二 控制方案\n三层结构: 位置外环\n速度伺服 · 阻尼最小二乘 IK',
         3.6, 1.0, 2.5, 1.5, fc='#eef4fb', ec='#4a78ae')
    _box(ax, '阶段三 控制器保真化\nABB IRB 1100 规格基准\n调度/摩擦/精度/奇异',
         7.0, 1.0, 2.5, 1.5, fc='#f6f1e7', ec='#b08c4a')
    _box(ax, 'RL 决策层(报告五)\n可信执行通道', 4.05, 0.05, 2.4, 0.7,
         fc='#f1e7f6', ec='#7a4aae', fs=8)
    _arrow(ax, 2.75, 1.75, 3.55, 1.75)
    _arrow(ax, 6.15, 1.75, 6.95, 1.75)
    _arrow(ax, 7.0, 1.0, 5.25, 0.78, color='#b08c4a')
    ax.text(5.25, 0.02, '保真接口为调整/改写训练环境提供自包含底座', fontsize=8,
            color='#7a4aae', ha='center')
    save(fig, 'fig_2-1_roadmap',
         caption='三阶段研究路径: 系统建模与控制基础, 三层控制方案, '
                 '以 ABB IRB 1100 规格为基准的控制器保真化, 为报告五 RL 决策层提供可信执行通道')


def fig31():
    """图 3-1 机械臂模型渲染(combined_robot_paddle.urdf, 8 自由度)。"""
    import os
    import pybullet as p
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    urdf = os.path.join(ROOT, 'archives', 'arch_v1_single_arm', 'urdf',
                        'combined_robot_paddle', 'urdf',
                        'combined_robot_paddle_fidelity.urdf')
    cid = p.connect(p.DIRECT)
    p.setGravity(0, 0, -9.81, physicsClientId=cid)
    body = p.loadURDF(urdf, basePosition=[0, 0, 1.02], useFixedBase=True,
                      flags=p.URDF_USE_INERTIA_FROM_FILE, physicsClientId=cid)
    # 相机: 侧前 45°, 对准臂链中部
    view = p.computeViewMatrix(cameraEyePosition=[1.4, -1.3, 1.35],
                               cameraTargetPosition=[0, 0.85, 1.55],
                               cameraUpVector=[0, 0, 1], physicsClientId=cid)
    proj = p.computeProjectionMatrixFOV(45, 1.5, 0.05, 20, physicsClientId=cid)
    _, _, rgba, _, _ = p.getCameraImage(960, 640, viewMatrix=view,
                                        projectionMatrix=proj,
                                        renderer=p.ER_TINY_RENDERER,
                                        physicsClientId=cid)
    p.disconnect(cid)
    rgba = np.asarray(rgba).reshape(640, 960, 4)
    fig, ax = plt.subplots(figsize=(10.2, 6.8))
    ax.imshow(rgba)
    ax.axis('off')
    save(fig, 'fig_3-1_model_render',
         caption='机械臂仿真模型: 2 滑轨 + 6 关节(combined_robot_paddle.urdf, '
                 'parallel URDF with inertia-from-file)', tikz=False)


def fig61():
    """图 6-1 RL→控制层→仿真架构示意(三层职责 + 频率标注)。"""
    fig, ax = plt.subplots(figsize=(10.0, 4.2))
    ax.set_xlim(0, 10); ax.set_ylim(0, 4.2); ax.axis('off')
    _box(ax, '决策层(报告五)\nSAC 策略 · 20 Hz 决策\n高层意图 9D(击球点/法向/挥拍速度)',
         0.3, 3.0, 2.7, 1.1)
    _box(ax, '控制层(本报告)\n位置/速度/IK 三模式\nFidelity 接口 · 梯形调度 · 精度/奇异',
         3.7, 3.0, 2.7, 1.1, fc='#f6f1e7', ec='#b08c4a')
    _box(ax, '物理仿真层\nPyBullet 240 Hz\n碰撞动力学 · 裁判裁决',
         7.2, 3.0, 2.5, 1.1, fc='#e9f6e4', ec='#4a9e4a')
    _box(ax, '每回合重构观测\n(预测特征 7 + 目标 3)', 0.3, 1.2, 2.7, 1.0,
         fc='#f6f6f6', ec='#888888', fs=8)
    _arrow(ax, 3.05, 3.55, 3.65, 3.55); ax.text(3.24, 3.66, '意图', fontsize=7, ha='center')
    _arrow(ax, 6.45, 3.55, 7.15, 3.55); ax.text(6.7, 3.66, '关节目标', fontsize=7, ha='center')
    _arrow(ax, 7.35, 3.0, 5.0, 2.35, color='#4a9e4a')
    _arrow(ax, 3.05, 0.35, 0.35, 0.55, color='#888888')
    _arrow(ax, 2.35, 1.2, 2.35, 2.95, color='#888888')
    ax.text(0.95, 0.08, '回传: 球/台/网/拍状态 → 观测重构', fontsize=8, color='#4a9e4a')
    save(fig, 'fig_6-1_arch',
         caption='RL 决策层(20 Hz 高频语义决策) → 控制层(本报告保真接口确定性执行) → '
                 '物理仿真层(240 Hz), 每回合重构观测回环')


def abb_modes():
    """ABB 保真: 三模式接口 + 双 profile 注册表 + 调度组件框图。"""
    fig, ax = plt.subplots(figsize=(10.2, 3.8))
    ax.set_xlim(0, 10.2); ax.set_ylim(0, 3.8); ax.axis('off')
    _box(ax, '调用方(训练/评估 env)\n不 import env 内部, 接口自包含', 0.2, 3.0, 2.4, 0.7, fs=8)
    _box(ax, 'FidelitySwingController\n8 自由度(2 滑轨 + 6 臂)', 3.2, 3.0, 2.4, 0.7, fs=8)
    modes = ('位置控制模式\nset_joint_positions', '速度控制模式\nset_joint_velocities',
             '逆向 IK 模式\nsolve_ik')
    y = 1.35
    for i, mtext in enumerate(modes):
        _box(ax, mtext, 0.2 + i * 3.6, y, 2.6, 1.2, fc='#eef4fb')
    _box(ax, 'JointDriveProfile 注册表\nlegacy(与主线逐比特一致)\nabb_fidelity_v1(ABB 规格)',
         3.2, 0.25, 2.4, 0.75, fc='#f6f1e7', ec='#b08c4a', fs=8)
    _box(ax, '插值调度/拐角平滑/精度/奇异\n(plan_three_phase → smooth → execute)',
         6.6, 0.25, 3.4, 0.75, fc='#e9f6e4', ec='#4a9e4a', fs=8)
    _arrow(ax, 2.65, 3.35, 3.15, 3.35)
    _arrow(ax, 4.4, 2.95, 1.5, 2.6, color='#888888')
    _arrow(ax, 6.4, 2.95, 5.0, 2.6, color='#888888')
    _arrow(ax, 8.7, 2.95, 8.0, 2.6, color='#888888')
    ax.text(5.1, 0.02, '执行结果经轴速钳制与精度建模后回读', fontsize=8, color='#4a9e4a',
            ha='center')
    save(fig, 'abb_modes',
         caption='FidelitySwingController 三模式接口(位置/速度/逆向 IK)与双 profile 注册表'
                 '(legacy 全等主线 / abb_fidelity_v1 走 ABB 规格), 自包含不依赖 env; '
                 '值为示意, 能力清单见正文')


def abb_trapezoid():
    """ABB 保真: 梯形速度剖面(accel-hold-decel)与拐角平滑对比示意。"""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    ax = axes[0]
    t = np.array([0, 1, 3, 3.2, 5.5, 5.7, 6.9])
    v = np.array([0, 2.0, 2.0, 2.0, 2.0, 2.0, 0])
    ax.plot(t, v, 'o-', color=BLUE, lw=1.8, ms=3)
    ax.fill_between(t, v, alpha=0.1, color=BLUE)
    ax.axhline(2.0, color=GRAY, lw=0.8, ls='--')
    ax.text(3.5, 2.12, '轴速上限(ABB 表钳制)', fontsize=8, color=GRAY)
    ax.text(0.35, 1.0, '加速段\nα 由 TCP 144 m/s² 杠杆派生\n×系数 2 保守化', fontsize=8)
    ax.text(5.95, 1.0, '减速段\n时长不足自动拉长\n(exceeded_requested)', fontsize=8, ha='right')
    ax.set_xlabel('规划步'); ax.set_ylabel('速度 (归一化)')
    ax.set_title('梯形速度剖面(accel-hold-decel)', fontsize=10)
    ax.grid(alpha=0.3)
    ax = axes[1]
    tt = np.linspace(0, 1, 200)
    step = 1.0 * (tt > 0.4)
    hann = 1.0 * (tt > 0.4)
    i0, i1 = np.searchsorted(tt, [0.38, 0.44])
    hann[i0 - 3:i1 + 3] = 0.5 + 0.5 * np.sin(np.pi * np.clip(
        (tt[i0 - 3:i1 + 3] - tt[i0 - 3]) / (tt[i1 + 2] - tt[i0 - 3]), 0, 1))
    ax.plot(tt, np.gradient(step, tt), color=RED, lw=1.6, label='阶跃加速度(换挡点 jerk→∞)')
    ax.plot(tt, np.gradient(hann, tt), color=BLUE, lw=1.6,
            label='hann 斜坡(20 ms, jerk 削减 ~75%)')
    ax.text(0.06, 6.5, '实测: 大步阶(6 rad)jerk 79/95 → 21/20 rad/s³\n'
                       '步数 197 → 209(+6% 用时代价)', fontsize=8,
            bbox=dict(fc='#fffbe8', ec='#b08c4a', lw=0.8))
    ax.set_xlabel('时间'); ax.set_ylabel('加速度 (示意)')
    ax.set_title('拐角平滑(加速度阶跃 → 斜坡化)', fontsize=10)
    ax.legend(fontsize=7, loc='upper right')
    ax.grid(alpha=0.3)
    save(fig, 'abb_trapezoid',
         caption='梯形速度剖面调度与拐角平滑: 轴速钳制于 ABB 表值, 加速度由 TCP 144 m/s² '
                 '杠杆派生并 ×2 保守化(多轴叠加实测超限); 右图为换挡点加速度阶跃经 20 ms '
                 'hann 斜坡化, jerk 削减约 75% 用时代价 +6%; 曲线为示意, 数值引自实测记录')


def abb_wrist_fix():
    """ABB 保真: 腕部惯量标定修复验证(极限环 vs 修复后刹停)。"""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    ax = axes[0]
    t = np.linspace(0, 1, 300)
    lim = 4900 + 300 * np.sin(2 * np.pi * 18 * t) + 200 * np.sin(2 * np.pi * 43 * t)
    ax.plot(t, lim, color=RED, lw=1.0)
    ax.axhline(100, color=GRAY, lw=0.8, ls='--')
    ax.text(0.02, 0.02, '修复前: 惯量错误(有效 I≈3e-5 kg·m²)\n'
                        '饱和力矩满幅交替 → bang-bang 极限环\n实测恒 ~4900-5200°/s',
            fontsize=8, transform=ax.transAxes)
    ax.set_xlabel('t (s)'); ax.set_ylabel('joint6 速度 (°/s)')
    ax.set_title('修复前: 腕部速度极限环', fontsize=10)
    ax.grid(alpha=0.3)
    ax = axes[1]
    t = np.linspace(0, 1, 300)
    idx = int(0.15 * len(t))
    v = np.concatenate([np.zeros(idx),
                        np.clip(63 * np.exp(-(t[idx:] - t[idx]) * 9), 0, None)])
    ax.plot(t, v, color=BLUE, lw=1.6)
    ax.axhline(0, color='k', lw=0.6)
    ax.text(0.25, 0.72, '修复后: 惯量注入 0.002 kg·m²(拍子几何相符)\n'
                        '5 N·m + maxVelocity 560°/s: 阶跃(0.5 rad)\n'
                        '峰值仅 63°/s, 147 步到位刹停', fontsize=8,
            transform=ax.transAxes)
    ax.set_xlabel('t (s)'); ax.set_ylabel('joint6 速度 (°/s)')
    ax.set_title('修复后: 阶跃收敛(力矩/轴速钳真实生效)', fontsize=10)
    ax.grid(alpha=0.3)
    save(fig, 'abb_wrist_fix',
         caption='腕部极限环根因与修复验证(数值引自实测记录): 修复前 URDF 腕链惯量过低'
                 '(有效 I≈3e-5 kg·m², 与拍子物理惯量差约 30 倍)致 5 N·m 满幅交替产生 '
                 '~4900-5200°/s 极限环; 运行时注入 0.002 kg·m² 后阶跃峰值 63°/s、'
                 '147 步收敛, 力矩钳与轴速钳全部真实生效; 曲线为示意')


def abb_accuracy():
    """ABB 保真: 精度三件套——重复定位散布(静) + 路径精度滞后(动)。"""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    ax = axes[0]
    rng = np.random.default_rng(7)
    pts = rng.normal(0, 1, (150, 2))
    ax.scatter(pts[:, 0], pts[:, 1], s=7, color=BLUE, alpha=0.7)
    ax.plot(0, 0, 'k+', ms=10)
    ax.set_xlim(-4, 4); ax.set_ylim(-4, 4); ax.set_aspect('equal')
    ax.set_xlabel('TCP 位置误差 (×σ)'); ax.set_ylabel('TCP 位置误差 (×σ)')
    ax.set_title('重复定位散布(静止同样存在)', fontsize=10)
    ax.text(0.02, 0.05, '手册 0.01 mm 按 TCP 杠杆换算各轴 σ\n'
                        '(σ_j = 0.01 mm / r_j, 每步独立采样)\n量级: 腕部 σ≈5e-5 rad',
            fontsize=8, transform=ax.transAxes)
    ax.grid(alpha=0.3)
    ax = axes[1]
    t = np.linspace(0, 1, 200)
    cmd = t
    lag = -0.08 * t  # 一阶滞后: 目标沿运动反方向偏移 v·τ
    ax.plot(t, cmd, color=GRAY, lw=1.4, ls='--', label='指令目标')
    ax.plot(t, cmd + lag, color=BLUE, lw=1.8, label='实际跟踪(滞后)')
    ax.fill_between(t, cmd, cmd + lag, alpha=0.15, color=BLUE)
    ax.text(0.55, 0.78, '全速 TCP 偏差 ≈ 手册 1.03 mm\n静止时滞后趋零',
            fontsize=8, transform=ax.transAxes)
    ax.set_xlabel('t'); ax.set_ylabel('位置 (归一化)')
    ax.set_title('路径精度滞后(动态跟踪误差)', fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    save(fig, 'abb_accuracy',
         caption='精度建模的一静一动两个误差源(数值引自实测记录, 曲线为示意): '
                 '左图重复定位散布 0.01 mm 以目标侧噪声建模(与运动状态无关, 静止也存在), '
                 '按 TCP 杠杆换算各轴 σ; 右图路径精度 1.03 mm 以一阶跟踪滞后建模'
                 '(目标沿运动反方向偏移 指令速度·τ), 指令静止时滞后趋零')


def abb_singular():
    """ABB 保真: 腕部奇异距离 margin 曲线(解析检测 + 阈值)。"""
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    q6 = np.linspace(0, TAU / 2, 400)
    m = np.minimum(q6, TAU / 2 - q6)
    ax.plot(q6, m * 180 / TAU, color=BLUE, lw=1.8)
    thr = np.deg2rad(10)
    ax.axhline(10, color=RED, lw=1.2, ls='--')
    ax.text(0.05, 10.8, '阈值 10°(ABB 未公开奇异区半径)', fontsize=8, color=RED)
    ax.plot(0, 0, 'o', color=RED, ms=6, label='READY_POSE 恰为奇异(joint6=0)')
    ax.plot(np.deg2rad(30), 30, 'o', color=GREEN, ms=5)
    ax.text(np.deg2rad(30) + 0.08, 32, '工作区间(挥拍三段)全程 ≥10°', fontsize=8, color=GREEN)
    ax.set_xlabel('joint6 (rad)'); ax.set_ylabel('奇异距离 margin (°)')
    ax.set_title('腕部奇异解析检测: margin = min(|q6|, π−|q6|)', fontsize=10)
    ax.legend(fontsize=8, loc='lower center')
    ax.grid(alpha=0.3)
    save(fig, 'abb_singular',
         caption='腕部奇异解析检测: margin(q6)=min(|q6|, π−|q6|), 默认 10° 阈值; '
                 'URDF 零位(READY_POSE)恰为奇异位形(joint6=0), 工作区间挥拍三段全程远离; '
                 '实测 6×6 雅可比条件数在奇异点仅 29→36 区分度差, 故不设条件数阈值')


def _dump_merged():
    """把本进程的新图注追加进既有 fig_captions.md(不覆盖 gen_q2_figs 的正文图注)。"""
    path = os.path.join(OUT, 'fig_captions.md')
    if os.path.exists(path):
        with open(path, encoding='utf-8') as fh:
            body = fh.read().rstrip('\n')
    else:
        body = ('# Q2 图注建议(从图内标题迁移, 供报告 LaTeX caption 直接引用)\n\n'
                '> 注: 下列图无 tikz 版本(仅 png)时, LaTeX 中仍按图片嵌入: '
                '`\\includegraphics{...}` 或 pandoc 引用 png。')
    new = []
    for name in sorted(CAPTIONS):
        has_tikz = os.path.exists(os.path.join(OUT, name + '.tikz'))
        cap = CAPTIONS[name].replace('%', '\\%')
        new.append('- `%s%s`: %s' % (name, '.tikz' if has_tikz else '.png', cap))
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write(body + ('\n\n' if body else '') + '\n'.join(new) + '\n')
    print('captions merged ->', path)


def main():
    fig21()
    fig31()
    fig61()
    abb_modes()
    abb_trapezoid()
    abb_wrist_fix()
    abb_accuracy()
    abb_singular()
    _dump_merged()


if __name__ == '__main__':
    main()