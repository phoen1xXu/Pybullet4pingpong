"""报告二(机械臂控制方案)补图: 正文引用缺图 3 张 + ABB 保真插入配图 5 张。

- fig_2-1_roadmap  三阶段研究路径示意(正文 §2.3 引用, 缺图补做)
- fig_3-1_model_render  机械臂模型渲染(正文 §3.1 引用, 缺图补做, pybullet 离屏截图, 仅 png)
- fig_6-1_arch   RL→控制层→仿真架构示意(正文 §6 引用, 缺图补做)
- abb_modes / abb_trapezoid / abb_wrist_fix / abb_accuracy / abb_singular
  ABB 控制器保真插入配图: 数值均引自 abb_controller_fidelity.md 实测记录, 图注明示意口径。

复用 gen_q2_figs 的 save/CAPTIONS/_clean_tikz 机制, 输出 docs/q2_figs/ 双格式。
"""
import os
import re

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

from gen_q2_figs import save, dump_captions, CAPTIONS, OUT
import figstyle

BLUE, ORANGE, GREEN, RED, GRAY = (figstyle.BLUE, figstyle.ORANGE, figstyle.GREEN,
                                  figstyle.RED, '#7f7f7f')
TAU = np.pi * 2


# 语义色注册表(§2.9): 颜色只编码模块归属, 换色即换义; 填充为同色浅底
# blue=RL 决策层/外部调用方 · orange=本报告(控制层/保真接口) · green=物理仿真层 · gray=数据/观测
TINT = {
    'blue': ('#0072B2', '#E4EEF6'),
    'orange': ('#E69F00', '#FBEEDA'),
    'green': ('#009E73', '#E3F2ED'),
    'gray': ('#7F7F7F', '#F0F0F0'),
}


def _box(ax, title, detail, x, y, w, h, role='orange', lw=1.2,
         fs_title=9, fs_detail=7):
    """架构图框: 标题行加粗 + 细节行灰字(视觉层级), 圆角统一, 坐标 0.05 网格。"""
    ec, fc = TINT[role]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.012',
                                fc=fc, ec=ec, lw=lw))
    if detail:
        ax.text(x + w / 2, y + h * 0.70, title, ha='center', va='center',
                fontsize=fs_title, fontweight='bold', color='#1A1A1A')
        ax.text(x + w / 2, y + h * 0.32, detail, ha='center', va='center',
                fontsize=fs_detail, color='#555555', linespacing=1.3)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha='center', va='center',
                fontsize=fs_title, fontweight='bold', color='#1A1A1A')


def _arrow(ax, x1, y1, x2, y2, color='#666666', style='-|>'):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=13, lw=1.1, color=color))


def fig21():
    """图 2-1 三阶段研究路径: 系统建模 → 控制方案 → 保真化(→ RL 决策层)。

    版式(规范 §2.9): 三阶段=本报告工作统一橙色, RL=外部蓝色弱化;
    主线左→右横排, 正交连接线替代斜线, 坐标 0.05 网格对齐。
    """
    fig, ax = plt.subplots(figsize=(7.0, 2.9))
    ax.set_xlim(0, 10); ax.set_ylim(0, 4.15); ax.axis('off')
    bw, bh, by = 2.95, 1.30, 2.55
    _box(ax, '阶段一 系统建模', 'URDF 加载 · 关节接口\n位置·速度·逆解基础', 0.30, by, bw, bh)
    _box(ax, '阶段二 控制方案', '三层结构: 位置外环\n速度伺服 · 阻尼最小二乘 IK', 3.55, by, bw, bh)
    _box(ax, '阶段三 控制器保真化', 'ABB IRB 1100 规格基准\n调度 · 摩擦 · 精度 · 奇异', 6.80, by, bw, bh)
    _arrow(ax, 3.30, 3.20, 3.50, 3.20)
    _arrow(ax, 6.55, 3.20, 6.75, 3.20)
    # RL 决策层(外部, 蓝): 阶段三 底部正交下行接入
    _box(ax, 'RL 决策层(报告五)', '可信执行通道', 3.50, 0.70, 3.05, 0.95, role='blue', lw=1.1)
    ax.plot([8.30, 8.30], [2.52, 1.18], color=BLUE, lw=1.1)
    _arrow(ax, 8.30, 1.18, 6.58, 1.18, color=BLUE)
    ax.text(7.45, 1.30, '保真接口底座', fontsize=7, color=BLUE, ha='center')
    ax.text(5.00, 0.22, '保真接口为调整/改写训练环境提供自包含底座',
            fontsize=7.5, color='#777777', ha='center')
    save(fig, 'fig_2-1_roadmap',
         caption='三阶段研究路径: 系统建模与控制基础, 三层控制方案, '
                 '以 ABB IRB 1100 规格为基准的控制器保真化, 为报告五 RL 决策层提供可信执行通道')


def fig31():
    """图 3-1 机械臂模型渲染: 柔和配色 + 臂链取景 + 关节标注(FK 投影)。"""
    import pybullet as pb
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    urdf = os.path.join(root, 'archives', 'arch_v1_single_arm', 'urdf',
                        'combined_robot_paddle', 'urdf',
                        'combined_robot_paddle_fidelity.urdf')
    cid = pb.connect(pb.DIRECT)
    pb.setGravity(0, 0, -9.81, physicsClientId=cid)
    body = pb.loadURDF(urdf, basePosition=[0, 0, 1.02], useFixedBase=True,
                       flags=pb.URDF_USE_INERTIA_FROM_FILE, physicsClientId=cid)

    # 柔和配色: 滑轨/基座灰系, 臂体浅灰, 球拍红(点睛)
    names = {-1: 'BASE(root)'}
    for j in range(pb.getNumJoints(body, physicsClientId=cid)):
        names[pb.getJointInfo(body, j, physicsClientId=cid)[0]] = \
            pb.getJointInfo(body, j, physicsClientId=cid)[12].decode('utf-8')
    for vs in pb.getVisualShapeData(body, physicsClientId=cid):
        nm = names.get(vs[1], '')
        if any(k in nm for k in ('rail', 'slider', 'base')):
            col = (0.55, 0.60, 0.66, 1)
        elif any(k in nm for k in ('paddle', 'handle', 'rubber', 'face')):
            col = (0.72, 0.20, 0.11, 1)
        else:
            col = (0.76, 0.79, 0.83, 1)
        pb.changeVisualShape(body, vs[1], -1, rgbaColor=col, physicsClientId=cid)

    # 取景: 臂链包围盒定中心, 滑轨作为背景延伸出画
    arm_idx = [ln for ln, nm in names.items()
               if any(k in nm for k in ('link', 'platform', 'face', 'handle',
                                        'rubber', 'ee'))]
    lo = np.array([1e9] * 3)
    hi = np.array([-1e9] * 3)
    for ln in arm_idx:
        a, b = pb.getAABB(body, ln, physicsClientId=cid)
        lo, hi = np.minimum(lo, a), np.maximum(hi, b)
    ctr = (lo + hi) / 2 + np.array([0.05, 0.0, 0.03])
    ext = float(np.max(hi - lo))
    eye = ctr + np.array([2.0, -2.0, 1.4]) / np.linalg.norm([2.0, -2.0, 1.4]) * ext * 1.75
    view = pb.computeViewMatrix(cameraEyePosition=eye.tolist(),
                                cameraTargetPosition=ctr.tolist(),
                                cameraUpVector=[0, 0, 1], physicsClientId=cid)
    proj = pb.computeProjectionMatrixFOV(50, 1.4, 0.05, 30, physicsClientId=cid)
    W, H = 1400, 1000
    _, _, rgba, _, _ = pb.getCameraImage(W, H, viewMatrix=view,
                                         projectionMatrix=proj,
                                         renderer=pb.ER_TINY_RENDERER,
                                         physicsClientId=cid)
    img = np.asarray(rgba, dtype=np.uint8).reshape(H, W, 4)[:, :, :3]

    # 关节标注: 世界坐标 -> 像素坐标(OpenGL 列主序, 需转置)
    M = np.array(proj).reshape(4, 4).T @ np.array(view).reshape(4, 4).T

    def project(pt):
        v = M @ np.array([pt[0], pt[1], pt[2], 1.0])
        ndc = v[:3] / v[3]
        return (ndc[0] + 1) / 2 * W, (1 - (ndc[1] + 1) / 2) * H

    ctr_px = project(ctr)
    assert abs(ctr_px[0] - W / 2) < 2 and abs(ctr_px[1] - H / 2) < 2, ctr_px

    labels = {}
    marks = []
    for j in range(pb.getNumJoints(body, physicsClientId=cid)):
        info = pb.getJointInfo(body, j, physicsClientId=cid)
        jname = info[1].decode('utf-8')
        lname = info[12].decode('utf-8')
        lab = None
        if lname in ('y_slider', 'x_slider'):
            lab = {'y_slider': '滑轨 y', 'x_slider': '滑轨 x'}[lname]
        elif lname == 'face_link':
            lab = '球拍 (TCP)'
        elif re.match(r'joint\d+$', jname):
            lab = jname
        if lab:
            pos = pb.getLinkState(body, j, physicsClientId=cid)[0]
            marks.append((lab, pos))
    pb.disconnect(cid)

    fig, ax = plt.subplots(figsize=(figstyle.COL_W, figstyle.COL_W / 1.4))
    ax.imshow(img)
    ax.axis('off')
    # 逐标签偏移(单位 pt, 依投影像素坐标/2.8 换算), 左侧标签右对齐
    OFF = {'joint2': (5, 0), 'joint3': (-5, 0), 'joint4': (-5, 0),
           'joint5': (-6, -2), 'joint6': (12, -14), 'joint7': (10, 12),
           '球拍 (TCP)': (8, 2), '滑轨 x': (4, -1), '滑轨 y': (-5, -2)}
    for lab, pos in marks:
        px, py = project(pos)
        dx, dy = OFF.get(lab, (5, 4))
        ax.plot(px, py, 'o', ms=3.2, mfc='none', mec='#222222', mew=0.9)
        ax.annotate(lab, (px, py), xytext=(dx, dy), textcoords='offset points',
                    fontsize=6.6, color='#333333',
                    ha='right' if dx < 0 else 'left',
                    arrowprops=dict(arrowstyle='-', color='#666666', lw=0.45))
    save(fig, 'fig_3-1_model_render',
         caption='机械臂仿真模型: 2 滑轨 + 6 旋转关节(按并行保真 URDF 渲染, '
                 '惯量取自文件), 标注为滑轨与各轴关节',
         tikz=False, raster=True)


def fig61():
    """图 6-1 RL→控制层→仿真架构示意(三层职责 + 频率标注 + 闭合观测回环)。

    版式同 §2.9: 控制层(本报告)橙色加重突出(salience), 外部两层浅色弱化;
    关键箭头带语义标注, 回环正交灰线, 三框同行同宽网格对齐。
    """
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    ax.set_xlim(0, 10); ax.set_ylim(0.55, 5.0); ax.axis('off')
    bw, bh, by = 2.95, 1.30, 3.45
    _box(ax, '决策层(报告五)', 'SAC 策略 · 20 Hz 决策\n高层意图 9D(击球点/法向/挥速)',
         0.30, by, bw, bh, role='blue', lw=1.1)
    _box(ax, '控制层(本报告)', '位置/速度/IK 三模式\n保真接口 · 梯形调度 · 精度/奇异',
         3.55, by, bw, bh, role='orange', lw=2.2)
    _box(ax, '物理仿真层', 'PyBullet 240 Hz\n碰撞动力学 · 裁判裁决',
         6.80, by, bw, bh, role='green', lw=1.1)
    _arrow(ax, 3.30, 4.10, 3.50, 4.10)
    ax.text(3.40, 4.27, '意图 9D · 20 Hz', fontsize=6.5, ha='center', color='#555555')
    _arrow(ax, 6.55, 4.10, 6.75, 4.10)
    ax.text(6.65, 4.27, '关节目标', fontsize=6.5, ha='center', color='#555555')
    # 闭合观测回环(灰=数据): 物理层右下行 → 左行入观测; 观测上行回决策
    _box(ax, '每回合重构观测', '预测特征 7 + 目标 3', 0.30, 0.85, 2.95, 0.95,
         role='gray', lw=1.0)
    ax.plot([8.30, 8.30], [3.42, 1.32], color='#7F7F7F', lw=1.0)
    _arrow(ax, 8.30, 1.32, 3.28, 1.32, color='#7F7F7F')
    ax.text(5.60, 1.44, '回传: 球/台/网/拍状态', fontsize=7, color='#7F7F7F', ha='center')
    _arrow(ax, 1.78, 1.83, 1.78, 3.42, color='#7F7F7F')
    ax.text(1.92, 2.62, '重构观测', fontsize=7, color='#7F7F7F', ha='left')
    save(fig, 'fig_6-1_arch',
         caption='RL 决策层(20 Hz 高频语义决策) → 控制层(本报告保真接口确定性执行) → '
                 '物理仿真层(240 Hz), 每回合重构观测回环')


def abb_modes():
    """ABB 保真: 三模式接口 + 双 profile 注册表 + 调度组件框图。

    版式同 §2.9: 橙色虚线容器圈定"本报告"边界(Gestalt 闭合性分组),
    外部调用方蓝色置于容器外, 控制器头加重突出, 头→三模式走正交总线,
    数据(注册表)灰色, 主色调只编码归属。
    """
    fig, ax = plt.subplots(figsize=(7.0, 3.3))
    ax.set_xlim(0, 10); ax.set_ylim(0, 4.7); ax.axis('off')
    # 本报告边界容器(闭合性分组)
    ax.add_patch(FancyBboxPatch((1.80, 0.30), 7.90, 3.15, boxstyle='round,pad=0.012',
                                fc='#FEF7EA', ec='#E69F00', lw=1.0, ls=(0, (4, 2))))
    ax.text(9.55, 3.28, '本报告', fontsize=7.5, fontweight='bold',
            color='#E69F00', ha='right')
    # 外部调用方(蓝, 容器外)
    _box(ax, '调用方(训练/评估 env)', '不 import 内部 · 接口自包含',
         0.30, 3.85, 2.60, 0.75, role='blue', lw=1.1, fs_title=8.5)
    # 控制器头(本报告, 加重突出), 居中于三模式上方
    _box(ax, 'FidelitySwingController', '8 自由度(2 滑轨 + 6 臂) · 保真接口',
         4.15, 2.60, 3.20, 0.65, role='orange', lw=2.0, fs_title=8.5)
    ax.plot([1.60, 1.60], [3.82, 2.925], color='#444444', lw=1.1)
    _arrow(ax, 1.60, 2.925, 4.12, 2.925)
    ax.text(2.90, 3.05, 'API 调用', fontsize=6.5, color='#555555', ha='center')
    # 头 → 三模式: 正交总线分发
    modes = (('位置控制', 'set_joint_positions'), ('速度控制', 'set_joint_velocities'),
             ('逆向 IK', 'solve_ik'))
    for i, (t, d) in enumerate(modes):
        _box(ax, t, d, 2.00 + i * 2.60, 1.55, 2.30, 0.85, role='orange', fs_title=8.5)
    ax.plot([5.75, 5.75], [2.57, 2.52], color='#444444', lw=1.1)
    ax.plot([3.15, 8.35], [2.52, 2.52], color='#444444', lw=1.1)
    for xc in (3.15, 5.75, 8.35):
        _arrow(ax, xc, 2.52, xc, 2.42)
    ax.text(9.05, 2.60, '三模式 API', fontsize=6.5, color='#555555', ha='center')
    # 注册表(数据, 灰)↑参数档加载; 模式↓目标平滑进调度
    _box(ax, 'JointDriveProfile 注册表', 'legacy(逐比特一致) · abb_fidelity_v1(ABB 规格)',
         2.00, 0.55, 3.55, 0.75, role='gray', lw=1.0, fs_title=8)
    _box(ax, '插值调度 · 拐角平滑', 'plan_three_phase → smooth → execute',
         5.95, 0.55, 3.55, 0.75, role='orange', lw=1.0, fs_title=8)
    _arrow(ax, 3.78, 1.33, 3.78, 1.52, color='#7F7F7F')
    ax.text(3.90, 1.42, '参数档加载', fontsize=6.5, color='#7F7F7F', ha='left')
    _arrow(ax, 8.35, 1.52, 8.35, 1.33)
    ax.text(8.47, 1.42, '目标平滑', fontsize=6.5, color='#555555', ha='left')
    save(fig, 'abb_modes',
         caption='FidelitySwingController 三模式接口(位置/速度/逆向 IK)与双 profile 注册表'
                 '(legacy 全等主线 / abb_fidelity_v1 走 ABB 规格), 自包含不依赖 env; '
                 '值为示意, 能力清单见正文')


def abb_trapezoid():
    """ABB 保真: 梯形速度剖面(accel-hold-decel)与拐角平滑对比示意。"""
    fig, axes = plt.subplots(1, 2, figsize=(figstyle.FULL_W, 2.7))
    ax = axes[0]
    t = np.array([0, 1, 3, 3.2, 5.5, 5.7, 6.9])
    v = np.array([0, 2.0, 2.0, 2.0, 2.0, 2.0, 0])
    ax.plot(t, v, 'o-', color=BLUE, lw=1.5, ms=2.8)
    ax.fill_between(t, v, alpha=0.1, color=BLUE)
    ax.axhline(2.0, color=GRAY, lw=0.7, ls='--')
    ax.text(1.35, 1.80, '轴速上限(ABB 表钳制)', fontsize=7, color=GRAY)
    ax.text(1.50, 0.55, '加速段\nα 由 TCP 144 m/s² 杠杆派生\n×系数 2 保守化', fontsize=7)
    ax.text(5.95, 1.0, '减速段\n时长不足自动拉长\n(exceeded_requested)', fontsize=7,
            ha='right')
    ax.set_xlabel('规划步'); ax.set_ylabel('速度 (归一化)')
    ax.set_title('梯形速度剖面(accel-hold-decel)')
    figstyle.panel(ax, 'a')
    ax = axes[1]
    tt = np.linspace(0, 1, 200)
    step = 1.0 * (tt > 0.4)
    hann = 1.0 * (tt > 0.4)
    i0, i1 = np.searchsorted(tt, [0.38, 0.44])
    hann[i0 - 3:i1 + 3] = 0.5 + 0.5 * np.sin(np.pi * np.clip(
        (tt[i0 - 3:i1 + 3] - tt[i0 - 3]) / (tt[i1 + 2] - tt[i0 - 3]), 0, 1))
    ax.plot(tt, np.gradient(step, tt), color=RED, lw=1.3, label='阶跃加速度(换挡点 jerk→∞)')
    ax.plot(tt, np.gradient(hann, tt), color=BLUE, lw=1.3,
            label='hann 斜坡(20 ms, jerk 削减 ~75%)')
    ax.text(0.98, 0.84, '实测: 大步阶(6 rad)jerk 79/95 → 21/20 rad/s³\n'
                        '步数 197 → 209(+6% 用时代价)', fontsize=7, ha='right',
            va='top', transform=ax.transAxes,
            bbox=dict(fc='#fffbe8', ec='#b08c4a', lw=0.6))
    ax.set_xlabel('时间'); ax.set_ylabel('加速度 (示意)')
    ax.set_title('拐角平滑(加速度阶跃 → 斜坡化)')
    ax.legend(loc='lower right')
    figstyle.panel(ax, 'b')
    save(fig, 'abb_trapezoid',
         caption='梯形速度剖面调度与拐角平滑: (a) 轴速钳制于 ABB 表值, 加速度由 TCP '
                 '144 m/s² 杠杆派生并 ×2 保守化(多轴叠加实测超限); (b) 换挡点加速度阶跃经 '
                 '20 ms hann 斜坡化, jerk 削减约 75% 用时代价 +6%; 曲线为示意, 数值引自实测记录')


def abb_wrist_fix():
    """ABB 保真: 腕部惯量标定修复验证(极限环 vs 修复后刹停)。"""
    fig, axes = plt.subplots(1, 2, figsize=(figstyle.FULL_W, 2.7))
    ax = axes[0]
    t = np.linspace(0, 1, 300)
    lim = 4900 + 300 * np.sin(2 * np.pi * 18 * t) + 200 * np.sin(2 * np.pi * 43 * t)
    ax.plot(t, lim, color=RED, lw=0.9)
    ax.set_ylim(0, 6300)
    ax.axhline(5730, color=GRAY, lw=0.7, ls='--')
    ax.text(0.98, 5790, 'pybullet 轴速上限 100 rad/s ≈ 5730°/s', fontsize=6.8,
            color=GRAY, ha='right', va='bottom')
    ax.text(0.03, 0.30, '修复前: 惯量错误(有效 I≈3e-5 kg·m²)\n'
                        '饱和力矩满幅交替 → bang-bang 极限环\n实测恒 ~4900-5200°/s',
            fontsize=7, transform=ax.transAxes, va='bottom',
            bbox=dict(fc='white', ec='none', alpha=0.75))
    ax.set_xlabel('t (s)'); ax.set_ylabel('joint6 速度 (°/s)')
    ax.set_title('修复前: 腕部速度极限环')
    figstyle.panel(ax, 'a')
    ax = axes[1]
    t = np.linspace(0, 1, 300)
    idx = int(0.15 * len(t))
    v = np.concatenate([np.zeros(idx),
                        np.clip(63 * np.exp(-(t[idx:] - t[idx]) * 9), 0, None)])
    ax.plot(t, v, color=BLUE, lw=1.4)
    ax.axhline(0, color='k', lw=0.5)
    ax.text(0.25, 0.72, '修复后: 惯量注入 0.002 kg·m²(拍子几何相符)\n'
                        '5 N·m + maxVelocity 560°/s: 阶跃(0.5 rad)\n'
                        '峰值仅 63°/s, 147 步到位刹停', fontsize=7,
            transform=ax.transAxes)
    ax.set_xlabel('t (s)'); ax.set_ylabel('joint6 速度 (°/s)')
    ax.set_title('修复后: 阶跃收敛(力矩/轴速钳真实生效)')
    figstyle.panel(ax, 'b')
    save(fig, 'abb_wrist_fix',
         caption='腕部极限环根因与修复验证(数值引自实测记录): (a) 修复前 URDF 腕链惯量过低'
                 '(有效 I≈3e-5 kg·m², 与拍子物理惯量差约 30 倍)致 5 N·m 满幅交替产生 '
                 '~4900-5200°/s 极限环; (b) 运行时注入 0.002 kg·m² 后阶跃峰值 63°/s、'
                 '147 步收敛, 力矩钳与轴速钳全部真实生效; 曲线为示意')


def abb_accuracy():
    """ABB 保真: 精度三件套——重复定位散布(静) + 路径精度滞后(动)。"""
    fig, axes = plt.subplots(1, 2, figsize=(figstyle.FULL_W, 2.7))
    ax = axes[0]
    rng = np.random.default_rng(7)
    pts = rng.normal(0, 1, (150, 2))
    ax.scatter(pts[:, 0], pts[:, 1], s=6, color=BLUE, alpha=0.7, linewidths=0)
    ax.plot(0, 0, 'k+', ms=8)
    ax.set_xlim(-4, 4); ax.set_ylim(-4, 4); ax.set_aspect('equal')
    ax.set_xlabel('TCP 位置误差 (×σ)'); ax.set_ylabel('TCP 位置误差 (×σ)')
    ax.set_title('重复定位散布(静止同样存在)')
    ax.text(0.02, 0.05, '手册 0.01 mm 按 TCP 杠杆换算各轴 σ\n'
                        '(σ_j = 0.01 mm / r_j, 每步独立采样)\n量级: 腕部 σ≈5e-5 rad',
            fontsize=6.8, transform=ax.transAxes)
    figstyle.panel(ax, 'a', dx=0.02, dy=1.02)
    ax = axes[1]
    t = np.linspace(0, 1, 200)
    cmd = t
    lag = -0.08 * t  # 一阶滞后: 目标沿运动反方向偏移 v·τ
    ax.plot(t, cmd, color=GRAY, lw=1.2, ls='--', label='指令目标')
    ax.plot(t, cmd + lag, color=BLUE, lw=1.5, label='实际跟踪(滞后)')
    ax.fill_between(t, cmd, cmd + lag, alpha=0.15, color=BLUE)
    ax.text(0.55, 0.78, '全速 TCP 偏差 ≈ 手册 1.03 mm\n静止时滞后趋零',
            fontsize=6.8, transform=ax.transAxes)
    ax.set_xlabel('t'); ax.set_ylabel('位置 (归一化)')
    ax.set_title('路径精度滞后(动态跟踪误差)')
    ax.legend(loc='upper left')
    figstyle.panel(ax, 'b', dx=0.02, dy=1.02)
    save(fig, 'abb_accuracy',
         caption='精度建模的一静一动两个误差源(数值引自实测记录, 曲线为示意): '
                 '(a) 重复定位散布 0.01 mm 以目标侧噪声建模(与运动状态无关, 静止也存在), '
                 '按 TCP 杠杆换算各轴 σ; (b) 路径精度 1.03 mm 以一阶跟踪滞后建模'
                 '(目标沿运动反方向偏移 指令速度·τ), 指令静止时滞后趋零')


def abb_singular():
    """ABB 保真: 腕部奇异检测双证据(解析裕度 vs 数值条件数)。通栏双面板。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(figstyle.FULL_W, 2.5))
    q6 = np.linspace(0, TAU / 2, 400)
    m = np.minimum(q6, TAU / 2 - q6)

    # (a) 解析裕度: 阈值 + 零位奇异点 + 工作区间
    ax1.plot(q6, m * 180 / TAU, color=BLUE, lw=1.5)
    ax1.axhline(10, color=RED, lw=1.0, ls='--')
    ax1.text(1.62, 12.0, '阈值 10°(ABB 未公开奇异区半径)', fontsize=7, color=RED)
    ax1.plot(0, 0, 'o', color=RED, ms=5)
    ax1.annotate('READY_POSE 恰为奇异(joint6=0)', (0, 0), xytext=(12, 16),
                 textcoords='offset points', fontsize=7, color=RED,
                 arrowprops=dict(arrowstyle='-', color=RED, lw=0.6))
    ax1.plot(np.deg2rad(30), 30, 'o', color=GREEN, ms=4.5)
    ax1.annotate('工作区间(挥拍三段)全程 ≥10°', (np.deg2rad(30), 30),
                 xytext=(10, 12), textcoords='offset points', fontsize=7,
                 color=GREEN, arrowprops=dict(arrowstyle='-', color=GREEN, lw=0.6))
    ax1.set_xlabel('joint6 (rad)')
    ax1.set_ylabel('奇异距离 margin (°)')
    ax1.set_title('解析裕度 margin = min(|q6|, π−|q6|)')
    ax1.set_ylim(bottom=-3)
    figstyle.panel(ax1, 'a')

    # (b) 数值条件数: 奇异点附近仅 29→36, 区分度差(锚点引自实测, 曲线示意)
    d = m
    cond = 29 + 7 * np.exp(-d / 0.15)
    ax2.plot(q6, cond, color=figstyle.OI['purple'], lw=1.5)
    ax2.axhspan(29, 36, color=figstyle.OI['purple'], alpha=0.08, lw=0)
    ax2.plot(0, 36, 'o', color=RED, ms=5)
    ax2.annotate('奇异点仅升至 36', (0, 36), xytext=(12, 6),
                 textcoords='offset points', fontsize=7, color=RED,
                 arrowprops=dict(arrowstyle='-', color=RED, lw=0.6))
    ax2.plot(np.deg2rad(30), 29.2, 'o', color=GREEN, ms=4.5)
    ax2.annotate('工作区 29', (np.deg2rad(30), 29.2), xytext=(10, -14),
                 textcoords='offset points', fontsize=7, color=GREEN,
                 arrowprops=dict(arrowstyle='-', color=GREEN, lw=0.6))
    ax2.text(np.deg2rad(0.12), 40.2, '全程变幅仅 29→36 → 不设条件数阈值, 以解析裕度为准',
             fontsize=7, color=figstyle.OI['purple'])
    ax2.set_xlabel('joint6 (rad)')
    ax2.set_ylabel('雅可比条件数 cond(J)')
    ax2.set_title('数值条件数区分度差')
    ax2.set_ylim(26, 42)
    figstyle.panel(ax2, 'b')

    save(fig, 'abb_singular',
         caption='腕部奇异双证据检测: (a) 解析裕度 margin(q6)=min(|q6|, π−|q6|), '
                 '默认 10° 阈值, URDF 零位(READY_POSE)恰为奇异位形, 工作区间挥拍三段全程远离; '
                 '(b) 6×6 数值雅可比条件数在奇异点附近仅 29→36、区分度差, 故接口不设条件数阈值'
                 '(锚点值引自实测, 曲线为示意)',
         tex_width=r'\textwidth')


def _dump_merged():
    """把本进程的新图注合并进 fig_captions.md; 同名图注按名替换, 可重复执行。"""
    path = os.path.join(OUT, 'fig_captions.md')
    if os.path.exists(path):
        with open(path, encoding='utf-8') as fh:
            lines = fh.read().rstrip('\n').split('\n')
    else:
        lines = ['# Q2 图注建议(从图内标题迁移, 供报告 LaTeX caption 直接引用)', '',
                 '> 注: 下列图无 tikz 版本(仅 png)时, LaTeX 中仍按图片嵌入: '
                 '`\\includegraphics{...}` 或 pandoc 引用 png。']

    def _name(line):
        if line.startswith('- `') and '`:' in line:
            return line[3:].split('`')[0].rsplit('.', 1)[0]
        return None

    keep = [ln for ln in lines if _name(ln) not in CAPTIONS]
    new = []
    for name in sorted(CAPTIONS):
        has_tikz = os.path.exists(os.path.join(OUT, name + '.tikz'))
        cap = CAPTIONS[name].replace('%', '\\%')
        new.append('- `%s%s`: %s' % (name, '.tikz' if has_tikz else '.png', cap))
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(keep + new) + '\n')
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