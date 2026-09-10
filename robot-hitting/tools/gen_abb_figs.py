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
from matplotlib.ticker import MaxNLocator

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
    _box(ax, '阶段三 控制器特性校准', 'ABB IRB 1100 规格基准\n调度 · 摩擦 · 精度 · 奇异', 6.80, by, bw, bh)
    _arrow(ax, 3.30, 3.20, 3.50, 3.20)
    _arrow(ax, 6.55, 3.20, 6.75, 3.20)
    # RL 决策层(外部, 蓝): 阶段三 底部正交下行接入
    _box(ax, 'RL 决策层(报告五)', '按真机规格校准的执行通道', 3.50, 0.70, 3.05, 0.95, role='blue', lw=1.1)
    ax.plot([8.30, 8.30], [2.52, 1.18], color=BLUE, lw=1.1)
    _arrow(ax, 8.30, 1.18, 6.58, 1.18, color=BLUE)
    ax.text(7.45, 1.30, '校准接口底座', fontsize=7, color=BLUE, ha='center')
    ax.text(5.00, 0.22, '校准接口为调整/改写训练环境提供自包含底座',
            fontsize=7.5, color='#777777', ha='center')
    save(fig, 'fig_2-1_roadmap',
         caption='三阶段研究路径: 系统建模与控制基础, 三层控制方案, '
                 '以 ABB IRB 1100 规格为基准的控制器特性校准, 为报告五 RL 决策层提供按真机规格校准的执行通道')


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
         caption='机械臂仿真模型: 2 滑轨 + 6 旋转关节(按并行标定 URDF 渲染, '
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
    _box(ax, '控制层(本报告)', '位置/速度/IK 三模式\n校准接口 · 梯形调度 · 精度/奇异',
         3.55, by, bw, bh, role='orange', lw=2.2)
    _box(ax, '物理仿真层', 'PyBullet 240 Hz\n碰撞动力学 · 裁判裁决',
         6.80, by, bw, bh, role='green', lw=1.1)
    _arrow(ax, 3.30, 4.10, 3.50, 4.10)
    # 框间缝仅 0.30 单位(约 15pt), 横排标签必压两侧圆角框边: 移到框顶上方净空带
    ax.text(3.40, 4.82, '意图 9D · 20 Hz', fontsize=6.5, ha='center', va='bottom',
            color='#555555')
    _arrow(ax, 6.55, 4.10, 6.75, 4.10)
    ax.text(6.65, 4.82, '关节目标', fontsize=6.5, ha='center', va='bottom',
            color='#555555')
    # 闭合观测回环(灰=数据): 物理层右下行 → 左行入观测; 观测上行回决策
    _box(ax, '每回合重构观测', '预测特征 7 + 目标 3', 0.30, 0.85, 2.95, 0.95,
         role='gray', lw=1.0)
    ax.plot([8.30, 8.30], [3.42, 1.32], color='#7F7F7F', lw=1.0)
    _arrow(ax, 8.30, 1.32, 3.28, 1.32, color='#7F7F7F')
    ax.text(5.60, 1.44, '回传: 球/台/网/拍状态', fontsize=7, color='#7F7F7F', ha='center')
    _arrow(ax, 1.78, 1.83, 1.78, 3.42, color='#7F7F7F')
    ax.text(1.92, 2.62, '重构观测', fontsize=7, color='#7F7F7F', ha='left')
    save(fig, 'fig_6-1_arch',
         caption='RL 决策层(20 Hz 高频决策) → 控制层(本报告校准接口确定性执行) → '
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
    _box(ax, '调用方(训练/评估环境)', '仅经公开接口调用 · 接口自包含',
         0.30, 3.85, 2.60, 0.75, role='blue', lw=1.1, fs_title=8.5)
    # 控制器头(本报告, 加重突出), 居中于三模式上方
    _box(ax, '校准挥拍控制器', '8 自由度(2 滑轨 + 6 臂) · 校准接口',
         4.15, 2.60, 3.20, 0.65, role='orange', lw=2.0, fs_title=8.5)
    ax.plot([1.60, 1.60], [3.82, 2.925], color='#444444', lw=1.1)
    _arrow(ax, 1.60, 2.925, 4.12, 2.925)
    ax.text(2.90, 3.05, '接口调用', fontsize=6.5, color='#555555', ha='center')
    # 头 → 三模式: 正交总线分发
    modes = (('位置控制', '逐轴位置目标'), ('速度控制', '逐轴速度目标'),
             ('逆向 IK', '拍心位姿求关节角'))
    for i, (t, d) in enumerate(modes):
        _box(ax, t, d, 2.00 + i * 2.60, 1.55, 2.30, 0.85, role='orange', fs_title=8.5)
    ax.plot([5.75, 5.75], [2.57, 2.52], color='#444444', lw=1.1)
    ax.plot([3.15, 8.35], [2.52, 2.52], color='#444444', lw=1.1)
    for xc in (3.15, 5.75, 8.35):
        _arrow(ax, xc, 2.52, xc, 2.42)
    ax.text(9.05, 2.60, '三种模式', fontsize=6.5, color='#555555', ha='center')
    # 双参数档(数据, 灰)↑参数档加载; 模式↓目标平滑进调度
    _box(ax, '双参数档', '基线档(与既有一致) · 规格档(ABB 规格)',
         2.00, 0.55, 3.55, 0.75, role='gray', lw=1.0, fs_title=8)
    _box(ax, '插值调度 · 拐角平滑', '三段规划 → 平滑 → 执行',
         5.95, 0.55, 3.55, 0.75, role='orange', lw=1.0, fs_title=8)
    _arrow(ax, 3.78, 1.33, 3.78, 1.52, color='#7F7F7F')
    ax.text(3.90, 1.42, '参数档加载', fontsize=6.5, color='#7F7F7F', ha='left')
    _arrow(ax, 8.35, 1.52, 8.35, 1.33)
    ax.text(8.47, 1.42, '目标平滑', fontsize=6.5, color='#555555', ha='left')
    save(fig, 'abb_modes',
         caption='校准挥拍控制器三模式接口(位置/速度/逆向 IK)与双参数档'
                 '(基线档与既有一致 / 规格档走 ABB 规格), 自包含、可独立使用; '
                 '值为示意, 能力清单见正文')


def abb_trapezoid():
    """ABB 保真: 梯形速度剖面(accel-hold-decel)与拐角平滑对比示意。单栏横排两联。

    压缩口径: 面板标题收短(accel-hold-decel/阶跃→斜坡化承图注), 面板内注释
    重绕为窄短行(公式与量纲承图注), 刻度疏化, 固定边距保两绘图区等宽。
    """
    fig, axes = plt.subplots(1, 2, figsize=(figstyle.COL_W, 2.6))
    ax = axes[0]
    t = np.array([0, 1, 3, 3.2, 5.5, 5.7, 6.9])
    v = np.array([0, 2.0, 2.0, 2.0, 2.0, 2.0, 0])
    ax.plot(t, v, 'o-', color=BLUE, lw=1.5, ms=2.8)
    ax.fill_between(t, v, alpha=0.1, color=BLUE)
    ax.axhline(2.0, color=GRAY, lw=0.7, ls='--')
    # 表值归属/派生公式/自动拉长均在图注, 图内只留三处短注
    ax.text(1.30, 1.76, '轴速上限', fontsize=7, color=GRAY)
    ax.text(1.50, 0.40, '加速段\nα=144/(2r)', fontsize=7)
    ax.text(6.05, 1.30, '减速段\n(时长不足\n自动拉长)', fontsize=7, ha='right',
            va='top')
    ax.set_xlabel('规划步')
    ax.set_ylabel('速度 (归一化)')
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.set_ylim(-0.08, 2.25)
    ax.set_title('梯形速度剖面')
    figstyle.panel(ax, 'a')
    ax = axes[1]
    tt = np.linspace(0, 1, 200)
    # 瞬变取 t=0.25(示意曲线, 时刻无语义约束): 竖段挪左后, 右半幅整块净空
    # 容纳图例; 实测数值批注框按审稿批注删除(正文 6.2 与图注已载)
    step = 1.0 * (tt > 0.25)
    hann = 1.0 * (tt > 0.25)
    i0, i1 = np.searchsorted(tt, [0.23, 0.29])
    hann[i0 - 3:i1 + 3] = 0.5 + 0.5 * np.sin(np.pi * np.clip(
        (tt[i0 - 3:i1 + 3] - tt[i0 - 3]) / (tt[i1 + 2] - tt[i0 - 3]), 0, 1))
    # 图例置右中净空带
    ax.plot(tt, np.gradient(step, tt), color=RED, lw=1.3, label='阶跃加速度')
    ax.plot(tt, np.gradient(hann, tt), color=BLUE, lw=1.3, label='汉宁窗斜坡')
    ax.set_xlabel('时间')
    ax.set_ylabel('加速度 (示意)')
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.set_title('拐角平滑')
    figstyle.legend(ax, loc='center right', fontsize=6.2, handlelength=1.2)
    figstyle.panel(ax, 'b')
    fig.subplots_adjust(left=0.15, right=0.985, bottom=0.26, top=0.86, wspace=0.36)
    save(fig, 'abb_trapezoid',
         caption='梯形速度剖面调度与拐角平滑: (a) accel-hold-decel 三段剖面(纵轴为'
                 '归一化速度), 轴速限制于 ABB 表值, 加速度由 TCP 144 m/s² 杠杆派生并取'
                 '保守系数 2(对照档多轴叠加复测 188.3 m/s² 超手册值), 减速段时长不足'
                 '自动拉长(exceeded_requested); (b) 换挡点加速度阶跃经 20 ms 汉宁窗'
                 '斜坡化(纵轴为示意加速度), 实测 jerk 峰值 79.4/94.7 降至 '
                 '20.9/20.1 rad/s³(削减约 75%), 用时代价 +6%; 曲线为示意, 数值引自实测记录',
         tex_width=r'\columnwidth', tight=False)


def abb_wrist_fix():
    """ABB 保真: 腕部惯量标定修复验证(极限环 vs 修复后刹停)。单栏横排两联。

    压缩口径: 标题收短(钳位细节承图注), 轴速上限注收短(100 rad/s 换算承图注),
    面板内参数注重绕窄短行, 刻度疏化, 固定边距保两绘图区等宽。
    """
    fig, axes = plt.subplots(1, 2, figsize=(figstyle.COL_W, 2.6))
    ax = axes[0]
    t = np.linspace(0, 1, 300)
    lim = 4900 + 300 * np.sin(2 * np.pi * 18 * t) + 200 * np.sin(2 * np.pi * 43 * t)
    ax.plot(t, lim, color=RED, lw=0.9)
    ax.set_ylim(0, 6300)
    ax.axhline(5730, color=GRAY, lw=0.7, ls='--')
    ax.text(0.98, 5790, '轴速上限 ≈5730°/s', fontsize=6.6,
            color=GRAY, ha='right', va='bottom')
    # 面板内参数注块按审稿批注删除(成因与形态图注已载)
    ax.set_xlabel('t (s)')
    ax.set_ylabel('joint6 速度 (°/s)')
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.set_title('修复前: 速度极限环')
    figstyle.panel(ax, 'a')
    ax = axes[1]
    t = np.linspace(0, 1, 300)
    idx = int(0.15 * len(t))
    v = np.concatenate([np.zeros(idx),
                        np.clip(63 * np.exp(-(t[idx:] - t[idx]) * 9), 0, None)])
    ax.plot(t, v, color=BLUE, lw=1.4)
    ax.axhline(0, color='k', lw=0.5)
    # 面板内参数注块按审稿批注删除(图注与正文已载), 两联退化为纯曲线
    ax.set_xlabel('t (s)')
    ax.set_ylabel('joint6 速度 (°/s)')
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.set_title('修复后: 阶跃收敛')
    figstyle.panel(ax, 'b')
    fig.subplots_adjust(left=0.16, right=0.985, bottom=0.26, top=0.86, wspace=0.36)
    save(fig, 'abb_wrist_fix',
         caption='腕部力矩饱和形态与惯量标定验证示意(曲线为示意, 纵轴为 joint6 速度, '
                 '°/s): (a) 小惯量下力矩限幅位置环的继电式交替形态, 虚线为 pybullet '
                 '轴速上限 100 rad/s(≈5730°/s); (b) 惯量标定后阶跃的平滑收敛; '
                 '有效惯量与整定步数的定量指标以正文惯量实验与阶跃复测数据为准',
         tex_width=r'\columnwidth', tight=False)


def abb_accuracy():
    """ABB 保真: 路径精度滞后建模(单栏单面板)。"""
    fig, ax = plt.subplots(figsize=(figstyle.COL_W, 2.6))
    t = np.linspace(0, 1, 200)
    cmd = t
    lag = -0.08 * t  # 一阶滞后: 目标沿运动反方向偏移 v·τ
    ax.plot(t, cmd, color=GRAY, lw=1.2, ls='--', label='指令目标')
    ax.plot(t, cmd + lag, color=BLUE, lw=1.5, label='实际跟踪(滞后)')
    ax.fill_between(t, cmd, cmd + lag, alpha=0.15, color=BLUE)
    # 对角指令线 y=x 穿越中部: 注释移到右下角滞后曲线(蓝)以下的净空
    ax.text(0.97, 0.05, '全速 TCP 偏差 ≈ 手册 1.03 mm\n静止时滞后趋零',
            fontsize=7, transform=ax.transAxes, ha='right', va='bottom')
    ax.set_xlabel('t')
    ax.set_ylabel('位置 (归一化)')
    ax.legend(loc='upper left')
    save(fig, 'abb_accuracy',
         caption='路径精度滞后建模(数值引自实测记录, 曲线为示意): 路径精度 1.03 mm '
                 '以一阶跟踪滞后建模(目标沿运动反方向偏移 指令速度·τ), 指令静止时滞后趋零; '
                 '重复定位散布 0.01 mm 以目标侧噪声建模, 与运动状态无关(见正文)')


def abb_singular():
    """ABB 保真: 腕部奇异解析裕度检测(单栏单面板)。"""
    fig, ax1 = plt.subplots(figsize=(figstyle.COL_W, 2.6))
    q6 = np.linspace(0, TAU / 2, 400)
    m = np.minimum(q6, TAU / 2 - q6)

    ax1.plot(q6, m * 180 / TAU, color=BLUE, lw=1.5)
    ax1.axhline(10, color=RED, lw=1.0, ls='--')
    # ∧ 曲线顶满图框且对角横穿, 框内大块注记无处安放: 阈值注贴顶右、
    # 零位注移左上两行、绿注贴底左(避 10° 阈值线与底轴); 条件数数字
    # 正文 6.5 与图注均已载, 不再入图
    ax1.text(3.28, 46.5, '阈值 10°\n(ABB 未公开)', fontsize=7, color=RED,
             ha='right', va='top')
    ax1.plot(0, 0, 'o', color=RED, ms=5)
    ax1.annotate('模型零位恰为奇异\n(joint6=0)', (0, 0), xytext=(0.14, 86),
                 textcoords='data', fontsize=7, color=RED, ha='left', va='top',
                 arrowprops=dict(arrowstyle='-', color=RED, lw=0.6))
    ax1.plot(np.deg2rad(30), 30, 'o', color=GREEN, ms=4.5)
    ax1.annotate('三段全程 ≥10°', (np.deg2rad(30), 30),
                 xytext=(1.35, 14), textcoords='data', fontsize=7,
                 color=GREEN, ha='left', va='bottom',
                 arrowprops=dict(arrowstyle='-', color=GREEN, lw=0.6))
    ax1.set_xlabel('joint6 (rad)')
    ax1.set_ylabel('奇异距离 margin (°)')
    ax1.set_ylim(bottom=-3)

    save(fig, 'abb_singular',
         caption='腕部奇异解析裕度检测: margin(q6)=min(|q6|, π−|q6|), 默认 10° 阈值, '
                 '模型零位(预定义初始位形)恰为奇异位形, 工作区间挥拍三段全程远离; '
                 '6×6 雅可比条件数在奇异位形达 10⁶ 量级、挥拍位形 15–28, 与解析裕度相互印证'
                 '(标注值引自实测, 曲线为示意)', tex_width=r'\columnwidth')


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