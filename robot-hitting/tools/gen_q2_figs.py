"""Q2 报告插图生成: 图 4-1/4-2/5-1..5-6(实验数据图)。

数据: data/q2/*.npz(各 q2_exp_*.py 输出); 输出: docs/q2_figs/ 下双格式:
  *.png(200dpi, markdown 预览用) + *.tikz(UTF-8, LaTeX 矢量嵌入, caption 见 fig_captions.md)。
tikz 管线依赖 tools/tikz_compat.py 兼容层(mpl 3.11 × tikzplotlib 0.10.1)。
3D 图(如 fig55) tikzplotlib 不支持, 自动降级为仅 png。
"""
import os
import re

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

import tikz_compat  # noqa: F401  必须先于 tikzplotlib import
import tikzplotlib

import figstyle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data', 'q2')
OUT = os.path.join(ROOT, 'docs', 'q2_figs')
os.makedirs(OUT, exist_ok=True)

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
figstyle.apply()  # 期刊风格: 双栏尺寸口径, 去顶右脊线, 浅网格, 7-9pt 字号

JT = ['y_slide', 'x_slide', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6', 'joint7']
ARM = [2, 3, 4, 5, 6, 7]

CAPTIONS = {}


def load(name):
    return np.load(os.path.join(DATA, name), allow_pickle=True)


def _esc_underscore(s):
    """文本内裸下划线/百分号转义 \\_ \\%, $..$ 内的数学下标保持不动。"""
    out, in_math, esc = [], False, False
    for ch in s:
        if esc:
            out.append(ch)
            esc = False
        elif ch == '\\':
            out.append(ch)
            esc = True
        elif ch == '$':
            in_math = not in_math
            out.append(ch)
        elif ch in '_%' and not in_math:
            out.append('\\' + ch)
        else:
            out.append(ch)
    return ''.join(out)


def _clean_tikz(path):
    """修 tikzplotlib 0.10.1 输出 bug:
    1. log 轴生成 pgfplots 不存在的 minor xticklabels/yticklabels 键 -> 整键删除,
       删除多行值时须吞掉值尾换行, 否则与前一行拼出空行(触发 Runaway);
    2. axis 选项区内的空行 -> 删除(pgfplots 不接受, 触发 Paragraph ended);
    3. node 文本/label 内裸下划线(TABLE_ARM 等) -> \\_, 否则 Missing $。
    """
    with open(path, encoding='utf-8') as fh:
        t = fh.read()

    def drop_axis_blank(t):
        start = t.find('[')
        if start < 0:
            return t
        depth, j = 1, start + 1
        seg = []
        while j < len(t) and depth:
            ch = t[j]
            if ch == '[':
                depth += 1
            elif ch == ']':
                depth -= 1
            if depth == 0:
                break
            seg.append(ch)
            j += 1
        body = re.sub(r'\n\s*\n', '\n', ''.join(seg))
        return t[:start] + '[' + body + t[j:]

    def drop_key(t, key):
        out, i, n = [], 0, len(t)
        pat = key + '='
        while True:
            j = t.find(pat, i)
            if j < 0:
                out.append(t[i:])
                break
            out.append(t[i:j])
            k = j + len(pat)
            if k < n and t[k] == '{':
                depth, k = 1, k + 1
                while k < n and depth:
                    if t[k] == '{':
                        depth += 1
                    elif t[k] == '}':
                        depth -= 1
                    k += 1
                i = k
            else:
                k2 = t.find(',', k)
                i = k2 + 1 if k2 >= 0 else n
            while i < n and t[i] in ', \n':
                i += 1
        return ''.join(out)

    for key in ('minor xticklabels', 'minor yticklabels'):
        t = drop_key(t, key)
    t = drop_axis_blank(t)
    t = _escape_text_underscore(t)
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write(t)


def _escape_text_underscore(t):
    """node 文本( ]{...}; )与 label/ticklabels 值内的裸 _/% -> 转义。
    node 文本可跨行, 须全文级匹配(re.S); addplot graphics 文件名行跳过
    (_ 在 includegraphics 路径中无需转义)。"""
    t = re.sub(r'(\])\{([^}]*)\}',
               lambda m: m.group(1) + '{' + _esc_underscore(m.group(2)) + '}', t,
               flags=re.S)
    t = re.sub(r'((?:x|y)?label|ticklabels|title)=\{([^}]*)\}',
               lambda m: m.group(1) + '={' + _esc_underscore(m.group(2)) + '}', t,
               flags=re.S)
    out = []
    for ln in t.split('\n'):
        if re.search(r'\\addplot\b.*\bgraphics\b', ln):
            out.append(ln)
            continue
        ln = re.sub(r'((?:x|y)?label|ticklabels|title)=\{([^}\n]*)\}',
                    lambda m: m.group(1) + '={' + _esc_underscore(m.group(2)) + '}',
                    ln)
        ln = re.sub(r'\\addlegendentry\{([^}\n]*)\}',
                    lambda m: r'\addlegendentry{' + _esc_underscore(m.group(1)) + '}',
                    ln)
        out.append(ln)
    return '\n'.join(out)


def save(fig, name, caption=None, tikz=True, tex_width=r'\textwidth', raster=False,
         tight=True):
    # tight=False: 单栏横排多联用固定边距(subplots_adjust), 两面板绘图区矩形
    # 等宽等高由构造保证(面板对齐门 1.5pt 容差), 不受左右装饰宽度差影响
    if tight:
        fig.tight_layout()
    fig.savefig(os.path.join(OUT, name + '.png'), bbox_inches='tight', dpi=300)
    if not raster:
        # 矢量版: LaTeX 管线嵌 PDF(文字矢量可缩放); png 留作通用引用与 fallback
        fig.savefig(os.path.join(OUT, name + '.pdf'), bbox_inches='tight')
    if tikz:
        try:
            tikz_compat.downsample(fig)  # 抽稀数据点, 防 pgfplots 表格撑爆 TeX 内存
            w, h = fig.get_size_inches()
            tikzplotlib.save(os.path.join(OUT, name + '.tikz'),
                             axis_width=tex_width,
                             axis_height=r'%.3f\textwidth' % (h / w),
                             encoding='utf-8')
            _clean_tikz(os.path.join(OUT, name + '.tikz'))
        except Exception as ex:
            print(f'  [tikz skip {name}] {type(ex).__name__}: {ex}')
            _p = os.path.join(OUT, name + '.tikz')
            if os.path.exists(_p):
                os.remove(_p)
    if caption is not None:
        CAPTIONS[name] = caption
    plt.close(fig)
    print('saved', name)


def dump_captions():
    if not CAPTIONS:
        return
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
    md = []
    for name in sorted(CAPTIONS):
        has_tikz = os.path.exists(os.path.join(OUT, name + '.tikz'))
        cap = CAPTIONS[name].replace('%', '\\%')
        md.append('- `%s%s`: %s' % (name, '.tikz' if has_tikz else '.png', cap))
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(keep + md) + '\n')
    print('captions ->', path)


def fig41():
    """图 4-1 相位图序列: joint5 外环三档(Kp<Ku 收敛 / Kp≈Ku 近临界 / 整定后)。"""
    m = load('pos_phase.npz')
    ph = m['phase']
    tags = ['Kp=0.5Ku(收敛)', 'Kp≈Ku(近临界)', '整定后(快速收敛)']
    fig, axes = plt.subplots(1, 3, figsize=(figstyle.FULL_W, 2.1), sharey=True)
    for ax, data, t, tag in zip(axes, ph, tags, 'abc'):
        ax.plot(data[:, 0], data[:, 1], lw=0.9, color=figstyle.BLUE)
        ax.plot(0, 0, 'k+', ms=7)
        ax.set_title(t)
        ax.set_xlabel('关节位置 q (rad)')
        figstyle.panel(ax, tag)
    axes[0].set_ylabel(r'关节速度 $\dot q$ (rad/s)')
    save(fig, 'fig_4-1_phase',
         caption='位置环外环整定相位图(joint5, 1ms 子步): (a) %s; (b) %s; (c) %s'
                 % tuple(tags))


def fig42():
    """图 4-2 静态平衡力矩 vs 关节位形(单栏, 线端直标)。"""
    m = load('pos_torque.npz')
    sweep, tq = m['sweep'], m['torque']
    fig, ax = plt.subplots(figsize=(figstyle.COL_W, 2.6))
    keys = list(figstyle.OI)
    for i, j in enumerate(ARM):
        c = figstyle.OI[keys[i]]
        x = sweep[i] + m['init'][j]
        ax.plot(x, tq[i], lw=1.4, color=c, label=JT[j])
    ax.axhline(0, color='k', lw=0.6)
    ax.set_xlabel('关节位置 q (rad)')
    ax.set_ylabel(r'静态平衡力矩 $\tau_g$ (N·m)')
    # 线端直标在右端聚簇互撞(q5 图 5-3 同款): 改图例制, 落左下净空
    ax.legend(loc='lower left', fontsize=6.2, ncol=2)
    save(fig, 'fig_4-2_tau_g',
         caption='各关节静态平衡力矩随位形变化(其余关节锁定于初始位形; 图例标注关节名)')


def fig51():
    """图 5-1 阶跃响应对比(纯 PD vs PD+前馈), 代表关节 joint2/4/6。"""
    m = load('pos_step.npz')
    ser = m['series']
    met = m['metrics']
    fig, axes = plt.subplots(1, 3, figsize=(figstyle.FULL_W, 2.2), sharey=True)
    for ax, j, tag in zip(axes, [2, 4, 6], 'abc'):
        idx = {f'{JT[j]}|{c}': i for i, (n, _, c, _, _, _) in enumerate(met)}
        for cond, c, ls in (('ff-off', figstyle.RED, '--'), ('ff-on', figstyle.BLUE, '-')):
            s = ser[idx[f'{JT[j]}|{cond}']]
            ax.plot(s[:, 0], s[:, 1], color=c, ls=ls, lw=1.2,
                    label='纯 PD(无前馈)' if cond == 'ff-off' else 'PD+前馈')
        ax.axhline(m['init'][j] + 0.3, color='k', lw=0.6, ls=':')
        ax.set_title(JT[j])
        ax.set_xlabel('t (s)')
        figstyle.panel(ax, tag)
    axes[0].set_ylabel('q (rad)')
    axes[2].legend(loc='center right')
    save(fig, 'fig_5-1_step',
         caption='臂关节阶跃响应(纯 PD vs PD+重力前馈): (a) joint2; (b) joint4; (c) joint6。'
                 '两条曲线基本重合, 体现位置外环的吸收特性(见正文)')


def fig52():
    """图 5-2 多关节正弦跟踪(目标 vs 实际, 分轴)。"""
    m = load('pos_sine.npz')
    fig, axes = plt.subplots(2, 3, figsize=(figstyle.FULL_W, 3.8))
    for ax, j, tag in zip(axes.ravel(), ARM, 'abcdef'):
        rms = np.sqrt(np.mean((m['qd'][:, j] - m['q'][:, j])[240:] ** 2))
        ax.plot(m['t'], m['qd'][:, j], 'k:', lw=0.9, label='目标')
        ax.plot(m['t'], m['q'][:, j], lw=1.1, color=figstyle.BLUE, label='实际')
        ax.set_title('%s (rms=%.3f rad)' % (JT[j], rms))
        ax.set_xlabel('t (s)')
        figstyle.panel(ax, tag)
        if j == 2:
            ax.legend(loc='upper right')
    for r in (0, 1):
        axes[r, 0].set_ylabel('q (rad)')
    save(fig, 'fig_5-2_sine',
         caption='多关节正弦轨迹跟踪(A=0.2 rad, T=2 s), 目标 vs 实际, 分轴: '
                 '(a) joint2 至 (f) joint7; 面板标题含稳态 RMS')


def fig53():
    """图 5-3 零速下坠: 纯 vc 基线 vs 重力补偿伺服保持(j4–j7 相对位移)。单栏横排两联。

    纵轴以 1e-4 rad 为单位(×10⁻⁴), 避免 pgfplots 对 1e-4 量级轴的缩放溢出。
    压缩口径: 两面板并排挤 3.5in 单栏, 图例/注记收短, 纵轴单位入图注,
    固定边距保证两绘图区等宽(面板对齐门)。
    """
    md = load('vel_droop.npz')
    mh = load('vel_hold.npz')
    fig, axes = plt.subplots(1, 2, figsize=(figstyle.COL_W, 2.3))
    keys = ['blue', 'orange', 'green', 'purple']
    for j, k in zip([4, 5, 6, 7], keys):
        axes[0].plot(md['t'], (md['q'][:, j] - md['init'][j]) * 1e4, lw=1.2,
                     color=figstyle.OI[k], label=JT[j])
        axes[1].plot(mh['t'], (mh['q'][:, j] - mh['init'][j]) * 1e4, lw=1.2,
                     color=figstyle.OI[k], label=JT[j])
    for ax, tag in zip(axes, 'ab'):
        ax.set_xlabel('t (s)')
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        figstyle.panel(ax, tag)
    axes[0].set_xlim(0, 5)
    figstyle.legend(axes[0], loc='upper left', fontsize=6.2, handlelength=1.2)
    axes[1].set_xlim(0, 2)
    axes[1].set_ylim(-1, 1)
    # ⁻⁶ 为 YaHei/SimHei 缺字(渲染豆腐块): 逐字形回退 DejaVu Sans;
    # 不用 mathtext $10^{-6}$(0.7× 缩放破 5pt 地板, q5 定规)
    axes[1].text(0.97, 0.06, '位移 <1×10⁻⁶ rad', transform=axes[1].transAxes,
                 fontsize=6.2, ha='right', color=figstyle.GREEN,
                 fontfamily=['DejaVu Sans', 'Microsoft YaHei'])
    fig.subplots_adjust(left=0.12, right=0.985, bottom=0.26, top=0.93, wspace=0.32)
    save(fig, 'fig_5-3_droop',
         caption='零目标保持对照, 纵轴为相对初始位形位移 Δq(×10⁻⁴ rad): '
                 '(a) 纯速度环(马达比例锁定, 5 s 蠕变至多 1.1×10⁻³ rad); '
                 '(b) 重力补偿伺服(低于 1×10⁻⁶ rad)', tex_width=r'\columnwidth',
         tight=False)


def fig54():
    """图 5-4 变速跟踪(目标 vs 实际; 分段 0.7×/0.3× 限速)。单栏横排两联。

    压缩口径: 面板标题收短为关节名, 限速值承图注(本就在), 纵轴单位入图注,
    刻度疏化 MaxNLocator(4), 固定边距保证两绘图区等宽。
    """
    m = load('vel_track.npz')
    fig, axes = plt.subplots(1, 2, figsize=(figstyle.COL_W, 2.3))
    for ax, j, tag in zip(axes, [3, 6], 'ab'):
        ax.plot(m['t'], m['vt'][:, j], 'k:', lw=0.9, label='目标速度')
        ax.plot(m['t'], m['v'][:, j], lw=1.2, color=figstyle.BLUE, label='实际速度')
        ax.set_xlabel('t (s)')
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.set_title(JT[j])
        figstyle.panel(ax, tag)
        if j == 3:
            figstyle.legend(ax, loc='upper right', fontsize=6.2, handlelength=1.2)
    fig.subplots_adjust(left=0.10, right=0.985, bottom=0.26, top=0.87, wspace=0.32)
    save(fig, 'fig_5-4_vel_track',
         caption='速度指令跟踪(20Hz 决策, ±70%%/±30%% 限速档), 纵轴为角速度 ω (rad/s), '
                 '分轴: (a) joint3 限速 %.1f rad/s; (b) joint6 限速 %.1f rad/s'
                 % (m['spec'][3], m['spec'][6]), tex_width=r'\columnwidth', tight=False)


def fig55():
    """图 5-5 笛卡尔轨迹 3D 对比(直线 + 圆弧)。"""
    fig = plt.figure(figsize=(figstyle.FULL_W, 3.0))
    for k, (name, tag) in enumerate(zip(['ik_line.npz', 'ik_arc.npz'], 'ab')):
        m = load(name)
        pts = np.vstack([m['pt'], m['p']])
        spans = pts.max(0) - pts.min(0)
        ax = fig.add_subplot(1, 2, k + 1, projection='3d')
        ax.plot(*m['pt'].T, 'k:', lw=1.2, label='期望路径')
        ax.plot(*m['p'].T, lw=1.4, color=figstyle.BLUE, label='实际路径')
        ax.scatter(*m['p'][0], color='k', s=16, marker='s')
        # 近常数轴(直线沿 x、圆弧在 y-z 平面)自动量程塌缩到 1e-5 量级,
        # 偏移文本+密集长刻度互撞: 每轴量程垫到最大跨度的 1/3 以上
        for i, setter in enumerate((ax.set_xlim3d, ax.set_ylim3d, ax.set_zlim3d)):
            c = (pts[:, i].max() + pts[:, i].min()) / 2
            half = max(spans[i], spans.max() / 3) * 0.6
            setter(c - half, c + half)
        # 3D 轴刻度收敛到 4 档: 密排长刻度列会互撞并挤压轴名
        for axis3d in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis3d.set_major_locator(MaxNLocator(4))
        ax.tick_params(pad=4)
        ax.set_title('(%s) %s' % (tag, '直线' if k == 0 else '圆弧'))
        # labelpad 拉开轴名与密排刻度列(默认间距在 y 轴刻度上必蹭)
        ax.set_xlabel('x (m)')
        ax.set_ylabel('y (m)', labelpad=8)
        ax.set_zlabel('z (m)')
    save(fig, 'fig_5-5_ik3d',
         caption='逆解控制笛卡尔轨迹跟踪(期望 vs 实际): (a) 直线; (b) 圆弧; '
                 '3D 图为 PNG 位图嵌入(tikzplotlib 3D 转 2D 会丢失 z 轴信息, 已禁用)',
         tikz=False)


def fig56():
    """图 5-6 逆解跟踪误差时程(XYZ + 边界退化阴影)。"""
    fig, axes = plt.subplots(1, 3, figsize=(figstyle.FULL_W, 2.3))
    for ax, name, tag in zip(axes, ['ik_line.npz', 'ik_arc.npz', 'ik_edge.npz'], 'abc'):
        m = load(name)
        e = m['p'] - m['pt']
        for i, c, lab in zip(range(3), [figstyle.ORANGE, figstyle.GREEN, figstyle.BLUE],
                             ['x', 'y', 'z']):
            ax.plot(m['t'], e[:, i], lw=1.0, color=c, label=lab)
        if name == 'ik_edge.npz':
            em = np.linalg.norm(e, axis=1)
            over = np.where(em > 0.01)[0]
            if len(over):
                ax.axvspan(m['t'][over[0]], m['t'][over[-1]], color=figstyle.RED,
                           alpha=0.15, label='误差>1cm 退化区')
        ax.set_xlabel('t (s)')
        ax.set_title({'ik_line.npz': '直线', 'ik_arc.npz': '圆弧',
                      'ik_edge.npz': '可达域边界(+x 加长)'}[name])
        figstyle.panel(ax, tag)
    axes[0].set_ylabel('误差 (m)')
    # (c) 误差峰顶到 0.09, 图例四条目放左上需抬升轴上限腾出甲板
    axes[2].set_ylim(0, 0.18)
    axes[2].legend(loc='upper left')
    save(fig, 'fig_5-6_ik_err',
         caption='逆解跟踪误差时程(XYZ 分量): (a) 直线; (b) 圆弧; (c) 可达域边界(+x 加长), '
                 '其色带为误差>1cm 退化区')


def fig43():
    """图 4-3 重力补偿保持作用姿态对比(渲染示意, 单栏两联; 审稿批注 #27 新增)。

    姿态经 URDF 运动学取自实测末态: (a) 纯速度环 vel_droop 末端(蠕变窗口 5 s),
    位移按实测形状放大 700 倍以可读(实测量级见图 5-3, 5 s 至多 1.1×10⁻³ rad);
    (b) 重力补偿伺服 vel_hold 末端, 实测位移全零, 末态与初态重合。浅影为初态姿态。
    """
    import pybullet as pb
    md = load('vel_droop.npz')
    mh = load('vel_hold.npz')
    init = md['init']
    SCALE = 700.0
    droop_q = init.copy()
    droop_q[3:] = init[3:] + (md['q'][-1][3:] - init[3:]) * SCALE
    hold_q = mh['q'][-1]

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    urdf = os.path.join(root, 'archives', 'arch_v1_single_arm', 'urdf',
                        'combined_robot_paddle', 'urdf', 'combined_robot_paddle.urdf')
    cid = pb.connect(pb.DIRECT)
    pb.setGravity(0, 0, -9.81, physicsClientId=cid)
    body = pb.loadURDF(urdf, basePosition=[0, 0, 1.02], useFixedBase=True,
                       flags=pb.URDF_USE_INERTIA_FROM_FILE, physicsClientId=cid)
    nj = pb.getNumJoints(body, physicsClientId=cid)
    # 实验口径为 8 可动关节(2 滑轨 + 6 臂); URDF 另含固定关节, reset 时跳过
    movable = [j for j in range(nj)
               if pb.getJointInfo(body, j, physicsClientId=cid)[2] != pb.JOINT_FIXED]
    names = {}
    for j in range(nj):
        info = pb.getJointInfo(body, j, physicsClientId=cid)
        names[info[0]] = info[12].decode('utf-8')
    # 柔和配色同图 3-1: 滑轨/基座灰系, 臂体浅灰, 球拍红(点睛)
    for vs in pb.getVisualShapeData(body, physicsClientId=cid):
        nm = names.get(vs[1], '')
        if any(k in nm for k in ('rail', 'slider', 'base')):
            col = (0.55, 0.60, 0.66, 1)
        elif any(k in nm for k in ('paddle', 'handle', 'rubber', 'face')):
            col = (0.72, 0.20, 0.11, 1)
        else:
            col = (0.76, 0.79, 0.83, 1)
        pb.changeVisualShape(body, vs[1], -1, rgbaColor=col, physicsClientId=cid)
    # 相机取景只含臂链(去立柱): 收紧画幅让关节下坠剪影可读
    link_idx = [ln for ln, nm in names.items()
                if any(k in nm for k in ('link', 'face', 'handle',
                                         'rubber', 'ee'))
                and 'platform' not in nm]

    def render(joint_q, eye, target):
        for k, j in enumerate(movable):
            pb.resetJointState(body, j, float(joint_q[k]), physicsClientId=cid)
        view = pb.computeViewMatrix(cameraEyePosition=eye.tolist(),
                                    cameraTargetPosition=target.tolist(),
                                    cameraUpVector=[0, 0, 1], physicsClientId=cid)
        proj = pb.computeProjectionMatrixFOV(45, 1.35, 0.05, 30, physicsClientId=cid)
        _, _, rgba, _, _ = pb.getCameraImage(700, 520, viewMatrix=view,
                                             projectionMatrix=proj,
                                             renderer=pb.ER_TINY_RENDERER,
                                             physicsClientId=cid)
        return (np.asarray(rgba, dtype=np.uint8).reshape(520, 700, 4)[:, :, :3]
                .astype(float))

    # 初态位形定相机(臂链包围盒, 侧视略俯): 侧视最大化竖直面内的关节转动剪影
    for k, j in enumerate(movable):
        pb.resetJointState(body, j, float(init[k]), physicsClientId=cid)
    lo = np.array([1e9] * 3)
    hi = np.array([-1e9] * 3)
    for ln in link_idx:
        a, b = pb.getAABB(body, ln, physicsClientId=cid)
        lo, hi = np.minimum(lo, a), np.maximum(hi, b)
    ctr = (lo + hi) / 2
    ext = float(np.max(hi - lo))
    off = np.array([0.30, -2.60, 0.50])
    eye = ctr + off / np.linalg.norm(off) * ext * 1.55
    target = ctr + np.array([0.0, 0.0, 0.05]) * ext

    img_init = render(init, eye, target)
    panel_a = 0.72 * render(droop_q, eye, target) + 0.28 * img_init
    panel_b = 0.72 * render(hold_q, eye, target) + 0.28 * img_init
    pb.disconnect(cid)

    fig, axes = plt.subplots(1, 2, figsize=(figstyle.COL_W, 1.75))
    for ax, img, tag, t in zip(axes, [panel_a, panel_b], 'ab',
                               ['纯速度环', '重力补偿伺服']):
        ax.imshow(img.astype(np.uint8))
        ax.axis('off')
        ax.set_title(t, fontsize=8, pad=3)
        figstyle.panel(ax, tag, dx=-0.08)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.02, wspace=0.04)
    save(fig, 'fig_4-3_gcomp_pose',
         caption='重力补偿保持作用姿态对比(渲染示意): (a) 纯速度环零目标下姿态蠕变下坠'
                 '(5 s 末态); (b) 重力补偿伺服保持初态姿态(浅影为初态)。两面板姿态经 '
                 'URDF 运动学取自实测末态, (a) 位移按实测蠕变形状放大显示以可读, '
                 '实测量级见图 5-3',
         tikz=False, raster=True, tight=False)


if __name__ == '__main__':
    for fn in (fig41, fig42, fig43, fig51, fig52, fig53, fig54, fig55, fig56):
        try:
            fn()
        except Exception as ex:
            print(f'  [skip {fn.__name__}] {ex}')
    dump_captions()
