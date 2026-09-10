"""报告五(RL 决策层)插图生成: 图 3-1/4-1/4-2/4-3/4-4/5-1/5-2/6-6/7-2。

数据: data/q5/action_audit.npz(批 C1/C2 输出); 输出: docs/q5_figs/ 三格式:
  *.png(300dpi) + *.pdf(矢量, LaTeX 管线嵌入) + *.tikz; 图 7-2 走 png+pdf
  (swing_z 微扰值超 pgfplots 数值上限, tikz 导出会碎片化)。
图 5-2 课程训练序列为语义化重画(原仓库血缘图含运行名/脚本名, 不入交付)。
风格: figstyle 期刊基座, 全部按最终印刷尺寸设计(COL_W 3.5 / FULL_W 7.16 in)。
tikz 管线依赖 tools/tikz_compat.py 兼容层(mpl 3.11 × tikzplotlib 0.10.1)。
"""
import os
import re

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

import tikz_compat  # noqa: F401  必须先于 tikzplotlib import
import tikzplotlib

import figstyle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data', 'q5')
OUT = os.path.join(ROOT, 'docs', 'q5_figs')
os.makedirs(OUT, exist_ok=True)

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
figstyle.apply()

BLUE, GREEN, RED, ORANGE = (figstyle.BLUE, figstyle.GREEN, figstyle.RED,
                            figstyle.ORANGE)
COL_W, FULL_W = figstyle.COL_W, figstyle.FULL_W
GRAY = '#7F7F7F'

AXES = ['hit_x', 'hit_y', 'hit_z', 'n_x', 'n_y', 'n_z',
        'swing_x', 'swing_y', 'swing_z']

CAPTIONS = {}


def load(name):
    return np.load(os.path.join(DATA, name), allow_pickle=True)


# ---------------- tikz 清洗(沿用 q4 管线) ----------------
def _clean_tikz(path):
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


def _esc_underscore(s):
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


def _escape_text_underscore(t):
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
                    lambda m: m.group(1) + '={' + _esc_underscore(m.group(2)) + '}', ln)
        ln = re.sub(r'\\addlegendentry\{([^}\n]*)\}',
                    lambda m: r'\addlegendentry{' + _esc_underscore(m.group(1)) + '}',
                    ln)
        out.append(ln)
    return '\n'.join(out)


def save(fig, name, caption=None, tikz=True, tex_width=r'\textwidth'):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name + '.png'), bbox_inches='tight', dpi=300)
    fig.savefig(os.path.join(OUT, name + '.pdf'), bbox_inches='tight')
    if tikz:
        try:
            tikz_compat.downsample(fig)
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
    md = ['# Q5 图注建议(供报告 LaTeX caption 引用)', '',
          '> 无 tikz 版本的图为 png+pdf 双格式, LaTeX 嵌 pdf。', '']
    for name in sorted(CAPTIONS):
        has_tikz = os.path.exists(os.path.join(OUT, name + '.tikz'))
        cap = CAPTIONS[name].replace('%', '\\%')
        md.append('- `%s%s`: %s' % (name, '.tikz' if has_tikz else '.png', cap))
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(md))
    print('captions ->', path)


# ---------------- 图 3-1 决策-执行分离架构 ----------------
def fig31():
    fig, ax = plt.subplots(figsize=(FULL_W, 2.5))
    ax.set_xlim(0, 10); ax.set_ylim(0, 3.5); ax.axis('off')
    B, A = figstyle.box, figstyle.arrow
    # 上排主执行流程
    B(ax, '策略 MLP 256×256', 0.15, 2.0, 1.95, 1.15, role='blue',
      detail='SAC · 无时间记忆')
    B(ax, '高层意图 9D', 2.75, 2.0, 1.95, 1.15, role='green',
      detail='击球点 · 拍面法向 · 挥拍速度\n各 3 维')
    B(ax, '执行器(确定性)', 5.35, 2.0, 1.95, 1.15, role='orange',
      detail='预测→接触时刻→IK\n→四段运动')
    B(ax, '物理世界', 7.95, 2.0, 1.9, 1.15, role='gray',
      detail='240 Hz 单步结算')
    A(ax, (2.12, 2.58), (2.73, 2.58), label='意图', fs=6.5)
    A(ax, (4.72, 2.58), (5.33, 2.58), label='关节目标', fs=6.5)
    A(ax, (7.32, 2.58), (7.93, 2.58), label='动作', fs=6.5)
    # 下排: 判定 + 观测重构
    B(ax, 'outcome 判定', 5.35, 0.15, 1.95, 1.1, role='red',
      detail='8 类 → 奖励/终止')
    B(ax, '观测重构', 7.95, 0.15, 1.9, 1.1, role='purple',
      detail='预测特征 7 + 目标 3')
    A(ax, (8.35, 1.98), (6.65, 1.27), color=GRAY, lab_dy=0)
    A(ax, (8.95, 1.98), (8.90, 1.27), color=GRAY)
    # 观测回环 → 策略(沿底部绕行, 不穿盒)
    ax.plot([8.90, 8.90, 1.13, 1.13], [0.13, 0.04, 0.04, 1.30],
            color='#8A5AA8', lw=1.1)
    ax.add_patch(FancyArrowPatch((1.13, 1.30), (1.13, 1.98), arrowstyle='-|>',
                                 mutation_scale=11, lw=1.1, color='#8A5AA8'))
    ax.text(4.5, 0.09, '观测 10 维 · 每回合重组', fontsize=6.5, color='#8A5AA8',
            ha='center', va='bottom')
    save(fig, 'fig_3-1_arch',
         caption='决策-执行分离架构: 策略容量只用于击球点、拍面朝向与挥拍速度的语义决策, '
                 '执行由确定性流程保障; 上排为主执行流程, 下排为结局判定与观测 10 维重构, '
                 '长回环为每回合的观测重组')


# ---------------- 图 4-1 9D 动作空间构成 ----------------
def fig41():
    m = load('action_audit.npz')
    s2a = m['audit2a'].item()['stats']
    mean = [s['mean'] for s in s2a]
    sy_std = s2a[7]['std']
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.4))
    # (a) 击球点盒域(俯视 xy)
    ax = axes[0]
    ax.add_patch(Rectangle((-1.0, -1.8), 2.0, 1.3, fill=False, ec=BLUE, lw=1.4))
    ax.text(0, -0.32, 'y ∈ [−1.8, −0.5]', ha='center', fontsize=6.8)
    ax.plot(mean[0], mean[1], 'o', color=RED, ms=5, zorder=3)
    ax.annotate('Stage 2a 均值\n(%.2f, %.2f)' % (mean[0], mean[1]),
                (mean[0], mean[1]), xytext=(0.18, -0.78), fontsize=6.5, color=RED,
                arrowprops=dict(arrowstyle='-', lw=0.6, color=RED))
    ax.set_xlim(-1.3, 1.3); ax.set_ylim(-2.05, 0.3)
    ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
    figstyle.panel(ax, 'a')
    # (b) 拍面法向: 单位圆 + 半球约束 + 均值方向(n_x–n_z 投影)
    ax = axes[1]
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(th), np.sin(th), 'k--', lw=0.8)
    nv = np.array(mean[3:6])
    nv = nv / np.linalg.norm(nv)
    ax.arrow(0, 0, nv[0], nv[2], head_width=0.07, color=RED, lw=1.4,
             length_includes_head=True)
    # 两行短行贴左上角: 单行长标签右端会够到单位圆顶点(实线笔画)
    ax.annotate('Stage 2a\n均值方向', (nv[0], nv[2]), xytext=(-1.22, 1.13),
                fontsize=6.5, color=RED, ha='left', va='top',
                arrowprops=dict(arrowstyle='-', lw=0.6, color=RED))
    ax.text(0.0, -1.22, 'n_y ≥ 0.1 朝向对方半球约束',
            fontsize=6.2, ha='center', va='center')
    ax.set_xlim(-1.25, 1.25); ax.set_ylim(-1.35, 1.15); ax.set_aspect('equal')
    ax.set_xlabel('n_x'); ax.set_ylabel('n_z')
    figstyle.panel(ax, 'b')
    # (c) 挥拍速度盒域(vx–vy)
    ax = axes[2]
    ax.add_patch(Rectangle((-3.0, 1.0), 6.0, 5.0, fill=False, ec=GREEN, lw=1.4))
    ax.text(0, 3.6, 'v_x ∈ [−3, 3]', ha='center', fontsize=6.8)
    ax.text(2.05, 1.6, 'v_y ≥ 1\n(朝对方)', fontsize=6.5, ha='center')
    ax.plot(mean[6], mean[7], 'o', color=RED, ms=5, zorder=3)
    ax.annotate('Stage 2a 均值\nv_y=%.2f, std=%.3f' % (mean[7], sy_std),
                (mean[6], mean[7]), xytext=(-2.85, 2.6), fontsize=6.5, color=RED)
    ax.set_xlim(-3.6, 3.6); ax.set_ylim(0.4, 6.6)
    ax.set_xlabel('v_x (m/s)'); ax.set_ylabel('v_y (m/s)')
    figstyle.panel(ax, 'c')
    save(fig, 'fig_4-1_action',
         caption='高层意图动作空间 9 维的盒域约束与策略实际使用(Stage 2a 实测均值): '
                 '(a) 击球点盒域(俯视); (b) 拍面法向半球约束(n_y≥0.1, 输出自动归一化); '
                 '(c) 挥拍速度盒域, 主撞击分量 v_y 近常数(std 0.045)')


# ---------------- 图 4-2 轨迹预测特征示意 ----------------
def fig42():
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.7))
    # (a) 侧视 y-z
    ax = axes[0]
    tt = np.linspace(0, 0.55, 200)
    y = 1.15 - 3.75 * tt
    zz = 1.0 + 2.52 * tt - 4.9 * tt * tt
    ax.plot(y, zz, color=BLUE, lw=1.5)
    ax.axhline(0.9125, color='#8C564B', ls='--', lw=0.9)
    # 两条参考线标签移左端净空: 右端是轨迹起点区, 标签贴线即阻断(§2.11)
    ax.text(-1.5, 0.945, '网顶', fontsize=6.5, color='#8C564B')
    ax.axhline(0.76, color='k', lw=1.0)
    ax.text(-1.5, 0.79, '台面', fontsize=6.5)
    ax.axvline(0, color='#8C564B', lw=0.8, ls=':')
    i_max = int(np.argmax(zz))
    ax.plot(y[i_max], zz[i_max], 'o', color=ORANGE, ms=5)
    ax.annotate('轨迹最高点', (y[i_max], zz[i_max]), xytext=(-1.35, 1.52),
                fontsize=6.8, arrowprops=dict(arrowstyle='->', lw=0.7))
    ax.plot(y[-1] + 0.06, 0.76, 'x', color=RED, ms=7, mew=1.8)
    ax.annotate('首落点', (y[-1] + 0.06, 0.76), xytext=(-1.4, 0.58),
                fontsize=6.8, arrowprops=dict(arrowstyle='->', lw=0.7))
    t_net = 1.15 / 3.75
    z_net = 1.0 + 2.52 * t_net - 4.9 * t_net ** 2
    ax.annotate('过网速度\n(穿越 y=0 平面)', (0, z_net), xytext=(0.28, 1.62),
                fontsize=6.8, arrowprops=dict(arrowstyle='->', lw=0.7))
    ax.set_xlim(-1.55, 1.35); ax.set_ylim(0.45, 1.85)
    ax.set_xlabel('y (m)'); ax.set_ylabel('z (m)')
    figstyle.panel(ax, 'a')
    # (b) 俯视 x-y
    ax = axes[1]
    x0 = 0.25
    ax.plot(x0 + 0.1 * np.sin(tt * 6), y, color=BLUE, lw=1.5)
    ax.axhline(0, color='#8C564B', ls=':', lw=0.8)
    ax.axhline(-1.37, color='k', lw=0.8)
    ax.axhline(1.37, color='k', lw=0.8)
    ax.text(0.66, -1.31, '本侧底线', fontsize=6.2, ha='center')
    ax.text(0.66, 1.32, '对方底线', fontsize=6.2, ha='center', va='top')
    ax.add_patch(Rectangle((-0.4, 1.0), 0.8, 0.3, fc='#E3F2ED', ec=GREEN, alpha=0.9))
    ax.text(0, 1.16, '发球起球区', fontsize=6.2, ha='center', color=GREEN)
    ax.add_patch(Rectangle((-0.635, -1.0), 1.27, 0.18, fc='#F6E3D8', ec=RED, alpha=0.9))
    ax.text(0, -1.06, '落点采样带', fontsize=6.2, ha='center', color=RED,
            va='top')
    ax.plot(x0, 0.77, 'o', color=RED, ms=5)
    ax.annotate('击球点', (x0, 0.77), xytext=(x0 + 0.3, 0.45), fontsize=6.8,
                arrowprops=dict(arrowstyle='->', lw=0.7))
    ax.set_xlim(-0.85, 0.85); ax.set_ylim(-1.5, 1.5)
    ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
    figstyle.panel(ax, 'b')
    save(fig, 'fig_4-2_pred',
         caption='轨迹预测与观测特征提取示意: (a) 侧视弧线与特征采样点'
                 '(轨迹最高点、首落点、过网速度); (b) 俯视发球起球区、落点采样带与击球点',
         tikz=False)


# ---------------- 图 4-3 pre/hit/post 位姿几何 ----------------
def fig43():
    """接触区放大窗口(真实比例): 三个关键位姿 + 挥拍扫描线。"""
    fig, ax = plt.subplots(figsize=(COL_W, 2.7))
    tp = 0.38
    p = np.array([1.15 - 3.75 * tp, 1.0 + 2.52 * tp - 4.9 * tp * tp])
    s = np.array([-0.4, 0.9])
    HALF = 0.07
    pre = p - s * HALF
    post = p + s * HALF
    # 来球轨迹(仅窗口内段)
    t = np.linspace(tp - 0.14, tp + 0.14, 100)
    y = 1.15 - 3.75 * t + 0.1 * np.sin(t * 10)
    zz = 1.0 + 2.52 * t - 4.9 * t * t
    # 只画窗口内可见段: PDF 中未裁剪的路径延伸会几何穿越轴外刻度文字
    # (pymupdf 按原始路径坐标判, 与视觉裁剪无关)
    vis = ((zz >= 1.05) & (zz <= 1.47) & (y >= -0.80) & (y <= 0.40))
    ax.plot(y[vis], zz[vis], color=BLUE, lw=1.1, alpha=0.65, label='来球轨迹')
    ax.plot([pre[0], post[0]], [pre[1], post[1]], color=GREEN, lw=2.2,
            label='挥拍扫描线')
    for q, nm in [(pre, 'p$_{pre}$'), (post, 'p$_{post}$')]:
        ax.plot(q[0], q[1], 'o', ms=5, color=GREEN)
    ax.plot(p[0], p[1], 'o', ms=6, color=RED)
    ax.annotate('p$_{pre}$', pre, xytext=(0.02, 1.14), fontsize=7.5,
                arrowprops=dict(arrowstyle='->', lw=0.6))
    ax.annotate('p(接触点)', p, xytext=(-0.78, 1.335), fontsize=7.5, color=RED,
                arrowprops=dict(arrowstyle='->', lw=0.6))
    ax.annotate('p$_{post}$', post, xytext=(0.02, 1.25), fontsize=7.5,
                arrowprops=dict(arrowstyle='->', lw=0.6))
    ax.annotate('', (p[0] + s[0] * 0.155, p[1] + s[1] * 0.155), (p[0], p[1]),
                arrowprops=dict(arrowstyle='-|>', color=GREEN, lw=1.3))
    ax.text(p[0] + s[0] * 0.175 - 0.035, p[1] + s[1] * 0.175 + 0.012, 's',
            fontsize=8, color=GREEN)
    ax.text(-0.60, 1.085, '挥拍时间窗 0.14 s\n(两半段各 0.07 s)', fontsize=6.5,
            va='bottom')
    ax.set_xlim(-0.80, 0.40); ax.set_ylim(1.05, 1.47)
    ax.set_xlabel('y (m)'); ax.set_ylabel('z (m)')
    ax.legend(loc='lower right', fontsize=6)
    save(fig, 'fig_4-3_pose',
         caption='意图到位姿几何(接触区放大, 真实比例): 接触时刻前后的三个关键位姿 '
                 'p_pre/p/p_post, 挥拍沿 s 方向, 时间窗 0.14 s 两半段各 0.07 s, '
                 '扫描线位移与耗时之比恰为挥拍速度 s',
         tex_width=r'\textwidth')


# ---------------- 图 4-4 四段执行时序 ----------------
def fig44():
    fig, ax = plt.subplots(figsize=(FULL_W, 1.8))
    dur = [('接近\n插值 80%', 0.32, '#E4EEF6', BLUE),
           ('稳定', 0.08, '#D8E7F3', BLUE),
           ('挥拍', 0.07, '#E3F2ED', GREEN),
           ('跟随', 0.07, '#E3F2ED', GREEN),
           ('观察\n≤ 1.5 s', 0.75, '#F0F0F0', GRAY)]
    x = 0.0
    for nm, wdt, fc, ec in dur:
        ax.add_patch(Rectangle((x, 0.42), wdt, 0.62, fc=fc, ec=ec, lw=0.9))
        if wdt > 0.1:
            ax.text(x + wdt / 2, 0.73, nm, ha='center', va='center', fontsize=7)
        x += wdt
    ax.text(0.36, 1.09, '稳定', ha='center', va='bottom', fontsize=6.2,
            color=BLUE)
    ax.text(0.435, 1.09, '挥拍', ha='center', va='bottom', fontsize=6.2,
            color=GREEN)
    ax.text(0.505, 1.09, '跟随', ha='center', va='bottom', fontsize=6.2,
            color=GREEN)
    ax.axvline(0.40, color=RED, lw=0.8, ls=':')
    ax.axvline(0.47, color=RED, lw=1.5)
    ax.annotate('接触时刻', (0.72, 1.20), fontsize=7.5, color=RED, ha='left',
                va='center')
    ax.annotate('', (0.472, 1.06), (0.70, 1.19),
                arrowprops=dict(arrowstyle='->', lw=0.8, color=RED))
    ax.text(0.20, 0.16, '判据一: 接近时间 ≥ 0.20 s', fontsize=7, ha='center')
    ax.text(0.85, 0.16, '判据二: 击球点距预测轨迹 ≤ 0.20 m', fontsize=7,
            ha='center')
    ax.annotate('', (0.20, 0.30), (0.20, 0.40), arrowprops=dict(
        arrowstyle='->', lw=0.8, color='#555555'))
    ax.annotate('', (0.85, 0.30), (0.85, 0.40), arrowprops=dict(
        arrowstyle='->', lw=0.8, color='#555555'))
    ax.set_xlim(-0.02, 1.31); ax.set_ylim(0.0, 1.32); ax.axis('off')
    save(fig, 'fig_4-4_timing',
         caption='四段式执行时序与两条提前终止判据(时间按比例): 接近(插值 80% + 稳定 20%)、'
                 '挥拍、跟随与观察; 接近时间不足 0.20 s 或击球点距预测轨迹超 0.20 m 时, '
                 '于挥拍开始前以零执行代价终止回合')


# ---------------- 图 5-1 奖励结构 ----------------
def fig51():
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.5))
    # (a) outcome 基础分量
    ax = axes[0]
    rows = [('命中落对方台', 50.0), ('命中落本方台', -5.0),
            ('命中下网', -3.0), ('命中出界', -3.0),
            ('命中未落台', 0.0), ('漏接(3 类)', -50.0)]
    yy = np.arange(len(rows))[::-1]
    for i, (nm, base) in enumerate(rows):
        ax.barh(yy[i], base, color=BLUE if base > 0 else RED, height=0.55)
        ax.text(base + 1.5 if base > 0 else base - 1.5, yy[i], '%+.0f' % base,
                va='center', ha='left' if base > 0 else 'right', fontsize=6.5)
    ax.set_yticks(yy, [r[0] for r in rows], fontsize=6)
    ax.axvline(0, color='k', lw=0.7)
    ax.set_xlabel('基础分量')
    ax.set_xlim(-66, 96)
    figstyle.panel(ax, 'a')
    # (b) 精度项与塑形项衰减 + 0.2 m 锚点
    ax = axes[1]
    d = np.linspace(0, 0.8, 300)
    ax.plot(d, 30 * np.exp(-3 * d), color=BLUE, lw=1.4,
            label='精度项 30·exp(−3d)')
    ax.plot(d, 10 * np.exp(-8 * d), color=ORANGE, lw=1.4,
            label='塑形项 10·exp(−8d)')
    ax.plot([0.2], [30 * np.exp(-0.6)], 'o', color=RED, ms=5, zorder=3)
    ax.annotate('d=0.20 m → 精度项剩 16.5\n(损失 13.5 对照成功 +50)',
                (0.2, 30 * np.exp(-0.6)), xytext=(0.30, 22.5), fontsize=6.5,
                color=RED, arrowprops=dict(arrowstyle='->', lw=0.7, color=RED))
    ax.axvline(0.2, color=RED, ls=':', lw=0.8)
    ax.set_xlabel('落点距离 d (m)')
    ax.set_ylabel('奖励分量')
    ax.legend(loc='upper right')
    ax.set_ylim(0, 33)
    figstyle.panel(ax, 'b')
    save(fig, 'fig_5-1_reward',
         caption='奖励结构与设计审查要点: (a) 各结局的基础分量(另有全程邻近塑形 ≤+10 '
                 '与仅击中的速度奖励 ≤+5); (b) 精度项与塑形项随误差衰减, '
                 '实测系统偏差 0.20 m 处精度项仅剩 16.5, 损失 13.5 分对照成功基础奖励 +50')


# ---------------- 图 5-2 课程训练序列结构(语义化重画) ----------------
def fig52():
    fig, ax = plt.subplots(figsize=(FULL_W, 3.0))
    ax.set_xlim(0, 10); ax.set_ylim(0, 4.35); ax.axis('off')
    B, A = figstyle.box, figstyle.arrow
    # 主训练序列五阶段
    B(ax, 'Stage 0\n基础击球', 0.30, 3.05, 1.75, 0.95, role='blue',
      detail='训练点 4 点\n命中 83%')
    B(ax, 'Stage 1\nY 拓宽', 2.60, 3.05, 1.75, 0.95, role='blue',
      detail='发球 Y 分布加宽\n命中 69%')
    B(ax, 'Stage 2a\n扩至评估档', 4.90, 3.05, 1.75, 0.95, role='blue',
      detail='一步覆盖五档\n83% · 序列最优阶段')
    B(ax, 'Stage 3\n目标随机化', 7.20, 3.05, 1.75, 0.95, role='blue',
      detail='回球目标随机\n24% · 失败样本')
    A(ax, (2.07, 3.52), (2.58, 3.52), label='热启动', fs=6.2)
    A(ax, (4.37, 3.52), (4.88, 3.52), label='热启动', fs=6.2)
    A(ax, (6.67, 3.52), (7.18, 3.52), label='热启动', fs=6.2)
    ax.text(0.30, 2.86, '热启动 = 继承权重与归一化统计(部分阶段含经验池)',
            fontsize=6.2, color='#555555', va='top')
    # Stage 3.5 分支(中止)
    B(ax, 'Stage 3.5', 7.20, 1.80, 1.75, 0.9, role='gray',
      detail='短球专项 · 近网段\n35% · 未纳入后续训练序列')
    A(ax, (8.07, 3.03), (8.07, 2.72), color=GRAY, ls='--')
    # 扩散模仿线
    B(ax, '扩散模仿线', 0.55, 0.35, 2.75, 1.05, role='purple',
      detail='专家回合数据重标定\n→ 条件扩散策略 · 落台 82%')
    # 斜箭头标签移线侧(figstyle.arrow 的 lab_dy 只动纵向, 斜线必被穿越 §2.2)
    A(ax, (5.55, 3.03), (2.35, 1.44), color='#8A5AA8')
    ax.text(3.84, 2.46, '专家回合数据', fontsize=6.2, color='#8A5AA8',
            ha='center')
    # 双臂自对弈线
    B(ax, '双臂自对弈线', 6.30, 0.35, 2.65, 1.05, role='orange',
      detail='Stage 4A→4B 目标随机化\n多拍对打 · 单拍命中 97.7%')
    # 经验迁移: Stage 3 右缘 → 右侧边距 → 双臂盒右缘
    ax.plot([8.97, 9.62, 9.62], [3.52, 3.52, 0.88], color='#B07A2A', lw=1.1)
    ax.add_patch(FancyArrowPatch((9.62, 0.88), (8.97, 0.88), arrowstyle='-|>',
                                 mutation_scale=11, lw=1.1, color='#B07A2A'))
    ax.text(9.72, 2.2, '经验迁移', fontsize=6.2, color='#B07A2A',
            rotation=90, va='center', ha='center')
    save(fig, 'fig_5-2_lineage',
         caption='课程式训练序列结构: 单臂主训练序列逐阶段热启动, 继承权重与归一化统计'
                 '(部分阶段含经验池); Stage 2a 的专家回合数据作为示范供扩散模仿线训练, '
                 '目标随机化的经验迁移至双臂自对弈线(逐拍结算的多拍对打结构)',
         tikz=False)


# ---------------- 图 6-6 动作空间利用 ----------------
def fig66():
    m = load('action_audit.npz')
    s2a = m['audit2a'].item()['stats']
    s4b = m['audit4b'].item()['stats']
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.4))
    ax = axes[0]
    idx = np.arange(9)
    st2 = np.array([s['std'] for s in s2a])
    st4 = np.array([s['std'] for s in s4b])
    ax.bar(idx - 0.18, st2, width=0.36, color=BLUE, label='Stage 2a 单臂')
    ax.bar(idx + 0.18, st4, width=0.36, color=GREEN, label='Stage 4B 双臂对打')
    # 18 根柱的逐柱数值在半栏宽内必然互撞, 删数值标签改纯图形表达(阈值线承载判读)
    ax.axhline(0.05, color=RED, ls='--', lw=0.9, label='近常数维度阈值 (0.05)')
    ax.set_xticks(idx, AXES, fontsize=6.2, rotation=45, ha='right')
    ax.set_ylabel('动作分布 std')
    ax.set_ylim(0, 1.22)
    ax.legend(loc='upper left')
    figstyle.panel(ax, 'a')
    ax = axes[1]
    lo = [s['at_lo_pct'] for s in s4b]
    hi = [s['at_hi_pct'] for s in s4b]
    ax.bar(idx - 0.18, lo, width=0.36, color=RED, label='贴合下界 %')
    ax.bar(idx + 0.18, hi, width=0.36, color=ORANGE, label='贴合上界 %')
    for i, (a, b) in enumerate(zip(lo, hi)):
        if a > 0:
            ax.text(i - 0.18, a + 3, '%.0f' % a, ha='center', fontsize=6,
                    color=RED)
        if b > 0:
            ax.text(i + 0.18, b + 3, '%.0f' % b, ha='center', fontsize=6,
                    color=ORANGE)
    ax.set_xticks(idx, AXES, fontsize=6.2, rotation=45, ha='right')
    ax.set_ylabel('边界触达率 (%)')
    ax.set_ylim(0, 118)
    ax.legend(loc='upper left')
    figstyle.panel(ax, 'b')
    save(fig, 'fig_6-6_action_usage',
         caption='动作空间利用核查: (a) 9 维输出标准差, Stage 2a(单臂)对 Stage 4B(双臂对打), '
                 '活跃维约 4 个; (b) Stage 4B 各维边界触达率, 挥速 v_y 全部贴合下界 1.0、'
                 '法向 y 分量全部贴合上界 1.0')


# ---------------- 图 7-2 单轴灵敏度 ----------------
def fig72():
    m = load('action_audit.npz')
    hits = m['hits']
    fig, axes = plt.subplots(2, 3, figsize=(FULL_W, 4.3))
    for k, ax in enumerate(axes.ravel()):
        axis = [0, 1, 2, 6, 7, 8][k]
        name = AXES[axis]
        sel = [h for h in hits if h['axis'] == axis]
        pts = [(h['delta'], h['land'][1]) for h in sel
               if h['outcome'] == 'hit_and_land_opponent' and h['land'] is not None]
        ax.set_title('%s(成功 %d/%d)' % (name, len(pts), len(sel)), fontsize=7.5)
        if pts:
            d = np.array([q[0] for q in pts])
            ly = np.array([q[1] for q in pts])
            ax.scatter(d, ly, s=14, color=BLUE)
            if len(pts) >= 5:
                coef = np.polyfit(d, ly, 1)
                dd = np.linspace(d.min(), d.max(), 50)
                ax.plot(dd, coef[0] * dd + coef[1], 'k--', lw=0.9,
                        label='斜率 %+.2f' % coef[0])
                # 图例放拟合线终点对侧的空角: 负斜率线尾在右下, 图例取右上
                ax.legend(loc='upper right' if coef[0] < 0 else 'lower right',
                          fontsize=6)
            else:
                ax.text(0.97, 0.05, '有效样本不足', ha='right', va='bottom',
                        fontsize=6.5, color=RED, transform=ax.transAxes)
        ax.axhline(1.0, color=GREEN, ls='--', lw=0.8)
        ax.axhline(1.37, color='#8C564B', ls=':', lw=0.8)
        ax.axhline(0.0, color='#8C564B', ls=':', lw=0.8)
        ax.set_xlabel('微扰 Δ (m 或 m/s)', fontsize=7)
        ax.set_ylabel('落点 y (m)', fontsize=7)
        ax.tick_params(labelsize=6.5)
    figstyle.panel(axes[0, 0], 'a')
    figstyle.panel(axes[0, 1], 'b')
    figstyle.panel(axes[0, 2], 'c')
    figstyle.panel(axes[1, 0], 'd')
    figstyle.panel(axes[1, 1], 'e')
    figstyle.panel(axes[1, 2], 'f')
    save(fig, 'fig_7-2_sensitivity',
         caption='意图到落点的单轴灵敏度(Stage 2a, 固定来球与目标, 每维 9 次微扰): '
                 '击球点深度与挥速 X/Y 分量的微扰全部命中且落点深度单调响应, '
                 '击球点高度与挥速 Z 分量多数命中, 击球点横向微扰大多脱靶; '
                 '绿虚线为目标深度 1.0 m, 点线为网与底线位置',
         tikz=False)


if __name__ == '__main__':
    for fn in (fig31, fig41, fig42, fig43, fig44, fig51, fig52, fig66, fig72):
        try:
            fn()
        except Exception as ex:
            import traceback
            print(f'  [skip {fn.__name__}] {ex}')
            traceback.print_exc()
    dump_captions()
