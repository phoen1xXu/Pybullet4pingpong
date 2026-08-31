"""报告四 Q4 插图生成: 图 3-1/4-1/4-2/4-3/4-4/5-1/5-2/6-6/7-2。

数据: data/q4/action_audit.npz(批 C1/C2 输出); 输出: docs/q4_figs/ 下双格式:
  *.png(200dpi, markdown 预览用) + *.tikz(UTF-8, LaTeX 矢量嵌入, caption 见 fig_captions.md)。
图 5-2 课程链血缘 = 仓库根 model_lineage.png 直接复用(引用)。
tikz 管线依赖 tools/tikz_compat.py 兼容层(mpl 3.11 × tikzplotlib 0.10.1)。
"""
import os
import re
import shutil

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch

import tikz_compat  # noqa: F401  必须先于 tikzplotlib import
import tikzplotlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data', 'q4')
OUT = os.path.join(ROOT, 'docs', 'q4_figs')
os.makedirs(OUT, exist_ok=True)

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 200

AXES = ['hit_x', 'hit_y', 'hit_z', 'n_x', 'n_y', 'n_z',
        'swing_x', 'swing_y', 'swing_z']

CAPTIONS = {}


def _clean_tikz(path):
    """修 tikzplotlib 0.10.1 输出 bug:
    1. log 轴生成 pgfplots 不存在的 minor xticklabels/yticklabels 键 -> 整键删除,
       删除多行值时须吞掉值尾换行, 否则与前一行拼出空行(触发 Runaway);
    2. axis 选项区内的空行 -> 删除(pgfplots 不接受, 触发 Paragraph ended)。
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


def _escape_text_underscore(t):
    """node 文本( ]{...}; )与 label/ticklabels 值内的裸 _ -> \_。
    addplot graphics 文件名行跳过(_ 在 includegraphics 路径中无需转义)。"""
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


def save(fig, name, caption=None, tikz=True):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name + '.png'), bbox_inches='tight')
    if tikz:
        try:
            tikz_compat.downsample(fig)  # 抽稀数据点, 防 pgfplots 表格撑爆 TeX 内存
            w, h = fig.get_size_inches()
            tikzplotlib.save(os.path.join(OUT, name + '.tikz'),
                             axis_width=r'\textwidth',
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
    md = ['# Q4 图注建议(从图内标题迁移, 供报告 LaTeX caption 直接引用)', '',
          '> 注: 下列图无 tikz 版本(仅 png)时, LaTeX 中仍按图片嵌入: '
          '`\\includegraphics{...}` 或 pandoc 引用 png。', '']
    for name in sorted(CAPTIONS):
        has_tikz = os.path.exists(os.path.join(OUT, name + '.tikz'))
        cap = CAPTIONS[name].replace('%', '\\%')
        md.append('- `%s%s`: %s' % (name, '.tikz' if has_tikz else '.png', cap))
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(md))
    print('captions ->', path)


def box(text, x, y, w, h, ax, fc='#eef4fb', ec='#4a78ae', fs=9):
    r = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.012',
                       fc=fc, ec=ec, lw=1.2)
    ax.add_patch(r)
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs)


def arrow(x1, y1, x2, y2, ax, style='-|>', color='#666666'):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=11, lw=1.1, color=color))


# ---------------- 图 3-1 决策-执行分离架构 ----------------
def fig31():
    fig, ax = plt.subplots(figsize=(10.6, 3.6))
    ax.set_xlim(0, 10); ax.set_ylim(0, 3.6); ax.axis('off')
    # 主链(上排): 策略 → 意图 → 执行器 → 世界
    box('策略 MLP 256×256\n(SAC, 无时间记忆)', 0.2, 2.0, 1.9, 1.2, ax)
    box('高层意图 9D\nhit_point(3) + normal(3)\n+ swing_velocity(3)', 2.8, 2.0, 1.9, 1.2, ax)
    box('执行器(确定性)\nRK4 预测 → t_contact\n→ IK → 四段运动', 5.6, 2.0, 1.9, 1.2, ax)
    box('PyBullet 世界\n240Hz · 球/台/网/拍', 8.0, 2.0, 1.9, 1.2, ax)
    arrow(2.15, 2.6, 2.75, 2.6, ax)
    arrow(4.75, 2.6, 5.55, 2.6, ax)
    arrow(7.55, 2.6, 7.95, 2.6, ax)
    # 下排: outcome 判定(左) + 观测重构(右)
    box('outcome 8 类判定\n(落点/网/地面/漏接)\n→ 奖励/终止(bandit)', 5.4, 0.3, 2.1, 1.15, ax,
        fc='#f6f1e7', ec='#b08c4a')
    box('观测 10D 重构\n预测特征(7) + 目标(3)', 7.9, 0.3, 2.1, 1.15, ax,
        fc='#f6f1e7', ec='#b08c4a')
    # 世界 → 观测(直接下方) / 世界 → outcome(斜下)
    arrow(8.9, 1.95, 8.9, 1.52, ax, color='#b08c4a')
    arrow(8.05, 1.95, 6.85, 1.52, ax, color='#b08c4a')
    # 观测 → 策略(长回环: 右→左→上)
    ax.plot([8.05, 8.05, 1.15], [0.55, 0.15, 0.15], color='#b08c4a', lw=1.1)
    ax.add_patch(FancyArrowPatch((1.15, 0.15), (1.15, 1.98), arrowstyle='-|>',
                                 mutation_scale=11, lw=1.1, color='#b08c4a'))
    ax.text(4.6, 0.02, '观测(每回合重构): 来球预测特征 → 策略输入', fontsize=8,
            color='#b08c4a', ha='center')
    ax.text(4.6, 3.42, '决策-执行分离: 策略容量只用于击球点/拍面朝向/挥拍速度的语义决策, 执行由确定性管线保障',
            fontsize=9.5, ha='center')
    save(fig, 'fig_3-1_arch',
         caption='决策-执行分离架构: 策略容量只用于击球点/拍面朝向/挥拍速度的语义决策, '
                 '执行由确定性管线保障; 上排为主链(策略→意图→执行器→世界), '
                 '下排为 outcome 判定与观测 10D 重构, 长回环为每回合重组观测')


# ---------------- 图 4-1 9D 动作空间构成 ----------------
def fig41():
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0))
    # (a) hit_point 盒域(俯视 xy)
    ax = axes[0]
    ax.add_patch(Rectangle((-1.0, -1.8), 2.0, 1.3, fill=False, ec='#1f77b4', lw=1.6))
    ax.annotate('x ∈ [-1.0, 1.0]', (0, 0.09), ha='center', fontsize=9)
    ax.annotate('y ∈ [-1.8, -0.5]\n(机器人侧)', (0.0, -1.15), ha='center', fontsize=9)
    ax.scatter([0.008], [-1.143], color='#d62728', zorder=3, s=40,
               label='2a 策略均值')
    ax.set_xlim(-1.3, 1.3); ax.set_ylim(-2.1, 0.3)
    ax.set_xlabel('x'); ax.set_ylabel('y (m)'); ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    # (b) paddle_normal 单位球面 + 归一化
    ax = axes[1]
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(th), np.sin(th), 'k--', lw=1.0)
    ax.fill_between(np.linspace(-0.25, 0.45, 60), np.sqrt(1 - np.linspace(-0.25, 0.45, 60) ** 2),
                    -np.sqrt(1 - np.linspace(-0.25, 0.45, 60) ** 2), alpha=0.15, color='#1f77b4')
    ax.arrow(0, 0, 0.106, 0.994, head_width=0.05, color='#d62728', lw=1.6,
             length_includes_head=True)
    ax.annotate('2a 均值 (0.11, 0.92)\n归一化后', (0.14, 0.72), fontsize=8, color='#d62728')
    ax.annotate('+y 半球约束\nny ≥ 0.1', (0.35, -0.35), fontsize=8)
    ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.2, 1.2); ax.set_aspect('equal')
    ax.grid(alpha=0.3)
    ax.set_xlabel('n_x'); ax.set_ylabel('n_z')
    # (c) swing_velocity 盒域(俯视 xy)
    ax = axes[2]
    ax.add_patch(Rectangle((-3.0, 1.0), 6.0, 5.0, fill=False, ec='#2ca02c', lw=1.6))
    ax.annotate('vx ∈ [-3, 3]', (0, 3.5), ha='center', fontsize=9)
    ax.annotate('vy ∈ [1, 6]\n(朝对方方向为正)', (2.2, 1.5), ha='center', fontsize=8.5)
    ax.scatter([-0.75], [1.149], color='#d62728', s=40, zorder=3)
    ax.text(-0.75, 1.55, '2a 均值\n(vy 近常数 std=0.039)', fontsize=7.5,
            color='#d62728', ha='center')
    ax.set_xlim(-3.6, 3.6); ax.set_ylim(0.4, 6.6)
    ax.set_xlabel('vx (m/s)'); ax.set_ylabel('vy (m/s)'); ax.grid(alpha=0.3)
    save(fig, 'fig_4-1_action',
         caption='高层意图动作空间 9D 的盒域约束与策略实际使用(2a): 击球点 hit_point 盒域'
                 '(俯视 xy), 拍面法向 n 单位半球约束(ny≥0.1, 自动归一化), '
                 '挥拍速度 swing 盒域; 红色标注为 2a 策略均值/使用点')


# ---------------- 图 4-2 轨迹预测特征示意 ----------------
def fig42():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    t = np.linspace(0, 1, 200)
    # (a) 侧视 y-z
    ax = axes[0]
    z = lambda tt: 1.0 + 2.2 * tt - 4.9 * (0.55 * tt) ** 2 * 4  # 示意弧线
    tt = np.linspace(0, 0.55, 200)
    y = 1.15 - 3.75 * tt
    zz = 1.0 + 2.52 * tt - 4.9 * tt * tt
    ax.plot(y, zz, color='#1f77b4', lw=1.8)
    ax.axhline(0.9125, color='#8c564b', ls='--', lw=1.0, label='网顶 0.9125 m')
    ax.axhline(0.76, color='k', lw=1.2, label='台面 0.76 m')
    ax.axvline(0, color='#8c564b', lw=1.0, ls=':')
    i_max = np.argmax(zz)
    ax.plot(y[i_max], zz[i_max], 'o', color='#ff7f0e', ms=6)
    ax.annotate('轨迹最高点\nmax_height', (y[i_max], zz[i_max]), xytext=(y[i_max] + 0.35, zz[i_max] + 0.25),
                fontsize=8, arrowprops=dict(arrowstyle='->', lw=0.8))
    ax.plot(y[-1] + 0.06, 0.76, 'x', color='#d62728', ms=8, mew=2)
    ax.annotate('首落点\nfirst_landing', (y[-1] + 0.06, 0.76), xytext=(y[-1] + 0.35, 0.62),
                fontsize=8, arrowprops=dict(arrowstyle='->', lw=0.8))
    ax.annotate('过网速度 vel_at_net\n(穿越 y=0 平面)', (0.0, 1.28), fontsize=8, ha='center')
    ax.set_xlim(-1.5, 1.3); ax.set_ylim(0.5, 1.8)
    ax.set_xlabel('y (m)'); ax.set_ylabel('z (m)')
    ax.legend(fontsize=8, loc='lower left'); ax.grid(alpha=0.3)
    # (b) 俯视 x-y
    ax = axes[1]
    x0 = 0.25
    ax.plot(x0 + 0.1 * np.sin(tt * 6), y, color='#1f77b4', lw=1.8)
    ax.axhline(0, color='#8c564b', ls=':', lw=1.0)
    ax.axhline(-1.37, color='k', lw=1.0); ax.axhline(1.37, color='k', lw=1.0)
    ax.text(0.63, -1.37 + 0.06, '本侧底线', fontsize=7.5, ha='center')
    ax.text(0.63, 1.37 - 0.12, '对方底线', fontsize=7.5, ha='center')
    ax.add_patch(Rectangle((-0.4, 1.0), 0.8, 0.3, fc='#e6f2e6', ec='#2ca02c', alpha=0.8))
    ax.text(-0.4, 1.35, '发球起球区\nx∈[-0.4,0.4] y∈[1.0,1.3]', fontsize=7.5, color='#2ca02c')
    ax.add_patch(Rectangle((-0.635, -1.0), 1.27, 0.18, fc='#fdeae6', ec='#d62728', alpha=0.8))
    ax.text(-0.62, -1.25, '落点采样带\n(训练档/评估档)', fontsize=7.5, color='#d62728')
    ax.plot(x0, 0.77, 'o', color='#d62728', ms=6)
    ax.annotate('击球点示例', (x0, 0.77), xytext=(x0 + 0.4, 0.5), fontsize=8,
                arrowprops=dict(arrowstyle='->', lw=0.8))
    ax.set_xlim(-0.8, 0.8); ax.set_ylim(-1.5, 1.5)
    ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)'); ax.grid(alpha=0.3)
    save(fig, 'fig_4-2_pred',
         caption='轨迹预测(RK4+气动)与观测特征提取示意: 左图为侧视弧线与特征采样点'
                 '(轨迹最高点 max_height, 首落点 first_landing, 过网速度 vel_at_net), '
                 '右图为俯视起球区/落点采样带/击球点')


# ---------------- 图 4-3 pre/hit/post 位姿几何 ----------------
def fig43():
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    t = np.linspace(0, 0.55, 200)
    y = 1.15 - 3.75 * t + 0.1 * np.sin(t * 10)
    zz = 1.0 + 2.52 * t - 4.9 * t * t
    ax.plot(y, zz, color='#1f77b4', lw=1.4, alpha=0.7)
    tp = 0.38
    p = np.array([1.15 - 3.75 * tp, 1.0 + 2.52 * tp - 4.9 * tp * tp])
    s = np.array([-0.4, 0.9])          # 挥拍速度(y-z 投影示意)
    HALF = 0.07
    pre = p - s * HALF
    post = p + s * HALF
    ax.plot([pre[0], post[0]], [pre[1], post[1]], color='#2ca02c', lw=2.2)
    for q, nm, dy in [(pre, 'pre_hit = p − s·HALF', -0.28), (p, 'hit point p (t_contact)', 0.22),
                      (post, 'post_hit = p + s·HALF', -0.30)]:
        ax.plot(q[0], q[1], 'o', ms=7, color='#d62728' if nm.startswith('hit') else '#2ca02c')
        ax.annotate(nm, q, xytext=(q[0] + 0.12, q[1] + dy), fontsize=8.5,
                    arrowprops=dict(arrowstyle='->', lw=0.8))
    ax.arrow(p[0], p[1], s[0], s[1], head_width=0.05, color='#2ca02c', lw=1.8,
             length_includes_head=True)
    ax.annotate('s (挥拍速度矢量)\n|s·0.07| = 单侧行程', p + s * 0.35, fontsize=8.5,
                color='#2ca02c')
    ax.annotate('SWING_DURATION = 0.14 s\n(两半段各 0.07 s)', p + np.array([0.55, -0.18]),
                fontsize=8.5, ha='center')
    ax.axhline(0.76, color='k', lw=1.1)
    ax.text(-1.4, 0.77, '台面 0.76', fontsize=8)
    ax.axvline(0, color='#8c564b', ls=':', lw=1.0)
    ax.text(-0.05, 1.62, '网面 y=0', fontsize=8, color='#8c564b')
    ax.set_xlim(-1.5, 1.5); ax.set_ylim(0.6, 1.75)
    ax.set_xlabel('y (m)'); ax.set_ylabel('z (m)')
    ax.grid(alpha=0.3)
    save(fig, 'fig_4-3_pose',
         caption='意图到位姿几何: 接触时刻 t_contact 的三段关键位姿 pre_hit / hit / post_hit'
                 '(侧视); 挥拍沿 s 方向, SWING_DURATION=0.14 s 两半段各 0.07 s')


# ---------------- 图 4-4 四段执行时序 ----------------
def fig44():
    fig, ax = plt.subplots(figsize=(9.6, 3.9))
    dur = [('approach\n(线性插值 80%)', 0.32, '#1f77b4'),
           ('settle\n(保持 q_pre 20%)', 0.08, '#7fb3d8'),
           ('swing\n(pre→hit)', 0.07, '#2ca02c'),
           ('follow\n(hit→post)', 0.07, '#2ca02c'),
           ('observe\n(≤1.5 s)', 0.75, '#b0b0b0')]
    x = 0.0
    for nm, wdt, c in dur:
        ax.add_patch(Rectangle((x, 0.4), wdt, 0.7, fc=c, ec='k', lw=0.8, alpha=0.85))
        ax.text(x + wdt / 2, 0.75, nm, ha='center', va='center', fontsize=9)
        x += wdt
    ax.axvline(0.32 + 0.08 + 0.07, color='#d62728', lw=1.6)
    ax.annotate('t_contact\n(球到达 hit_point)', (0.47, 1.32), fontsize=8.5,
                color='#d62728', ha='center')
    ax.annotate('', (0.47, 1.28), (0.47, 1.12),
                arrowprops=dict(arrowstyle='->', color='#d62728', lw=1.0))
    ax.axvline(0.40, color='#d62728', lw=0.8, ls=':')
    ax.text(0.16, 0.15, 'approach ≥ 0.2 s(不足则判 missed_insufficient_time)', fontsize=8.5,
            ha='center')
    ax.text(0.47, 0.15, '轨迹距 hit_point ≤ 0.20 m(超出则判 missed_far_from_traj)', fontsize=8.5,
            ha='center')
    ax.set_xlim(-0.02, 1.32); ax.set_ylim(0.0, 1.5); ax.axis('off')
    save(fig, 'fig_4-4_timing',
         caption='四段式挥拍执行时序与两条提前终止判据(时间按比例): '
                 'approach(线性插值 80%)/settle(保持 q_pre 20%)/swing(pre到hit)/'
                 'follow(hit到post)/observe(≤1.5 s); 判据一 approach<0.2 s 则判 '
                 'missed_insufficient_time, 判据二 轨迹距 hit_point>0.20 m 则判 '
                 'missed_far_from_traj')


# ---------------- 图 5-1 奖励结构 ----------------
def fig51():
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))
    # (a) outcome → 奖励分量
    ax = axes[0]
    rows = [
        ('hit_and_land_opponent', 50.0, 30.0, r'精度 $30\cdot e^{-3d}$'),
        ('hit_but_net', -3.0, 10.0, ''),
        ('hit_but_out', -3.0, 10.0, ''),
        ('hit_but_land_self', -5.0, 10.0, ''),
        ('hit_but_no_land', 0.0, 10.0, ''),
        ('missed*', -50.0, 10.0, ''),
    ]
    yy = np.arange(len(rows))[::-1]
    for i, (nm, base, prox, _) in enumerate(rows):
        ax.barh(yy[i], base, color='#1f77b4' if base > 0 else '#d62728', height=0.55)
        ax.text(base + 1.2 if base > 0 else base - 1.2, yy[i],
                f'{base:+.0f}', va='center', ha='left' if base > 0 else 'right', fontsize=9)
    ax.set_yticks(yy, [r[0] for r in rows], fontsize=9)
    ax.axvline(0, color='k', lw=0.8)
    ax.set_xlabel('基础分量(reward)')
    ax.set_xlim(-62, 92); ax.grid(alpha=0.3, axis='x')
    # (b) 精度项与塑形项曲线 + 0.2 m 标注
    ax = axes[1]
    d = np.linspace(0, 0.8, 300)
    ax.plot(d, 30 * np.exp(-3 * d), color='#1f77b4', lw=1.6,
            label=r'精度项 $30\cdot e^{-3d}$')
    ax.plot(d, 10 * np.exp(-8 * d), color='#ff7f0e', lw=1.6,
            label=r'塑形项 $10\cdot e^{-8d}$')
    ax.plot([0.2], [30 * np.exp(-0.6)], 'o', color='#d62728', ms=6, zorder=3)
    ax.annotate('d=0.20 m → 精度项仅剩 16.5\n(损失 13.5 分 vs 成功 +50)',
                (0.2, 30 * np.exp(-0.6)), xytext=(0.33, 24),
                fontsize=8.5, color='#d62728',
                arrowprops=dict(arrowstyle='->', lw=0.8, color='#d62728'))
    ax.axvline(0.2, color='#d62728', ls=':', lw=0.9)
    ax.set_xlabel('落点距离 d (m)'); ax.set_ylabel('奖励分量'); ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3); ax.set_ylim(0, 32)
    save(fig, 'fig_5-1_reward',
         caption='v3 奖励结构与设计审查锚点: 左图为 outcome 基础分量(另有 proximity≤10 全时'
                 ' + speed≤5 仅击中), 右图为精度/塑形奖励随误差衰减'
                 '(2a 实测落点系统偏差 ≈0.20 m 处精度项仅剩 16.5, 损失 13.5 分 vs 成功 +50)')


# ---------------- 图 5-2 课程链血缘(复用仓库根图) ----------------
def fig52():
    src = os.path.join(os.path.dirname(ROOT), 'model_lineage.png')
    dst = os.path.join(OUT, 'fig_5-2_lineage.png')
    shutil.copy(src, dst)
    print('copied', dst)


# ---------------- 图 6-6 动作空间利用 ----------------
def fig66():
    m = np.load(os.path.join(DATA, 'action_audit.npz'), allow_pickle=True)
    s2a = m['audit2a'].item()['stats']
    s4b = m['audit4b'].item()['stats']
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.2))
    ax = axes[0]
    idx = np.arange(9)
    st2 = np.array([s['std'] for s in s2a])
    st4 = np.array([s['std'] for s in s4b])
    ax.bar(idx - 0.18, st2, width=0.36, color='#1f77b4', label='2a 单臂')
    ax.bar(idx + 0.18, st4, width=0.36, color='#2ca02c', label='4b 双臂对打')
    for i, (a, b) in enumerate(zip(st2, st4)):
        ax.text(i - 0.18, a + 0.02, f'{a:.3f}', ha='center', fontsize=7.5)
        ax.text(i + 0.18, b + 0.02, f'{b:.3f}', ha='center', fontsize=7.5)
    ax.axhline(0.05, color='#d62728', ls='--', lw=1.0)
    ax.text(8.6, 0.07, 'std=0.05 阈值\n(准死旋钮)', fontsize=8, color='#d62728', ha='right')
    ax.set_xticks(idx, AXES, fontsize=9)
    ax.set_ylabel('动作分布 std'); ax.legend(fontsize=9); ax.grid(alpha=0.3, axis='y')
    ax = axes[1]
    lo = [s['at_lo_pct'] for s in s4b]
    hi = [s['at_hi_pct'] for s in s4b]
    ax.bar(idx - 0.18, lo, width=0.36, color='#d62728', label='贴下界 %')
    ax.bar(idx + 0.18, hi, width=0.36, color='#ff7f0e', label='贴上界 %')
    for i, (a, b) in enumerate(zip(lo, hi)):
        if a > 0:
            ax.text(i - 0.18, a / 2, f'{a:.0f}%', ha='center', fontsize=8, color='w')
        if b > 0:
            ax.text(i + 0.18, b / 2, f'{b:.0f}%', ha='center', fontsize=8, color='w')
    ax.set_xticks(idx, AXES, fontsize=9)
    ax.set_ylabel('边界触达率 (%)'); ax.set_ylim(0, 110)
    ax.legend(fontsize=9, loc='upper right'); ax.grid(alpha=0.3, axis='y')
    save(fig, 'fig_6-6_action_usage',
         caption='动作空间利用审计: 9D 意图空间的有效自由度; 左图为 9D 动作各维标准差'
                 '(2a 单臂 vs 4b 双臂对打, 活跃旋钮仅 ~4 维, std=0.05 为准死旋钮阈值), '
                 '右图为 4b 边界触达率(swing_y 贴死下界 1.0, n_y 顶满上界 1.0)')


# ---------------- 图 7-2 单轴灵敏度 ----------------
def fig72():
    m = np.load(os.path.join(DATA, 'action_audit.npz'), allow_pickle=True)
    hits = m['hits']
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 6.6))
    for k, ax in enumerate(axes.ravel()):
        axis = [0, 1, 2, 6, 7, 8][k]
        name = AXES[axis]
        pts = [(h['delta'], h['land'][1]) for h in hits
               if h['axis'] == axis and h['outcome'] == 'hit_and_land_opponent'
               and h['land'] is not None]
        ntot = sum(1 for h in hits if h['axis'] == axis)
        if pts:
            d = np.array([p[0] for p in pts])
            ly = np.array([p[1] for p in pts])
            ax.scatter(d, ly, s=22, color='#1f77b4')
            if len(pts) >= 5:
                coef = np.polyfit(d, ly, 1)
                dd = np.linspace(d.min(), d.max(), 50)
                ax.plot(dd, coef[0] * dd + coef[1], 'k--', lw=1.0,
                        label=f'slope_y = {coef[0]:+.2f}')
                ax.legend(fontsize=8)
            else:
                ax.text(0.98, 0.06, '样本不足(其余扰动全部 miss)\n不拟合斜率',
                        ha='right', va='bottom', fontsize=8.5, color='#d62728',
                        transform=ax.transAxes)
        ax.axhline(1.0, color='#2ca02c', ls='--', lw=0.9)
        ax.axhline(1.37, color='#8c564b', ls=':', lw=0.9)
        ax.axhline(0.0, color='#8c564b', ls=':', lw=0.9)
        ax.set_xlabel('扰动 Δ (m 或 m/s)'); ax.set_ylabel('落点 y (m)')
        ax.grid(alpha=0.3)
    save(fig, 'fig_7-2_sensitivity',
         caption='意图到落点单轴灵敏度(2a, 固定来球/目标; 绿虚线=目标 y=1.0, '
                 '点线=网/底线; 各子图标题信息迁移: 成功回合数/总扰动回合数见正文; '
                 'swing_z 扰动数据超 pgfplots 数值上限, 本图为 PNG 位图嵌入)',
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
