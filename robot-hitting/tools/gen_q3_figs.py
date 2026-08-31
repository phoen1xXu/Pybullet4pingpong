"""报告三 Q3 插图生成: 图 4-1/4-2/4-3/4-4/5-2/5-3/5-4/7-1 + 状态机路径表。

数据: data/q3/*.npz(q3_exp_*/q3_probe 输出); 输出: docs/q3_figs/ 下双格式:
  *.png(200dpi, markdown 预览用) + *.tikz(UTF-8, LaTeX 矢量嵌入, caption 见 fig_captions.md)。
tikz 管线依赖 tools/tikz_compat.py 兼容层(mpl 3.11 × tikzplotlib 0.10.1)。
"""
import os
import re

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import tikz_compat  # noqa: F401  必须先于 tikzplotlib import
import tikzplotlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data', 'q3')
OUT = os.path.join(ROOT, 'docs', 'q3_figs')
os.makedirs(OUT, exist_ok=True)

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 200

CAPTIONS = {}


def load(name):
    return np.load(os.path.join(DATA, name), allow_pickle=True)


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
    md = ['# Q3 图注建议(从图内标题迁移, 供报告 LaTeX caption 直接引用)', '',
          '> 注: 下列图无 tikz 版本(仅 png)时, LaTeX 中仍按图片嵌入: '
          '`\\includegraphics{...}` 或 pandoc 引用 png。', '']
    for name in sorted(CAPTIONS):
        has_tikz = os.path.exists(os.path.join(OUT, name + '.tikz'))
        cap = CAPTIONS[name].replace('%', '\\%')
        md.append('- `%s%s`: %s' % (name, '.tikz' if has_tikz else '.png', cap))
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(md))
    print('captions ->', path)


def fig41():
    """图 4-1 风阻闭式解 vs 数值(竖直/水平两对 + 偏差子图)。"""
    m = load('aero.npz')
    t = m['t']
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.6))
    axes[0, 0].plot(t, m['z'], lw=1.6, label='PyBullet 数值')
    axes[0, 0].plot(t, m['za'], 'k--', lw=1.2, label='闭式解 $z-z_0$')
    axes[0, 0].set_ylabel('下落距离 (m)')
    axes[1, 0].plot(t, (m['z'] - m['za']) * 1000, color='#d62728', lw=1.1)
    axes[1, 0].axhline(0, color='k', lw=0.5)
    axes[1, 0].set_ylabel('偏差 (mm)'); axes[1, 0].set_xlabel('t (s)')
    axes[0, 1].plot(t, m['x'], lw=1.6, label='PyBullet 数值')
    axes[0, 1].plot(t, m['xa'], 'k--', lw=1.2, label='闭式解')
    axes[0, 1].set_ylabel('x (m)')
    axes[1, 1].plot(t, (m['x'] - m['xa']) * 1000, color='#d62728', lw=1.1)
    axes[1, 1].axhline(0, color='k', lw=0.5)
    axes[1, 1].set_xlabel('t (s)')
    axes[0, 0].legend(fontsize=8); axes[0, 1].legend(fontsize=8)
    for ax in axes.ravel():
        ax.grid(alpha=0.3)
    save(fig, 'fig_4-1_aero',
         caption='风阻模型闭式解 vs PyBullet 数值(β=%.4f /m, $v_t$=%.3f m/s): '
                 '上半竖直自由落体(重力+风阻, 从 z=5 m)/水平纯减速(v0=6.5 m/s), '
                 '下半为偏差, 最大 %.1f/%.1f mm(后者含 1ms 标签相位偏移)'
                 % (m['beta'], m['vt'], np.max(np.abs(m['err_v'])) * 1e3,
                    np.max(np.abs(m['err_h'])) * 1e3))


def fig42():
    """图 4-2 e_eff(V) 三带曲线(拍/台) + 论文等效虚线。"""
    m = load('paddle_probe.npz')
    tt = m['table'].item()
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    ax.semilogx(m['V'], m['e'], 'o-', color='#1f77b4', lw=1.6, label='球-拍面(rest 1.0×1.0)')
    ax.semilogx(tt['V'], tt['e'], 's-', color='#2ca02c', lw=1.6, label='球-台面(rest 1.0×1.0)')
    ax.axvspan(0.45, 0.7, color='#cccccc', alpha=0.4)
    ax.axvspan(0.75, 2.6, color='#ffdd99', alpha=0.4)
    ax.axhspan(1.0, 1.05, color='#1f77b4', alpha=0.05)
    sc = m['scan'].item()
    ax.axhline(sc['table'][2, 2], color='#2ca02c', ls='--', lw=1.0,
               label='论文 Tuned 原始值等效: 台 0.766 / 拍 0.815')
    ax.axhline(sc['paddle'][2, 2], color='#1f77b4', ls='--', lw=1.0)
    ax.annotate('粘滞死区\n(球不回弹)', (0.55, 0.05), fontsize=8, ha='center')
    ax.annotate('过渡带\n(步长相位伪影)', (1.5, 0.55), fontsize=8, ha='center')
    ax.annotate('操作域 e≈1.0', (5.0, 0.93), fontsize=9,
                arrowprops=dict(arrowstyle='->', lw=0.8), xytext=(1.2, 1.35))
    ax.set_xlabel('法向冲击速度 V (m/s)'); ax.set_ylabel('有效恢复系数 $e_{eff}$')
    ax.set_ylim(-0.05, 1.45); ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc='lower right')
    save(fig, 'fig_4-2_eff',
         caption='有效恢复系数的速度依赖(1ms 子步、env 同口径): 球-拍面与球-台面实验点, '
                 '论文 Tuned 原始值等效线(台 0.766 / 拍 0.815), 色带为粘滞死区/过渡带/操作域')


def fig43():
    """图 4-3 组合律矩阵(6.5 m/s 十字扫描) vs 乘积律。"""
    m = load('paddle_probe.npz')
    sc = m['scan'].item()
    es = [0.7, 0.8, 0.9, 1.0]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.0))
    for ax, tag in zip(axes[:2], ['table', 'paddle']):
        g = sc[tag]
        im = ax.imshow(g, cmap='YlGnBu', vmin=0.4, vmax=1.05)
        ax.set_xticks(range(4), [f'{e:.1f}' for e in es])
        ax.set_yticks(range(4), [f'{e:.1f}' for e in es])
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f'{g[i, j]:.3f}', ha='center', va='center', fontsize=9)
        ax.set_xlabel('球 restitution'); ax.set_ylabel('表面 restitution')
        fig.colorbar(im, ax=ax, fraction=0.046)
    ax3 = axes[2]
    ax3.plot([0.5, 1.0], [0.5, 1.0], 'k--', lw=0.8)
    for tag, c in [('table', '#2ca02c'), ('paddle', '#1f77b4')]:
        g = sc[tag]
        mu = np.array(es)[:, None] * np.array(es)[None, :]
        ax3.plot(mu.ravel(), g.ravel(), '.', color=c, ms=5, label=tag)
    ax3.set_xlabel('乘积律 $e_s\cdot e_b$'); ax3.set_ylabel('实测 $e_{eff}$ @6.5 m/s')
    ax3.legend(fontsize=8); ax3.grid(alpha=0.3)
    save(fig, 'fig_4-3_combo',
         caption='操作速度域组合律: $e_{eff}$ ≈ $e_s\cdot e_b$(台面另乘 ≈0.95 损耗): '
                 '左/中为 4×4 交叉扫描热图(球 restitution × 表面 restitution), 右为实测 vs 乘积律')


def fig44():
    """图 4-4 斜向命中几何(入射/出射与摩擦拉正 + 自旋吸收)。"""
    m = load('paddle_probe.npz')
    o = m['obli'].item()['0.0']
    vin_t, vin_n = 6.5 * 0.3 / np.sqrt(1.09), -6.5 / np.sqrt(1.09)
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.arrow(0, 0, vin_t, vin_n, head_width=0.25, color='#d62728', lw=1.8,
             length_includes_head=True, label='入射 $v_{in}$ (16.7°)')
    ax.arrow(0, 0, o['vt'], o['vn'], head_width=0.25, color='#1f77b4', lw=1.8,
             length_includes_head=True, label='出射 $v_{out}$ (14.2°)')
    ax.axhline(0, color='k', lw=0.6)
    ax.annotate('法向 n', (0.8, 0.1), fontsize=9)
    ax.annotate(r'切向 $\hat t$', (2.2, 0.25), fontsize=9)
    ax.annotate('摩擦把出射拉向法向\n$v_t$: 1.87→1.59 m/s\n$e_{eff}$=%.3f' % o['e'],
                (-1.2, 3.6), fontsize=9)
    ax.annotate('自旋 ±100 rad/s → 出射 ω\'=0.00\n(1ms 接触内被摩擦冲量全吸收)',
                (0.3, -2.6), fontsize=9)
    ax.set_aspect('equal'); ax.grid(alpha=0.3)
    ax.set_xlabel('切向分量 (m/s)'); ax.set_ylabel('法向分量 (m/s)')
    ax.legend(fontsize=8, loc='lower right')
    save(fig, 'fig_4-4_oblique',
         caption='斜向命中(0.3 分量)拍面出射几何: 入射 $v_{in}$ 与出射 $v_{out}$ 矢量, '
                 '摩擦把出射拉向法向, 自旋 ±100 rad/s 在 1ms 接触内被摩擦冲量全部吸收')


def fig52():
    """图 5-2 裁判事件时间线(现场捕捉) + 采样窗检出率对照。"""
    import sys
    sys.path.insert(0, ROOT)
    import pybullet as p
    from src.v2.ball import BALL_DYNAMICS, step_aero
    from src.v2.referee import Referee
    cid = p.connect(p.DIRECT)
    p.setTimeStep(0.001, physicsClientId=cid)
    p.setGravity(0, 0, -9.81, physicsClientId=cid)
    table = p.loadURDF(os.path.join(ROOT, 'src/v2/assets/table/pingpong_table5.urdf'),
                       basePosition=[0, 0, 0], useFixedBase=True, physicsClientId=cid)
    ref = Referee(p, table, -1, None, cid=cid)
    bid = p.loadURDF(os.path.join(ROOT, 'src/v2/assets/ball/urdf/ball.urdf'),
                     basePosition=[0.3, -0.8, 0.836], physicsClientId=cid)
    p.resetBaseVelocity(bid, [0, 6.5, 0], [0, 0, 0], physicsClientId=cid)
    p.changeDynamics(bid, -1, **BALL_DYNAMICS, physicsClientId=cid)
    ev_t, ev_k = [], []
    for k in range(500):
        step_aero(p, [bid], cid=cid)
        p.stepSimulation(physicsClientId=cid)
        for e in ref.step(bid):
            ev_t.append(k * 0.001); ev_k.append(e)
    p.removeBody(bid, physicsClientId=cid)
    p.disconnect(cid)
    e = load('events.npz')
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for i, (t, kk) in enumerate(zip(ev_t, ev_k)):
        axes[0].axvline(t, color='#1f77b4' if kk != 'NET' else '#d62728',
                        lw=2.0, alpha=0.8)
        axes[0].text(t, 0.5 + (i % 2) * 0.4, kk, fontsize=9, ha='center')
    axes[0].set_xlim(0.09, 0.18); axes[0].set_ylim(0, 1.6)
    axes[0].set_xlabel('t (s)'); axes[0].set_yticks([])
    labs, vals = ['1ms 每步裁判', '10ms 聚合(旧)'], [e['detect_1ms'], e['detect_10ms']]
    bars = axes[1].bar(labs, vals, color=['#1f77b4', '#d62728'], width=0.5)
    for b, v in zip(bars, vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.5, f'{v}/40', ha='center')
    axes[1].set_ylabel('TABLE_ARM 检出 (n=40)')
    axes[1].set_ylim(0, 48)
    save(fig, 'fig_5-2_referee',
         caption='裁判 1ms 下沉的判定依据(漏检修复前后): 左图为事件时间线(单次发球: '
                 '触台→触网→再触台; 接触寿命=1 子步), 右图为采样窗对照 '
                 '(6.7 m/s 撞击, 接触寿命均 1 ms)')


def fig53():
    """图 5-3 发球落点散点 + 论文包络(div=10)。"""
    import sys
    sys.path.insert(0, ROOT)
    from src.v2.ball import DISTRIBUTIONS
    m = load('serve_dist.npz')
    sc = m['scan'].item()
    lands = sc[10][2]
    d = DISTRIBUTIONS['baseline']
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    inside = ((lands[:, 0] >= d['land_x'][0]) & (lands[:, 0] <= d['land_x'][1]) &
              (lands[:, 1] >= d['land_y'][0]) & (lands[:, 1] <= d['land_y'][1]))
    ax.scatter(lands[~inside, 0], lands[~inside, 1], s=8, color='#d62728', alpha=0.6,
               label='包络外(%d)' % (~inside).sum())
    ax.scatter(lands[inside, 0], lands[inside, 1], s=8, color='#1f77b4', alpha=0.6,
               label='包络内(%.1f%%)' % (100.0 * inside.mean()))
    ax.add_patch(plt.Rectangle((d['land_x'][0], d['land_y'][0]),
                               d['land_x'][1] - d['land_x'][0],
                               d['land_y'][1] - d['land_y'][0],
                               fill=False, color='k', lw=1.2, label='论文落点包络'))
    ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    save(fig, 'fig_5-3_serve',
         caption='基线发球首个本侧台触点分布(div=10, n=%d): 红点为包络外, '
                 '蓝点为包络内(占比见图例)' % len(lands))


def fig54():
    """图 5-4 σ 校准: 过网失败率 + 包络内比例 vs div。"""
    m = load('serve_dist.npz')
    sc = m['scan'].item()
    divs = [7, 8, 10]
    fail = [sc[k][0] for k in divs]
    envp = [sc[k][3] for k in divs]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    bars = ax.bar([str(k) for k in divs], fail, color='#d62728', width=0.45)
    ax.axhline(1.0, color='k', ls='--', lw=1.0, label='校准目标 ≤1%')
    for b, v in zip(bars, fail):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f'{v:.2f}%', ha='center')
    ax.set_ylabel('过网失败率 (n=300)'); ax.set_xlabel('σ = 箱宽 / div')
    ax.legend(fontsize=9)
    ax2 = ax.twinx()
    ax2.plot([str(k) for k in divs], envp, 'o-', color='#1f77b4', lw=1.4)
    for k, v in zip(divs, envp):
        ax2.annotate(f'{v:.1f}%', (str(k), v), textcoords='offset points',
                     xytext=(0, 6), fontsize=8, color='#1f77b4')
    ax2.set_ylabel('落点包络内比例 (%)', color='#1f77b4')
    ax2.set_ylim(70, 100)
    save(fig, 'fig_5-4_sigma',
         caption='σ 校准曲线(2.7g 质量修正后): 左轴过网失败率(n=300, 目标 ≤1%%), '
                 '右轴落点包络内比例; 横轴 σ = 箱宽 / div')


def fig71():
    """图 7-1 冒烟: 步数分布(三组) + 被动触球率。"""
    m = load('env_behavior.npz')
    sm = m['smoke'].item()
    tags = ['init_zero', 'zeropose_zero', 'init_rand']
    labs = ['INIT 位姿·静止', '全零位姿·静止', 'INIT·随机策略']
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    colors = ['#1f77b4', '#d62728', '#2ca02c']
    for ax_pad, (t, lab, c) in enumerate(zip(tags, labs, colors)):
        steps = sm[t][0]
        axes[0].hist(steps, bins=np.arange(0, 90, 4), histtype='step',
                     lw=1.6, color=c, label=f'{lab}: μ={steps.mean():.1f}')
    axes[0].set_xlabel('回合步数'); axes[0].set_ylabel('频次')
    axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)
    touch = np.array([sm[t][1] for t in tags]) / 40.0 * 100
    bars = axes[1].bar(labs, touch, color=colors, width=0.5)
    for b, v in zip(bars, touch):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.4, f'{v:.0f}%', ha='center')
    axes[1].set_ylabel('被动触球率 (%)'); axes[1].set_ylim(0, 30)
    save(fig, 'fig_7-1_smoke',
         caption='随机策略冒烟与环境统计: 左图 40 集/组回合步数分布, '
                 '右图 PADDLE_ARM 被动触球事件率(仓库记录 18%/0% 对照)')


def state_paths_md():
    """表 5-1 状态机全路径(2 胜 13 负, 提取自 test_state_machine.py)。"""
    wins = [
        ('直接命中', ['TABLE_ARM', 'PADDLE_ARM', 'TABLE_OPP', 'GROUND']),
        ('先网后台', ['TABLE_ARM', 'PADDLE_ARM', 'NET', 'TABLE_OPP', 'NET']),
    ]
    loses = [
        ('发球落地', ['GROUND']),
        ('发球撞网', ['NET']),
        ('发球落对方半台', ['TABLE_OPP']),
        ('发球直接打拍(坏球)', ['PADDLE_ARM']),
        ('本侧台双弹(漏接)', ['TABLE_ARM', 'TABLE_ARM']),
        ('弹起后未被击', ['TABLE_ARM', 'TABLE_OPP']),
        ('回球落本侧(短球)', ['TABLE_ARM', 'PADDLE_ARM', 'TABLE_ARM']),
        ('回球落地', ['TABLE_ARM', 'PADDLE_ARM', 'GROUND']),
        ('触网后二次触网未过', ['TABLE_ARM', 'PADDLE_ARM', 'NET', 'NET']),
        ('触网后落回本侧', ['TABLE_ARM', 'PADDLE_ARM', 'NET', 'TABLE_ARM']),
        ('触网后落地', ['TABLE_ARM', 'PADDLE_ARM', 'NET', 'GROUND']),
        ('发球打机器人身体', ['ROBOT_BODY']),
        ('回球误打身体', ['TABLE_ARM', 'PADDLE_ARM', 'ROBOT_BODY']),
    ]
    lines = ['# 状态机全路径表(表 5-1 素材, test_state_machine.py 提取)', '',
             '## 胜利序列(2)', '', '| # | 语义 | 事件序列 |', '|---|---|---|']
    for i, (sem, evs) in enumerate(wins, 1):
        lines.append(f'| {i} | {sem} | {" → ".join(evs)} |')
    lines += ['', '## 失利序列(13)', '', '| # | 语义 | 事件序列 |', '|---|---|---|']
    for i, (sem, evs) in enumerate(loses, 1):
        lines.append(f'| {i} | {sem} | {" → ".join(evs)} |')
    path = os.path.join(OUT, 'state_machine_paths.md')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('saved', path)


if __name__ == '__main__':
    for fn in (fig41, fig42, fig43, fig44, fig52, fig53, fig54, fig71,
               state_paths_md):
        try:
            fn()
        except Exception as ex:
            import traceback
            print(f'  [skip {fn.__name__}] {ex}')
            traceback.print_exc()
    dump_captions()
