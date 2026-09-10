"""报告三 Q3 插图生成: 数据图 4-1/4-2/4-3/4-4/5-2/5-3/5-4/7-1 + 状态机路径表。

数据: data/q3/*.npz(q3_exp_*/q3_probe 输出); 输出: docs/q3_figs/ 下三格式:
  *.png(300dpi, markdown 预览) + *.pdf(矢量, LaTeX 管线嵌入, 文字可选中)
  + *.tikz(UTF-8, preview 手册矢量嵌入, caption 见 fig_captions.md)。
tikz 管线依赖 tools/tikz_compat.py 兼容层(mpl 3.11 × tikzplotlib 0.10.1)。
风格: figstyle 期刊基座, 全部按最终印刷尺寸设计(COL_W 3.5 / FULL_W 7.16 in)。
"""
import os
import re

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import tikz_compat  # noqa: F401  必须先于 tikzplotlib import
import tikzplotlib

import figstyle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data', 'q3')
OUT = os.path.join(ROOT, 'docs', 'q3_figs')
os.makedirs(OUT, exist_ok=True)

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
figstyle.apply()  # 期刊风格: 印刷尺寸口径, 去顶右脊线, 浅网格, 7-9pt 字号, pdf fonttype 42

BLUE, GREEN, RED, ORANGE = (figstyle.BLUE, figstyle.GREEN, figstyle.RED,
                            figstyle.ORANGE)
COL_W, FULL_W = figstyle.COL_W, figstyle.FULL_W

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


def save(fig, name, caption=None, tikz=True, tex_width=r'\textwidth', raster=False):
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
    """图 4-1 风阻闭式解 vs 数值(竖直/水平两对 + 偏差子图)。FULL_W 双面板组。"""
    m = load('aero.npz')
    t = m['t']
    fig, axes = plt.subplots(2, 2, figsize=(FULL_W, 2.9))
    axes[0, 0].plot(t, m['z'], color=BLUE, label='数值解')
    axes[0, 0].plot(t, m['za'], color='k', ls='--', lw=1.0, label='闭式解')
    axes[0, 0].set_ylabel('下落距离 (m)')
    axes[1, 0].plot(t, (m['z'] - m['za']) * 1000, color=RED, lw=1.0)
    axes[1, 0].axhline(0, color='k', lw=0.5)
    axes[1, 0].set_ylabel('偏差 (mm)')
    axes[1, 0].set_xlabel('t (s)')
    axes[0, 1].plot(t, m['x'], color=BLUE, label='数值解')
    axes[0, 1].plot(t, m['xa'], color='k', ls='--', lw=1.0, label='闭式解')
    axes[0, 1].set_ylabel('x (m)')
    axes[1, 1].plot(t, (m['x'] - m['xa']) * 1000, color=RED, lw=1.0)
    axes[1, 1].axhline(0, color='k', lw=0.5)
    axes[1, 1].set_xlabel('t (s)')
    # 图例移净空: (a) 曲线终点在右下→图例右上; (b) 位移曲线沿左下→右上对角线,
    # 右上/左下两角都在线上→右下(曲线终端在顶部, 下方净空)
    figstyle.legend(axes[0, 0], loc='upper right')
    figstyle.legend(axes[0, 1], loc='lower right')
    figstyle.panel(axes[0, 0], 'a', dx=-0.30)
    figstyle.panel(axes[0, 1], 'b', dx=-0.24)
    save(fig, 'fig_4-1_aero',
         caption='风阻模型闭式解 vs 数值解(β=%.4f /m, $v_t$=%.3f m/s): '
                 '(a) 竖直自由落体(重力+风阻, 从 z=5 m), (b) 水平纯减速(v0=6.5 m/s); '
                 '下排为偏差, 最大 %.1f/%.1f mm(后者含 1ms 标签相位偏移)'
                 % (m['beta'], m['vt'], np.max(np.abs(m['err_v'])) * 1e3,
                    np.max(np.abs(m['err_h'])) * 1e3))


def fig42():
    """图 4-2 e_eff(V) 三带曲线(拍/台) + 论文等效虚线。COL_W 单面板。"""
    m = load('paddle_probe.npz')
    tt = m['table'].item()
    fig, ax = plt.subplots(figsize=(COL_W, 2.9))
    # axvspan 边线 lw=0: 全高竖直边线会穿越图例文字(审计 text-stroke)
    ax.axvspan(0.15, 0.7, color='#999999', alpha=0.18, lw=0)
    ax.axvspan(0.75, 2.6, color=ORANGE, alpha=0.12, lw=0)
    ax.semilogx(m['V'], m['e'], 'o-', color=BLUE, ms=3, lw=1.2,
                label='球-拍面(rest 1.0×1.0)')
    ax.semilogx(tt['V'], tt['e'], 's-', color=GREEN, ms=3, lw=1.2,
                label='球-台面(rest 1.0×1.0)')
    sc = m['scan'].item()
    # 论文调优基线([1] 附录 J 表 VIII): 台 0.9×球 0.9 -> 实测格 [2,2]=0.766;
    # 拍 0.7×球 0.9 -> 实测格 [0,2]=0.639(五轮评审更正: 原误取拍 [2,2]=0.815)
    ax.axhline(sc['table'][2, 2], color=GREEN, ls='--', lw=0.8)
    ax.axhline(sc['paddle'][0, 2], color=BLUE, ls='--', lw=0.8,
               label='论文调优值等效: 台 0.766 / 拍 0.639')
    ax.annotate('粘滞死区\n(球贴住不回弹)', (0.33, 0.18), fontsize=6.5, ha='center')
    ax.annotate('过渡带\n(相位伪影)', (1.62, 0.26), fontsize=6.5, ha='center')
    ax.annotate('操作域\n$e\\approx$1.0', (5.2, 1.12), fontsize=6.5, ha='center')
    ax.set_xticks([0.2, 0.5, 1, 2, 3, 6.5], ['0.2', '0.5', '1', '2', '3', '6.5'])
    ax.minorticks_off()
    ax.set_xlim(0.15, 8.5)
    ax.set_xlabel('法向冲击速度 V (m/s)')
    ax.set_ylabel('有效恢复系数 $e_{eff}$')
    ax.set_ylim(-0.08, 1.35)
    figstyle.legend(ax, loc='upper left', fontsize=6.2)
    save(fig, 'fig_4-2_eff',
         caption='有效恢复系数的速度依赖(1ms 子步、env 同口径): 球-拍面与球-台面实验点, '
                 '虚线为论文调优值等效(台 0.766 / 拍 0.639), 色带为粘滞死区/过渡带/操作域; '
                 '死区实测 e_eff 为数值零(球贴住, 接触持续超 1 s)')


def fig43():
    """图 4-3 组合律矩阵(6.5 m/s 十字扫描) vs 乘积律。FULL_W 三面板。"""
    m = load('paddle_probe.npz')
    sc = m['scan'].item()
    es = [0.7, 0.8, 0.9, 1.0]
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.3))
    for ax, tag in zip(axes[:2], ['table', 'paddle']):
        g = sc[tag]
        im = ax.imshow(g, cmap='YlGnBu', vmin=0.4, vmax=1.05)
        ax.set_xticks(range(4), [f'{e:.1f}' for e in es])
        ax.set_yticks(range(4), [f'{e:.1f}' for e in es])
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f'{g[i, j]:.3f}', ha='center', va='center', fontsize=6.2)
        ax.set_xlabel('球恢复系数')
        ax.set_ylabel('表面恢复系数')
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046)
    ax3 = axes[2]
    ax3.plot([0.5, 1.0], [0.5, 1.0], 'k--', lw=0.8)
    for tag, c, lab in [('table', GREEN, '球-台面'), ('paddle', BLUE, '球-拍面')]:
        g = sc[tag]
        mu = np.array(es)[:, None] * np.array(es)[None, :]
        ax3.plot(mu.ravel(), g.ravel(), '.', color=c, ms=4, label=lab)
    ax3.set_xlabel('乘积律 $e_s\\cdot e_b$')
    ax3.set_ylabel('实测 $e_{eff}$ @6.5 m/s')
    ax3.legend(loc='upper left')
    figstyle.panel(axes[0], 'a', dx=-0.42)
    figstyle.panel(axes[1], 'b', dx=-0.42)
    figstyle.panel(axes[2], 'c', dx=-0.30)
    save(fig, 'fig_4-3_combo',
         caption='操作速度域组合律: $e_{eff}$ ≈ $e_s\\cdot e_b$(台面另乘 ≈0.95 损耗): '
                 '(a)(b) 为 4×4 交叉扫描热图(球 × 表面恢复系数), (c) 为实测对乘积律的吻合度')


def fig44():
    """图 4-4 斜向命中几何(入射/出射与摩擦拉正 + 自旋吸收)。COL_W 示意。"""
    m = load('paddle_probe.npz')
    o = m['obli'].item()['0.0']
    vin_t, vin_n = 6.5 * 0.3 / np.sqrt(1.09), -6.5 / np.sqrt(1.09)
    fig, ax = plt.subplots(figsize=(COL_W, 3.5))
    ax.axhline(0, color='k', lw=0.6)
    ax.arrow(0, 0, vin_t, vin_n, head_width=0.3, color=RED, lw=1.4,
             length_includes_head=True)
    ax.arrow(0, 0, o['vt'], o['vn'], head_width=0.3, color=BLUE, lw=1.4,
             length_includes_head=True)
    # 图内文字一律平实中文(§2.11): mathtext 上下标设计值 0.7×7pt=4.9pt, 缩放嵌入必破 5pt 地板
    ax.annotate('入射(16.7°)', (vin_t + 0.12, vin_n), color=RED,
                fontsize=7, ha='left', va='center')
    ax.annotate('出射(14.2°)', (o['vt'] + 0.12, o['vn']), color=BLUE,
                fontsize=7, ha='left', va='center')
    ax.annotate('切向', (3.05, 0.2), fontsize=7, ha='center')
    ax.annotate('法向', (0.1, 6.9), fontsize=7, ha='left')
    ax.annotate('摩擦把出射拉向法向\n切向分量 1.87→1.59 m/s\n有效恢复系数 %.3f' % o['e'],
                (-2.75, 4.6), fontsize=7, ha='left')
    ax.annotate("自旋 ±100 rad/s → 出射 ω'=0.00\n(1 ms 接触内被摩擦冲量全吸收)",
                (-2.75, -6.5), fontsize=7, ha='left')
    ax.set_xlim(-2.9, 3.7)
    ax.set_ylim(-7.5, 7.6)
    ax.set_xlabel('切向分量 (m/s)')
    ax.set_ylabel('法向分量 (m/s)')
    save(fig, 'fig_4-4_oblique',
         caption='斜向命中(0.3 分量)拍面出射几何: 入射与出射速度矢量, '
                 '摩擦把出射拉向法向, 自旋 ±100 rad/s 在 1 ms 接触内被摩擦冲量全部吸收')


def fig52():
    """图 5-2 裁判事件时间线(现场捕捉) + 采样窗检出率对照。FULL_W 双面板。"""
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
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.0))
    for i, (t, kk) in enumerate(zip(ev_t, ev_k)):
        axes[0].axvline(t, color=RED if kk == 'NET' else BLUE, lw=1.6, alpha=0.85)
        axes[0].text(t + 0.0012, 0.5 + (i % 2) * 0.4, kk, fontsize=6.5, ha='left')
    axes[0].set_xlim(0.09, 0.18); axes[0].set_ylim(0, 1.6)
    axes[0].set_xlabel('t (s)'); axes[0].set_yticks([])
    labs, vals = ['1 ms 每步裁判', '10 ms 聚合(旧)'], [e['detect_1ms'], e['detect_10ms']]
    bars = axes[1].bar(labs, vals, color=[BLUE, RED], width=0.5)
    for b, v in zip(bars, vals):
        # 抬高数字: 零高度柱体的退化底边距数字过近会触发碰撞审计
        axes[1].text(b.get_x() + b.get_width() / 2, v + 1.6, f'{v}/40', ha='center',
                     fontsize=7)
    axes[1].set_ylabel('TABLE_ARM 检出 (n=40)')
    axes[1].set_ylim(0, 48)
    figstyle.panel(axes[0], 'a', dx=-0.06)
    figstyle.panel(axes[1], 'b', dx=-0.22)
    save(fig, 'fig_5-2_referee',
         caption='逐子步事件判定的依据: (a) 单次发球事件时间线(触台→触网→再触台, '
                 '接触寿命=1 子步), (b) 两套裁判的 TABLE_ARM 检出对照'
                 '(6.7 m/s 撞击 40 次, 10 ms 聚合全部漏检)')


def fig53():
    """图 5-3 发球落点散点 + 论文包络(div=10)。COL_W。"""
    import sys
    sys.path.insert(0, ROOT)
    from src.v2.ball import DISTRIBUTIONS
    m = load('serve_dist.npz')
    sc = m['scan'].item()
    lands = sc[10][2]
    d = DISTRIBUTIONS['baseline']
    fig, ax = plt.subplots(figsize=(COL_W, COL_W / 1.05))
    inside = ((lands[:, 0] >= d['land_x'][0]) & (lands[:, 0] <= d['land_x'][1]) &
              (lands[:, 1] >= d['land_y'][0]) & (lands[:, 1] <= d['land_y'][1]))
    ax.scatter(lands[~inside, 0], lands[~inside, 1], s=6, color=RED, alpha=0.6,
               label='包络外(%d)' % (~inside).sum())
    ax.scatter(lands[inside, 0], lands[inside, 1], s=6, color=BLUE, alpha=0.6,
               label='包络内(%.1f%%)' % (100.0 * inside.mean()))
    ax.add_patch(plt.Rectangle((d['land_x'][0], d['land_y'][0]),
                               d['land_x'][1] - d['land_x'][0],
                               d['land_y'][1] - d['land_y'][0],
                               fill=False, color='k', lw=1.0, label='论文落点包络'))
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    ax.legend(loc='lower left', fontsize=6.5)
    save(fig, 'fig_5-3_serve',
         caption='基线发球首个本侧台触点分布(div=10, n=%d): 蓝点为包络内(占比见图例), '
                 '红点为包络外' % len(lands))


def fig54():
    """图 5-4 σ 校准: 过网失败率 + 包络内比例 vs div。COL_W 双轴。"""
    m = load('serve_dist.npz')
    sc = m['scan'].item()
    divs = [7, 8, 10]
    fail = [sc[k][0] for k in divs]
    envp = [sc[k][3] for k in divs]
    fig, ax = plt.subplots(figsize=(COL_W, 2.7))
    xs = np.arange(len(divs))
    bars = ax.bar(xs, fail, color=RED, width=0.45)
    ax.set_xticks(xs, [str(k) for k in divs])
    ax.axhline(1.0, color='k', ls='--', lw=0.8, label='校准目标 ≤1%')
    for b, v in zip(bars, fail):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.10, f'{v:.2f}%', ha='center',
                fontsize=7)
    ax.set_ylabel('过网失败率 (n=300)')
    ax.set_xlabel('σ = 箱宽 / div')
    ax.set_ylim(0, 7.2)
    ax.legend(loc='upper right', fontsize=6.5)
    ax2 = ax.twinx()
    ax2.plot(xs, envp, 'o-', color=BLUE, lw=1.2, ms=3)
    for x, v in zip(xs, envp):
        # 标签移到标记点下方: 折线上升段会穿越标记点上方的标签(白底骗不过几何审计)
        ax2.annotate(f'{v:.1f}%', (x, v), textcoords='offset points',
                     xytext=(0, -16), fontsize=6.5, color=BLUE, ha='center',
                     zorder=6, bbox=dict(fc='white', ec='none', alpha=0.85,
                                         pad=0.6))
    ax2.set_ylabel('落点包络内比例 (%)', color=BLUE)
    ax2.set_ylim(70, 100)
    ax2.spines['top'].set_visible(False)
    save(fig, 'fig_5-4_sigma',
         caption='σ 校准曲线: 左轴过网失败率(n=300, 目标 ≤1%), 右轴落点包络内比例; '
                 '横轴 σ = 箱宽 / div, 收紧单调改善两条指标')


def fig71():
    """图 7-1 冒烟: 步数分布(三组) + 被动触球率。FULL_W 双面板。"""
    m = load('env_behavior.npz')
    sm = m['smoke'].item()
    tags = ['init_zero', 'zeropose_zero', 'init_rand']
    labs = ['初始位姿·静止', '全零位姿·静止', '初始位姿·随机策略']
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.2))
    for t, lab, c in zip(tags, labs, [BLUE, RED, GREEN]):
        steps = sm[t][0]
        axes[0].hist(steps, bins=np.arange(0, 90, 4), histtype='step',
                     lw=1.2, color=c, label=f'{lab}: μ={steps.mean():.1f}')
    axes[0].set_xlabel('回合步数')
    axes[0].set_ylabel('频次')
    axes[0].legend(fontsize=6.2)
    touch = np.array([sm[t][1] for t in tags]) / 40.0 * 100
    bars = axes[1].bar(labs, touch, color=[BLUE, RED, GREEN], width=0.5)
    for b, v in zip(bars, touch):
        # 同 fig_5-2: 零高度柱体数字抬高, 远离底边退化笔画
        axes[1].text(b.get_x() + b.get_width() / 2, v + 1.2, f'{v:.0f}%', ha='center',
                     fontsize=7)
    axes[1].set_ylabel('被动触球率 (%)')
    axes[1].set_ylim(0, 30)
    figstyle.panel(axes[0], 'a', dx=-0.14)
    figstyle.panel(axes[1], 'b', dx=-0.24)
    save(fig, 'fig_7-1_smoke',
         caption='环境级行为统计: (a) 各组 40 集回合步数分布, (b) 被动触球事件率(三组对比)')


def fig21():
    """图 2-1 五环研究路径(调研→参数→交互→语义→平台)。FULL_W 流程。"""
    fig, ax = plt.subplots(figsize=(FULL_W, 1.45))
    steps = [
        ('规格调研', 'ITTF 官方规格\n品牌参数筛选', 'gray', '§4.1/§4.3'),
        ('参数标定', '三选一出处\n实验标定', 'blue', '§4'),
        ('交互物理', '恢复系数三带\n事件判定 1 ms', 'blue', '§4'),
        ('比赛规则', '状态机·发球\n奖励组件', 'green', '§5'),
        ('平台实现', 'Gym 环境\n系统验证覆盖', 'green', '§6'),
    ]
    w, h, y = 1.34, 0.78, 0.42
    xs = [0.15 + i * 1.62 for i in range(5)]
    for (t, d, role, sec), x in zip(steps, xs):
        figstyle.box(ax, t, x, y, w, h, role=role, detail=d)
        ax.text(x + w / 2, y - 0.16, sec, ha='center', va='center',
                fontsize=6.5, color='#888888')
    for i in range(4):
        figstyle.arrow(ax, (xs[i] + w + 0.03, y + h / 2),
                       (xs[i + 1] - 0.03, y + h / 2),
                       label=['映射', '收敛', '判定', '封装'][i], lab_dy=0.10)
    ax.set_xlim(0, 8.15)
    ax.set_ylim(0, 1.42)
    ax.set_axis_off()
    save(fig, 'fig_2-1_path', tikz=False,
         caption='五环研究路径: 规格调研、参数标定、交互物理、比赛规则、平台实现, '
                 '五环依次衔接、逐环推进(章节号见各环下方)')


def fig32():
    """图 3-2 坐标系示意(俯视图: 台面/网/发球带/落点包络/拍心)。COL_W。"""
    fig, ax = plt.subplots(figsize=(COL_W, 3.05))
    TW, TL = 1.525, 2.74
    ax.add_patch(plt.Rectangle((-TW / 2, -TL / 2), TW, TL, fc='#FAFAFA',
                               ec='#BBBBBB', lw=1.0))
    ax.plot([-TW / 2, TW / 2], [0, 0], color='#555555', lw=2.2)
    ax.text(-TW / 2 - 0.05, 0.06, '网', fontsize=7, ha='right', color='#555555')
    ax.text(0, TL / 2 - 0.14, '对方侧(抛球机), y > 0', fontsize=7,
            ha='center', color='#555555')
    ax.text(0, -TL / 2 + 0.14, '机器人侧, y < 0', fontsize=7,
            ha='center', color='#555555')
    ax.add_patch(plt.Rectangle((0.30, 1.47), 0.11, 0.47, fc=figstyle.TINT['blue'][1],
                               ec=figstyle.TINT['blue'][0], lw=1.0))
    ax.text(0.46, 1.70, '发球\n起点带', fontsize=6.5, color=figstyle.BLUE, va='center')
    ax.add_patch(plt.Rectangle((0.18, -0.73), 0.24, 0.36, fc=figstyle.TINT['green'][1],
                               ec=figstyle.TINT['green'][0], lw=1.0))
    ax.text(0.14, -0.55, '落点包络\n(本侧台)', fontsize=6.5, color=figstyle.GREEN,
            va='center', ha='right')
    ax.plot([0.332], [-1.695], 'o', ms=5, color=figstyle.RED)
    ax.text(0.44, -1.66, '拍心 P0', fontsize=6.5, color=figstyle.RED, va='center')
    figstyle.arrow(ax, (0, -0.12), (0.52, -0.12), color='#1A1A1A', lw=1.0, mut=9)
    ax.text(0.56, -0.12, 'x', fontsize=8, style='italic', va='center')
    figstyle.arrow(ax, (0, 0), (0, 0.52), color='#1A1A1A', lw=1.0, mut=9)
    ax.text(0.07, 0.52, 'y', fontsize=8, style='italic')
    ax.text(-1.08, -2.28,
            'z 轴竖直向上; 发球分布的 z 相对台面上表面(绝对高度 = 0.76 m + 相对值)',
            fontsize=6.2, ha='left', color='#888888')
    ax.set_xlim(-1.15, 1.05)
    ax.set_ylim(-2.42, 1.52)
    ax.set_aspect('equal')
    ax.set_axis_off()
    save(fig, 'fig_3-2_frame', tikz=False,
         caption='场景坐标系(俯视): 原点在台面中心, y 轴正方向为对方侧(抛球机侧); '
                 '蓝色为发球起点带(基线档), 绿色为论文落点包络, 红点为拍心初始位置 P0')


def fig51():
    """图 5-1 状态机迁移图(七状态, 主链 + 网变体 + 判负兜底)。FULL_W。"""
    fig, ax = plt.subplots(figsize=(FULL_W, 2.15))
    w, h = 1.30, 0.58
    y1, y2 = 1.52, 0.42
    # 框距 0.92 单位: 最长事件标签 PADDLE_ARM(10 字符)须完全落在间隙内, 两侧不搭框
    x = [0.15, 2.37, 4.59, 6.81, 9.03]
    figstyle.box(ax, 'P1_LAUNCH\n发球', x[0], y1, w, h, role='blue', fs_title=7.5)
    figstyle.box(ax, 'P1_TABLE\n本侧台弹起', x[1], y1, w, h, role='blue', fs_title=7.5)
    figstyle.box(ax, 'P1_PADDLE\n击球', x[2], y1, w, h, role='blue', fs_title=7.5)
    figstyle.box(ax, 'P2_TABLE\n落对方台', x[3], y1, w, h, role='blue', fs_title=7.5)
    figstyle.box(ax, 'WIN\n得分', x[4], y1, w, h, role='green', fs_title=7.5)
    figstyle.box(ax, 'P1_NET\n触网', x[2], y2, w, h, role='blue', fs_title=7.5)
    figstyle.box(ax, 'LOSE\n判负', x[4], y2, w, h, role='red', fs_title=7.5)
    yc = y1 + h / 2
    # 事件标签抬离箭头线并收窄字号(标签宽于箭头间隙会搭上两侧状态框边)
    figstyle.arrow(ax, (x[0] + w, yc), (x[1], yc), color='#1A1A1A',
                   label='TABLE_ARM', lab_dy=0.12, fs=6.2)
    figstyle.arrow(ax, (x[1] + w, yc), (x[2], yc), color='#1A1A1A',
                   label='PADDLE_ARM', lab_dy=0.12, fs=6.2)
    figstyle.arrow(ax, (x[2] + w, yc), (x[3], yc), color='#1A1A1A',
                   label='TABLE_OPP', lab_dy=0.12, fs=6.2)
    figstyle.arrow(ax, (x[3] + w, yc), (x[4], yc), color='#1A1A1A',
                   label='任意事件\n(确认胜)', lab_dy=0.10, fs=6.2)
    # 网变体: 击球后先触网再落对方台仍为胜利序列(标签置竖箭头右侧, 不压线)
    figstyle.arrow(ax, (x[2] + w / 2, y1), (x[2] + w / 2, y2 + h), color='#1A1A1A')
    ax.text(x[2] + w / 2 + 0.10, (y1 + y2 + h) / 2, 'NET', fontsize=6.2,
            color='#1A1A1A', ha='left', va='center')
    figstyle.arrow(ax, (x[2] + w, y2 + h / 2), (x[3] + w / 2, y1),
                   color='#1A1A1A', ls='-', lw=0.9)
    ax.text(x[3] + w / 2 + 0.42, 1.30, 'TABLE_OPP', fontsize=6.2,
            color='#1A1A1A', ha='center')
    # 判负兜底: 折线沿底部汇入 LOSE(原斜线贯穿全图, 擦过 P1_NET 顶角与 NET 标签)
    yd = 0.32
    xc0, xc4 = x[0] + w / 2, x[4] + w / 2
    ax.plot([xc0, xc0], [y1, yd], color='#999999', ls='--', lw=0.9)
    ax.plot([xc0, xc4], [yd, yd], color='#999999', ls='--', lw=0.9)
    figstyle.arrow(ax, (xc4, yd), (xc4, y2), color='#999999', ls='--', lw=0.9)
    ax.text(0.2, 0.12, '其余(状态, 事件)序列一律判负\n(发球坏球、漏接双弹、二次触网、落本侧、落地等)',
            fontsize=6.2, color='#999999', ha='left', va='center')
    ax.set_xlim(0, 10.35)
    ax.set_ylim(-0.02, 2.35)
    ax.set_axis_off()
    save(fig, 'fig_5-1_fsm', tikz=False,
         caption='状态机迁移图: 实线为主胜利序列(发球本侧台→击球→落对方台), '
                 '含先网后台变体; 虚线为判负路径(未列出的序列一律判负)')


def fig61():
    """图 6-1 环境数据流(步进循环 7 组件 + 回合级采样)。FULL_W。"""
    fig, ax = plt.subplots(figsize=(FULL_W, 2.5))
    w, h = 2.02, 0.66
    y1, y2 = 1.55, 0.42
    xs = [0.25, 2.79, 5.33, 7.87]
    figstyle.box(ax, '策略 (40 Hz)', xs[0], y1, w, h, role='purple',
                 detail='观测 → 动作 a∈R⁸', fs_title=7.5)
    figstyle.box(ax, '动作队列', xs[1], y1, w, h, role='blue',
                 detail='按 τ_action 到期下发', fs_title=7.5)
    figstyle.box(ax, '物理子步 ×25', xs[2], y1, w, h, role='blue',
                 detail='1 ms: 风阻/约束/CCD', fs_title=7.5)
    figstyle.box(ax, '裁判', xs[3], y1, w, h, role='orange',
                 detail='六类事件·上升沿锁存', fs_title=7.5)
    figstyle.box(ax, '状态机 + 奖励', xs[3], y2, w, h, role='green',
                 detail='迁移·结算(事件触发步)', fs_title=7.5)
    figstyle.box(ax, '观测入窗', xs[2], y2, w, h, role='blue',
                 detail='8 帧历史 × 22 维', fs_title=7.5)
    figstyle.box(ax, '延迟读取', xs[1], y2, w, h, role='orange',
                 detail='t−τ 双帧线性插值', fs_title=7.5)
    yc1, yc2 = y1 + h / 2, y2 + h / 2
    for a, b, lab in [(0, 1, '指令'), (1, 2, '到期')]:
        figstyle.arrow(ax, (xs[a] + w, y1 + h / 2), (xs[b], y1 + h / 2),
                       color='#1A1A1A', label=lab, lab_dy=0.07, fs=6.2)
    # 裁判: 子步接触流形 → 事件; 观测: 子步真值帧直连入窗
    # 竖箭头标签移到线侧(标签坐线上必被穿越), 斜线标签手动定位在净空侧
    figstyle.arrow(ax, (xs[2] + w, y1 + h / 2), (xs[3], y1 + h / 2),
                   color='#1A1A1A', label='接触', lab_dy=0.07, fs=6.2)
    figstyle.arrow(ax, (xs[3] + w / 2, y1), (xs[3] + w / 2, y2 + h),
                   color='#1A1A1A')
    ax.text(xs[3] + w / 2 + 0.10, (y1 + y2 + h) / 2, '事件', fontsize=6.2,
            ha='left', va='center')
    figstyle.arrow(ax, (xs[2] + w / 2, y1), (xs[2] + w / 2, y2 + h),
                   color='#1A1A1A')
    ax.text(xs[2] + w / 2 + 0.10, (y1 + y2 + h) / 2, '真值帧', fontsize=6.2,
            ha='left', va='center')
    figstyle.arrow(ax, (xs[2], y2 + h / 2), (xs[1] + w, y2 + h / 2),
                   color='#1A1A1A', label='缓存帧', lab_dy=0.07, fs=6.2)
    figstyle.arrow(ax, (xs[1] + w / 2, y2 + h), (xs[0] + w / 2, y1),
                   color='#1A1A1A')
    ax.text(3.1, 1.30, '延迟后观测', fontsize=6.2, ha='center', va='bottom')
    ax.text(xs[3] + w / 2, y2 - 0.22, '奖励与结局上报训练器', fontsize=6.2,
            color='#888888', ha='center')
    # 回合级采样(虚线注入)
    figstyle.box(ax, '回合级采样', 3.9, -0.62, 2.5, 0.56, role='gray',
                 detail='rest~N(1.0, 0.15)·τ 三组件高斯', fs_title=7)
    figstyle.arrow(ax, (5.6, -0.06), (xs[2] + w * 0.7, y2), color='#999999',
                   ls='--', lw=0.9)
    figstyle.arrow(ax, (4.7, -0.06), (xs[1] + w * 0.5, y2), color='#999999',
                   ls='--', lw=0.9)
    ax.set_xlim(0, 10.15)
    ax.set_ylim(-0.72, 2.45)
    ax.set_axis_off()
    save(fig, 'fig_6-1_dataflow', tikz=False,
         caption='环境步进数据流: 每个 40 Hz 策略步聚合 25 个 1 ms 物理子步, 裁判随子步扫描, '
                 '观测经 8 帧窗与 t−τ 插值读取; 灰盒为每回合一次的延迟与域随机化采样')


def fig62():
    """图 6-2 延迟插值示意(真值帧缓冲 + t−τ 双帧读取)。FULL_W。"""
    fig, ax = plt.subplots(figsize=(FULL_W, 1.75))
    steps = np.arange(0, 11) * 25.0
    ax.plot(steps, np.ones_like(steps), 'o', color=figstyle.BLUE, ms=5,
            clip_on=False, zorder=3)
    ax.text(steps[-1] + 10, 1.09, '真值帧入窗(每策略步 25 ms)', fontsize=6.5,
            color=figstyle.BLUE, va='center')
    t_read, tau = 100.0, 31.0
    t_ref = t_read - tau  # 69 ms: 落在帧 k=50 与帧 k+1=75 之间
    ax.plot([t_read], [1.0], 'o', ms=7, color=figstyle.GREEN, zorder=4,
            clip_on=False)
    ax.plot([t_read], [1.0], 'o', ms=13, mfc='none', mec=figstyle.GREEN, lw=1.0,
            zorder=4, clip_on=False)
    ax.text(t_read, 1.13, '读取时刻 t', fontsize=6.8, color=figstyle.GREEN,
            ha='center')
    ax.plot([75.0], [1.0], 'o', ms=9, mfc='none', mec=figstyle.ORANGE, lw=1.2,
            zorder=4, clip_on=False)
    ax.plot([50.0], [1.0], 'o', ms=9, mfc='none', mec=figstyle.ORANGE, lw=1.2,
            zorder=4, clip_on=False)
    ax.text(75.0, 1.13, '帧 k+1', fontsize=6.8, color=figstyle.ORANGE,
            ha='center')
    ax.text(50.0, 1.13, '帧 k', fontsize=6.8, color=figstyle.ORANGE,
            ha='center')
    ax.plot([t_ref, t_ref], [1.0, 0.72], color=figstyle.ORANGE, lw=0.7,
            ls=':')
    ax.annotate('', (t_ref, 0.72), (t_read, 0.72),
                arrowprops=dict(arrowstyle='<->', color=figstyle.ORANGE, lw=1.1))
    ax.text(t_ref - 4, 0.72, 'τ = 31 ms\n(采样值)', fontsize=6.5,
            color=figstyle.ORANGE, ha='right', va='center')
    ax.text(135, 0.62,
            '插值: 读取值 = (1−α)·帧k值 + α·帧k+1值  (τ 越界取最近帧)',
            fontsize=7, color='#1A1A1A', va='center')
    ax.text(135, 0.40,
            'τ 三组件每回合高斯采样一次、整集固定:\n'
            '球观测 40±8.2 ms · 本体观测 29±8.2 ms · 动作 71±5.7 ms',
            fontsize=6.5, color='#888888', va='center')
    ax.axhline(1.0, color='#CCCCCC', lw=0.7)
    ax.set_xlim(-8, 300)
    ax.set_ylim(0.15, 1.32)
    ax.set_xlabel('t (ms)')
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    save(fig, 'fig_6-2_latency', tikz=False,
         caption='观测延迟的双帧插值读取: 真值帧每策略步入窗, 读取时刻 t 按 τ 回溯, '
                 '在帧 k 与帧 k+1 之间线性插值; τ 三组件每回合采样一次并整集固定')


def fig81():
    """图 8-1 能力边界三层与注入位置。FULL_W。"""
    fig, ax = plt.subplots(figsize=(FULL_W, 2.0))
    rows = [
        ('弹性维度 e', '可用', '三带可复现 · ITTF 达标 · 方案可区分',
         'green', 1.52),
        ('切向维度 μ', '半可用', 'μ ≥ 0.8 完全饱和 · 粘套实测区间全落饱和区',
         'orange', 0.86),
        ('旋转维度 ω', '不可用', '单帧接触抹平 · 求解器饱和 ≈100 rad/s',
         'red', 0.20),
    ]
    w, h = 4.9, 0.54
    for title, tag, detail, role, y in rows:
        ec, fc = figstyle.TINT[role]
        ax.add_patch(plt.Rectangle((0.25, y), w, h, fc=fc, ec=ec, lw=1.2))
        ax.text(0.45, y + h / 2, title, fontsize=8, fontweight='bold',
                va='center', color='#1A1A1A')
        ax.text(2.05, y + h / 2, detail, fontsize=6.5, va='center', color='#555555')
        ax.text(0.25 + w - 0.18, y + h / 2, tag, fontsize=8, fontweight='bold',
                va='center', ha='right', color=ec)
    figstyle.box(ax, '自建接触分析模型', 6.6, 0.78, 2.55, 0.78, role='purple',
                 detail='碰撞事件处注入:\n切向冲量 + 旋转传递', fs_title=8)
    figstyle.arrow(ax, (6.55, 1.12), (5.2, 1.12), color=figstyle.TINT['purple'][0],
                   ls='--', lw=1.2, label='注入', lab_dy=0.06)
    figstyle.arrow(ax, (6.55, 0.62), (5.2, 0.44), color=figstyle.TINT['purple'][0],
                   ls='--', lw=1.2)
    ax.set_xlim(0, 9.45)
    ax.set_ylim(0.05, 2.25)
    ax.set_axis_off()
    save(fig, 'fig_8-1_boundary', tikz=False,
         caption='球-胶皮高速接触的能力边界三层: 弹性维度可用参数还原, 切向维度超过阈值后'
                 '进入饱和、真实胶皮摩擦区间全部落于饱和区, 旋转维度被单帧接触求解抹平; '
                 '紫色为突破方向的注入位置')


def fig91():
    """图 9-1 系统架构衔接(决策层 RL → 时隙环境 → 物理世界)。FULL_W。"""
    fig, ax = plt.subplots(figsize=(FULL_W, 1.35))
    figstyle.box(ax, '决策层 RL(报告五、六)', 0.3, 0.38, 2.5, 0.66, role='purple',
                 detail='策略学习与对打评估', fs_title=8)
    figstyle.box(ax, '时隙环境(本文)', 3.55, 0.38, 2.9, 0.66, role='green',
                 detail='比赛规则 · 40 Hz × 1 ms · Gym', fs_title=8)
    figstyle.box(ax, '物理世界(报告二、三)', 7.2, 0.38, 2.6, 0.66, role='blue',
                 detail='ABB 执行通道 · 物体规格', fs_title=8)
    figstyle.arrow(ax, (2.83, 0.71), (3.52, 0.71), color='#1A1A1A',
                   label='动作', lab_dy=0.07)
    figstyle.arrow(ax, (3.52, 0.52), (2.83, 0.52), color='#1A1A1A',
                   label='观测与奖励', lab_dy=-0.34)
    figstyle.arrow(ax, (6.48, 0.71), (7.17, 0.71), color='#1A1A1A',
                   label='执行', lab_dy=0.07)
    figstyle.arrow(ax, (7.17, 0.52), (6.48, 0.52), color='#1A1A1A',
                   label='状态', lab_dy=-0.34)
    ax.set_xlim(0, 10.1)
    ax.set_ylim(0.1, 1.32)
    ax.set_axis_off()
    save(fig, 'fig_9-1_arch', tikz=False,
         caption='系统架构衔接: 本文交付的时隙环境向上承载决策层强化学习, '
                 '向下调用第二次报告的执行通道与本文标定的物理世界')


def state_paths_md():
    """表 5-1 状态机全路径(2 胜 13 负, 提取自状态机纯逻辑测试)。"""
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
    lines = ['# 状态机全路径表(表 5-2 素材, 纯逻辑全路径测试提取)', '',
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


def fig_calib_scenes():
    """图: 球体四组标定实验仿真场景(PyBullet 渲染)。COL_W 1x4 条带, 栅格图。"""
    import q3_exp_calib_scenes
    q3_exp_calib_scenes.main()
    CAPTIONS['fig_calib_scenes'] = (
        '球体四组标定实验的仿真场景(PyBullet 渲染, 斜上方 45° 视角): '
        '(a) 确定性 (b) 惯量生效性 (c) 多球残留 (d) 弹跳达标性')


def fig_bounce_mech():
    """图: 台面与网实验机理示意(三带成因 / 落高法 / 隧道效应)。FULL_W 1x3。

    原 COL_W 1x3 每格仅 1.1 in 宽, 图内文字 4.6~5.2 pt 设计即破 5 pt 地板,
    升格 FULL_W 后全部 ≥6 pt(单栏 100% 嵌入 0.91 缩放仍 ≥5.4 pt)。
    """
    fig, axs = plt.subplots(1, 3, figsize=(FULL_W, 2.4))
    # (a) 三带与接触时序
    ax = axs[0]
    ax.axvspan(0, 0.7, color='#BBBBBB', alpha=0.35, lw=0)
    ax.axvspan(0.7, 2.5, color='#E8922D', alpha=0.22, lw=0)
    ax.axvspan(2.5, 7.0, color='#3A9D5D', alpha=0.18, lw=0)
    xs = [0, 0.7, 0.8, 1.1, 1.5, 1.9, 2.3, 2.5, 3.0, 5.0, 7.0]
    ys = [0, 0, 0.45, 0.95, 0.5, 1.02, 0.62, 0.95, 1.0, 0.99, 1.0]
    ax.plot(xs, ys, color='#1A1A1A', lw=1.1)
    ax.text(1.62, 1.36, '过渡带\n接触 1~2 子步', fontsize=6,
            ha='center', va='top', color='#B06A00')
    ax.text(4.95, 1.36, '稳定带\n接触 1.00 ms', fontsize=6,
            ha='center', va='top', color='#2C7A4B')
    ax.annotate('死区: 球贴住\n接触 1.4~1.7 s', xy=(0.3, 0.08),
                xytext=(2.75, 0.28), fontsize=6, color='#555555',
                arrowprops=dict(arrowstyle='-', lw=0.5, color='#999999'))
    ax.set_xlim(0, 7)
    ax.set_ylim(-0.08, 1.42)
    ax.set_xlabel('冲击速度 (m/s)', fontsize=7)
    ax.set_ylabel('有效恢复系数', fontsize=7)
    ax.set_xticks([0, 2, 4, 6])
    ax.tick_params(labelsize=6)
    figstyle.despine(ax)
    ax.set_title('(a) 三带与接触时序', fontsize=7.5)
    # (b) 落高法交叉验证
    ax = axs[1]
    ax.set_axis_off()
    ax.plot([0.05, 0.95], [0, 0], color='#1A1A1A', lw=1.2)
    ax.add_patch(plt.Circle((0.40, 0.72), 0.06, fc='#F2C744', ec='#8A6D00',
                            lw=0.8))
    ax.annotate('', xy=(0.16, 0.66), xytext=(0.16, 0.0),
                arrowprops=dict(arrowstyle='<->', lw=0.8, color='#555555'))
    ax.text(0.13, 0.33, 'h', fontsize=6.5, ha='right', color='#555555')
    ax.annotate('', xy=(0.74, 0.0), xytext=(0.74, 0.60),
                arrowprops=dict(arrowstyle='<->', lw=0.8, ls='--',
                                color='#2C7A4B'))
    ax.text(0.77, 0.30, "h'", fontsize=6.5, color='#2C7A4B')
    ax.text(0.5, 0.90, 'e = √(h′/h)', fontsize=7, ha='center')
    ax.text(0.5, -0.16, '实测 0.568 / 1.007 / 0.968', fontsize=6, ha='center',
            color='#555555')
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.24, 1.0)
    ax.set_aspect('equal')
    ax.set_title('(b) 落高法交叉验证', fontsize=7.5)
    # (c) 隧道效应: 10 ms 漏检 vs 1 ms 捕获
    ax = axs[2]
    ax.set_axis_off()
    ax.add_patch(plt.Rectangle((0.50, 0.10), 0.035, 0.58, fc='#888888',
                               ec='none'))
    ax.text(0.565, 0.74, '网', fontsize=6.5, ha='left', color='#666666')
    y0, y1 = 0.56, 0.20
    ax.plot([0.08, 0.92], [y0, y0], color='#CCCCCC', lw=0.7, ls='--')
    ax.add_patch(plt.Circle((0.16, y0), 0.045, fc='#F2C744', ec='#8A6D00',
                            lw=0.7))
    ax.add_patch(plt.Circle((0.84, y0), 0.045, fc='white', ec='#8A6D00',
                            lw=0.9, ls=':'))
    ax.text(0.03, y0 + 0.13, '10 ms 聚合: 漏检', fontsize=6, color='#B03030')
    ax.plot([0.08, 0.92], [y1, y1], color='#CCCCCC', lw=0.7, ls='--')
    for i in range(13):
        x = 0.08 + i * 0.07
        if abs(x - 0.518) < 0.045:
            ax.add_patch(plt.Circle((x, y1), 0.042, fc='#E8922D',
                                    ec='#8A5A00', lw=0.7))
        else:
            ax.add_patch(plt.Circle((x, y1), 0.030, fc='#F2C744',
                                    ec='#8A6D00', lw=0.5))
    ax.text(0.03, y1 + 0.13, '1 ms 子步: 捕获', fontsize=6, color='#2C7A4B')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.9)
    ax.set_aspect('equal')
    ax.set_title('(c) 隧道效应', fontsize=7.5)
    fig.tight_layout()
    save(fig, 'fig_bounce_mech', tikz=False,
         caption='台面与网实验机理示意: (a) 有效恢复系数三带及其接触时序成因; '
                 '(b) 落高法交叉验证; (c) 10 ms 聚合采样的隧道漏检与 1 ms 子步捕获')


def fig_boundary_scene():
    """图: 三维度能力边界场景对比(输入变化而出射重合的叠影)。FULL_W 1x3。

    原 COL_W 1x3 同 fig_bounce_mech 的字号债, 升格 FULL_W; 注入虚框只围中排
    代表拍(整列虚框的竖边必穿过参数标签)。
    """
    from matplotlib.patches import Arc
    fig, axs = plt.subplots(1, 3, figsize=(FULL_W, 2.6))
    pur = figstyle.TINT['purple'][0]
    # (a) 弹性: 可用, 出射随 e 分化
    ax = axs[0]
    ax.set_axis_off()
    figstyle.arrow(ax, (0.03, 0.50), (0.20, 0.50), color='#888888', lw=0.9)
    ax.text(0.01, 0.70, '入射相同', fontsize=6.5, ha='left', color='#888888')
    for y, e, ln in ((0.78, '0.7', 0.24), (0.50, '0.85', 0.36),
                     (0.22, '1.0', 0.48)):
        ax.add_patch(plt.Rectangle((0.22, y - 0.07), 0.04, 0.14, fc='#C0392B',
                                   ec='none'))
        figstyle.arrow(ax, (0.28, y), (0.28 + ln, y), color='#1A1A1A', lw=1.0)
        ax.text(0.31 + ln, y, 'e=' + e, fontsize=6.5, va='center',
                color='#1A1A1A')
    ax.text(0.62, 0.94, '出射随 e 分化', fontsize=6.5, ha='center',
            color='#2C7A4B')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.04)
    ax.set_aspect('equal')
    ax.set_title('(a) 弹性维度: 可用', fontsize=7.5, color='#2C7A4B')
    # (b) 切向: 半可用, 饱和区出射重合
    ax = axs[1]
    ax.set_axis_off()
    figstyle.arrow(ax, (0.03, 0.50), (0.20, 0.50), color='#888888', lw=0.9)
    ax.text(0.01, 0.70, '入射相同', fontsize=6.5, ha='left', color='#888888')
    for y, mu in ((0.78, '1.0'), (0.50, '1.7'), (0.22, '2.8')):
        ax.add_patch(plt.Rectangle((0.22, y - 0.07), 0.04, 0.14, fc='#C0392B',
                                   ec='none'))
        ax.text(0.24, y - 0.145, 'μ=' + mu, fontsize=6, ha='center',
                color='#555555')
        figstyle.arrow(ax, (0.28, y), (0.80, y), color='#1A1A1A', lw=1.0,
                       ls='-' if y == 0.50 else '--')
    ax.text(0.62, 0.94, '出射重合(饱和)', fontsize=6.5, ha='center',
            color='#B06A00')
    ax.add_patch(plt.Rectangle((0.212, 0.425), 0.056, 0.15, fill=False, ec=pur,
                               lw=0.9, ls='--'))
    ax.text(0.62, -0.03, '真实胶皮 1.7~2.8 全在饱和区', fontsize=6.5,
            ha='center', color='#B06A00')
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.08, 1.04)
    ax.set_aspect('equal')
    ax.set_title('(b) 切向维度: 半可用', fontsize=7.5, color='#B06A00')
    # (c) 旋转: 不可用, 出射恒为饱和值
    ax = axs[2]
    ax.set_axis_off()
    for y, om in ((0.78, '0'), (0.50, '40'), (0.22, '80')):
        ax.add_patch(plt.Circle((0.10, y), 0.035, fc='#F2C744', ec='#8A6D00',
                                lw=0.6))
        if om != '0':
            ax.add_patch(Arc((0.10, y), 0.11, 0.10, theta1=30, theta2=300,
                             color='#2E6FB7', lw=0.8))
        ax.text(0.10, y - 0.105, 'ω=' + om, fontsize=6, ha='center',
                color='#2E6FB7')
        figstyle.arrow(ax, (0.145, y), (0.24, y), color='#888888', lw=0.8)
        ax.add_patch(plt.Rectangle((0.25, y - 0.07), 0.04, 0.14, fc='#C0392B',
                                   ec='none'))
        figstyle.arrow(ax, (0.31, y), (0.83, y), color='#1A1A1A', lw=1.0,
                       ls='-' if y == 0.50 else '--')
    ax.text(0.62, 0.94, '出射恒为饱和值', fontsize=6.5, ha='center',
            color='#B03030')
    ax.add_patch(plt.Rectangle((0.242, 0.425), 0.056, 0.15, fill=False, ec=pur,
                               lw=0.9, ls='--'))
    ax.text(0.62, -0.03, '单帧接触不解析旋转', fontsize=6.5, ha='center',
            color='#B03030')
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.08, 1.04)
    ax.set_aspect('equal')
    ax.set_title('(c) 旋转维度: 不可用', fontsize=7.5, color='#B03030')
    fig.tight_layout()
    save(fig, 'fig_boundary_scene', tikz=False,
         caption='三个物理维度能力边界的场景对比: 弹性维度出射随参数分化, '
                 '切向与旋转维度输入变化而出射重合; 紫色虚框为接触分析模型的注入位置')


if __name__ == '__main__':
    for fn in (fig41, fig42, fig43, fig44, fig52, fig53, fig54, fig71,
               fig21, fig32, fig51, fig61, fig62, fig81, fig91,
               fig_calib_scenes, fig_bounce_mech, fig_boundary_scene,
               state_paths_md):
        try:
            fn()
        except Exception as ex:
            import traceback
            print(f'  [skip {fn.__name__}] {ex}')
            traceback.print_exc()
    dump_captions()
