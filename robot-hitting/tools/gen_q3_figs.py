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
from matplotlib.patches import FancyBboxPatch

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
    """图 4-1 风阻闭式解 vs 数值(竖直/水平两对 + 偏差子图)。COL_W 2x2。

    排版压缩第一轮(原 FULL_W 2x2 通栏压单栏): 字体按印刷尺寸设计不受
    缩水, 仅刻度疏化(MaxNLocator 4)。
    """
    from matplotlib.ticker import MaxNLocator
    m = load('aero.npz')
    t = m['t']
    fig, axes = plt.subplots(2, 2, figsize=(COL_W, 2.9))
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
    for ax in axes.flat:
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_locator(MaxNLocator(4))
    # 图例移净空: (a) 曲线终点在右下→图例右上; (b) 位移曲线沿左下→右上对角线,
    # 右上/左下两角都在线上→右下(曲线终端在顶部, 下方净空)
    figstyle.legend(axes[0, 0], loc='upper right', fontsize=6.2)
    figstyle.legend(axes[0, 1], loc='lower right', fontsize=6.2)
    figstyle.panel(axes[0, 0], 'a', dx=-0.18)
    figstyle.panel(axes[0, 1], 'b', dx=-0.14)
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
    """图 5-2 裁判事件时间线(现场捕捉) + 采样窗检出率对照。COL_W 双面板。

    排版压缩第一轮(原 FULL_W 通栏压单栏): 柱标签缩短('1 ms 每步裁判'→
    '1 ms 每步' 等, 全称在图注), 事件标签 6.5→6.0pt, 刻度取 (0.10,0.14,0.18)。
    """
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
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 2.2))
    # 事件标签用图注语汇(触台/触网/再触台): 'TABLE_ARM' 6pt 在半宽下
    # 横跨 ~0.019 s 必穿相邻事件竖线(审计 F)
    ev_lab = {'TABLE_ARM': '触台', 'NET': '触网'}
    seen = 0
    for i, (t, kk) in enumerate(zip(ev_t, ev_k)):
        axes[0].axvline(t, color=RED if kk == 'NET' else BLUE, lw=1.6, alpha=0.85)
        lab = ev_lab[kk] if kk != 'TABLE_ARM' else ('触台' if seen == 0 else '再触台')
        seen += kk == 'TABLE_ARM'
        axes[0].text(t + 0.0012, 0.5 + (i % 2) * 0.4, lab, fontsize=6.5, ha='left')
    axes[0].set_xlim(0.09, 0.18); axes[0].set_ylim(0, 1.6)
    axes[0].set_xlabel('t (s)'); axes[0].set_yticks([])
    axes[0].set_xticks((0.10, 0.14, 0.18))
    labs, vals = ['1 ms 每步', '10 ms 聚合'], [e['detect_1ms'], e['detect_10ms']]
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
    """图 5-3 批量发球轨迹(左, 斜视渲染+轨迹投影) + 首触点分布(右)。COL_W 两列。

    2026-09-11 改版(用户提议+两轮机位反馈): 相机转到本侧底线后方(yaw+180,
    E 档), 弧线朝镜头方向飞来、落点包络贴近景深近端; 抽样 60 条(固定种子
    可复现), 颜色沿用右图包络内/外语义; 实线为触台前, 虚线为触台后一段
    (serve_dist.npz scan[10][5], 至下一事件或 0.35 s), 圆点为首触点, 黑虚线
    四边形为论文落点包络的台面投影; 右为原首触点散点半宽重排(刻度疏化,
    字号按印刷尺寸重设)。渲染图内不放文字(栅格属审计盲区), 面板号走
    fig.text。pitch+180 字面方向相机钻到台面以下被台体遮挡, 不可用(留档)。
    """
    import sys
    sys.path.insert(0, ROOT)
    import pybullet as pb
    import pybullet_data
    from matplotlib.ticker import MaxNLocator
    from src.v2.ball import DISTRIBUTIONS, TABLE_TOP_Z
    m = load('serve_dist.npz')
    sc = m['scan'].item()
    lands = sc[10][2]
    trajs = sc[10][4]
    trajs_post = sc[10][5]
    d = DISTRIBUTIONS['baseline']
    inside = ((lands[:, 0] >= d['land_x'][0]) & (lands[:, 0] <= d['land_x'][1]) &
              (lands[:, 1] >= d['land_y'][0]) & (lands[:, 1] <= d['land_y'][1]))

    # ---- 左: 场景斜视渲染(整台视场, 出射区到本侧落点区) ----
    # E 档机位(本侧底线后方回看): 落点包络贴近景深近端, 弧线朝镜头飞来;
    # 渲染纵横比 700x772 与面板 [0.42x0.94]/[3.5x1.72] 严丝合缝无 letterbox
    RW, RH = 700, 772
    cid = pb.connect(pb.DIRECT)
    pb.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=cid)
    pb.loadURDF(os.path.join(ROOT, 'src/v2/assets/table/pingpong_table5.urdf'),
                basePosition=[0, 0, 0], useFixedBase=True, physicsClientId=cid)
    tgt = (0.0, 0.0, 0.70)
    view = pb.computeViewMatrixFromYawPitchRoll(tgt, 4.40, 35, -38, 0, 2,
                                                physicsClientId=cid)
    proj = pb.computeProjectionMatrixFOV(46, RW / RH, 0.05, 12,
                                         physicsClientId=cid)
    _, _, rgb, _, _ = pb.getCameraImage(RW, RH, viewMatrix=view,
                                        projectionMatrix=proj,
                                        renderer=pb.ER_TINY_RENDERER,
                                        physicsClientId=cid)
    pb.disconnect(cid)
    img = np.asarray(rgb, dtype=np.uint8).reshape(RH, RW, 4)[:, :, :3]

    fig = plt.figure(figsize=(COL_W, 1.72))
    axl = fig.add_axes([0.075, 0.03, 0.42, 0.94])
    axl.imshow(img)
    axl.set_axis_off()
    rng = np.random.default_rng(7)
    sel = rng.choice(len(trajs), 60, replace=False)
    for i in sel[np.argsort(inside[sel])]:          # 橙(包络外)最后画, 不被蓝盖
        px, py, ok = _proj_to_px(trajs[i], view, proj, RW, RH)
        px, py = np.where(ok, px, np.nan), np.where(ok, py, np.nan)
        c = figstyle.BLUE if inside[i] else figstyle.RED
        axl.plot(px, py, color=c, lw=1.0, alpha=0.85)
        tp = trajs_post[i]                          # 触台后一段: 虚线弱一级
        if len(tp):
            px2, py2, ok2 = _proj_to_px(tp, view, proj, RW, RH)
            px2, py2 = np.where(ok2, px2, np.nan), np.where(ok2, py2, np.nan)
            axl.plot(px2, py2, color=c, lw=0.9, alpha=0.60, ls=(0, (2.5, 1.8)))
        axl.plot([px[-1]], [py[-1]], 'o', ms=1.4, color=c, mec='white', mew=0.18)
    env = [d['land_x'][0], d['land_x'][1], d['land_y'][1], d['land_y'][0]]
    corners = np.array([[env[0], env[3]], [env[1], env[3]],
                        [env[1], env[2]], [env[0], env[2]]])
    corners = np.column_stack([corners, np.full(4, TABLE_TOP_Z)])
    px, py, ok = _proj_to_px(corners, view, proj, RW, RH)
    axl.plot(np.append(px, px[0]), np.append(py, py[0]), color='k', lw=0.8,
             ls=(0, (3, 2)))
    fig.text(0.012, 0.93, '(a)', fontsize=9, fontweight='bold')

    # ---- 右: 首触点散点(半宽重排)。图例撤出数据区(包络框边线穿图例文字,
    # 审计 F1; 计数信息移图注), 面板顶下移给 (b) 面板号留净空 ----
    ax = fig.add_axes([0.615, 0.135, 0.355, 0.765])
    ax.scatter(lands[~inside, 0], lands[~inside, 1], s=4, color=figstyle.RED,
               alpha=0.6)
    ax.scatter(lands[inside, 0], lands[inside, 1], s=4, color=figstyle.BLUE,
               alpha=0.6)
    ax.add_patch(plt.Rectangle((d['land_x'][0], d['land_y'][0]),
                               d['land_x'][1] - d['land_x'][0],
                               d['land_y'][1] - d['land_y'][0],
                               fill=False, color='k', lw=0.8))
    ax.set_xlabel('x (m)', fontsize=6.5, labelpad=1.5)
    ax.set_ylabel('y (m)', fontsize=6.5, labelpad=1)
    ax.tick_params(labelsize=6, pad=1.5, length=2, width=0.5)
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    fig.text(0.525, 0.94, '(b)', fontsize=9, fontweight='bold')
    save(fig, 'fig_5-3_serve', tikz=False,
         caption='基线发球轨迹与首个本侧台触点分布(div=10, n=%d): '
                 '(a) 批量发球轨迹斜视渲染(抽样 60 条, 颜色同右图, 实线为触台前, '
                 '虚线为触台后一段, 圆点为首触点, 黑虚线框为论文落点包络的台面'
                 '投影); (b) 首触点分布, 蓝点为包络内(%.1f%%), 红点为包络外(%d), '
                 '黑框为论文落点包络'
                 % (len(lands), 100.0 * inside.mean(), (~inside).sum()))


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
    """图 7-1 冒烟: 步数分布(三组) + 被动触球率。COL_W 双面板。

    排版压缩第一轮(原 FULL_W 通栏压单栏): 组名缩短('初始位姿·静止'→
    '初始·静止' 等, 全称在正文), 图例 6.2pt。
    """
    m = load('env_behavior.npz')
    sm = m['smoke'].item()
    tags = ['init_zero', 'zeropose_zero', 'init_rand']
    labs = ['初始·静止', '全零·静止', '初始·随机']
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 2.3))
    for t, lab, c in zip(tags, labs, [BLUE, RED, GREEN]):
        steps = sm[t][0]
        axes[0].hist(steps, bins=np.arange(0, 90, 4), histtype='step',
                     lw=1.2, color=c, label=f'{lab}: μ={steps.mean():.1f}')
    axes[0].set_xlabel('回合步数')
    axes[0].set_ylabel('频次')
    # 图例移出数据区(轴上方外侧): 半宽下面内置图例必压直方图笔画(审计 F)
    figstyle.legend(axes[0], loc='lower left', bbox_to_anchor=(0.0, 1.02),
                    fontsize=6.2)
    touch = np.array([sm[t][1] for t in tags]) / 40.0 * 100
    bars = axes[1].bar(labs, touch, color=[BLUE, RED, GREEN], width=0.5)
    # 组名两行刻度(间隔号换成换行), 单行三枚在 1.65in 面板内必粘连
    axes[1].set_xticks(range(len(labs)))
    axes[1].set_xticklabels([l.replace('·', '\n') for l in labs])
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
    """图 2-1 五环研究路径(调研→参数→交互→语义→平台)。COL_W 竖排盒链。

    排版压缩第二轮(原 FULL_W 横向五链压单栏): 转纵向盒链, 环间箭头
    朝下、环动词随行标注, 章节号移各环右侧; add_axes 定位免 tight_layout
    重排(fig_4-8 同款), 坐标 1 单位 = 1 英寸便于按字宽排版。
    """
    fig = plt.figure(figsize=(COL_W, 2.72))
    ax = fig.add_axes([0, 0, 1, 1])
    steps = [
        ('规格调研', 'ITTF 官方规格\n品牌参数筛选', 'gray', '§4.1/§4.3'),
        ('参数标定', '三选一出处\n实验标定', 'blue', '§4'),
        ('交互物理', '恢复系数三带\n事件判定 1 ms', 'blue', '§4'),
        ('比赛规则', '状态机·发球\n奖励组件', 'green', '§5'),
        ('平台实现', 'Gym 环境\n系统验证覆盖', 'green', '§6'),
    ]
    x0, w, h = 0.55, 2.20, 0.40
    ys = [2.26 - i * 0.56 for i in range(5)]
    for (t, d, role, sec), y in zip(steps, ys):
        figstyle.box(ax, t, x0, y, w, h, role=role, detail=d)
        ax.text(x0 + w + 0.10, y + h / 2, sec, ha='left', va='center',
                fontsize=6.5, color='#888888')
    for i in range(4):
        figstyle.arrow(ax, (x0 + w / 2, ys[i]),
                       (x0 + w / 2, ys[i + 1] + h))
        ax.text(x0 + w / 2 + 0.10, (ys[i] + ys[i + 1] + h) / 2,
                ['映射', '收敛', '判定', '封装'][i], fontsize=6.5,
                va='center', ha='left', color='#555555')
    ax.set_xlim(0, 3.5)
    ax.set_ylim(0, 2.72)
    ax.set_axis_off()
    save(fig, 'fig_2-1_path', tikz=False,
         caption='五环研究路径: 规格调研、参数标定、交互物理、比赛规则、平台实现, '
                 '五环依次衔接、逐环推进(章节号见各环右侧)')


def fig32():
    """图 3-2 坐标系示意(俯视图: 台面/网/发球带/落点包络/拍心)。COL_W。

    横向布局(2026-09-10 批注: 原竖长条靠左、右侧空): 球台长轴取水平,
    对方侧(y>0)居右、机器人侧居左, 水平轴=y、竖直轴=x。
    """
    fig, ax = plt.subplots(figsize=(COL_W, 2.1))
    TW, TL = 1.525, 2.74
    ax.add_patch(plt.Rectangle((-TL / 2, -TW / 2), TL, TW, fc='#FAFAFA',
                               ec='#BBBBBB', lw=1.0))
    ax.plot([0, 0], [-TW / 2, TW / 2], color='#555555', lw=2.2)
    ax.text(-0.06, TW / 2 + 0.09, '网', fontsize=7, ha='right', va='bottom',
            color='#555555')
    ax.text(TL / 2 - 0.68, 0.32, '对方侧(抛球机)\ny > 0', fontsize=7,
            ha='center', color='#555555')
    ax.text(-TL / 2 + 0.15, -0.42, '机器人侧, y < 0', fontsize=7,
            ha='left', color='#555555')
    ax.add_patch(plt.Rectangle((1.47, 0.19), 0.47, 0.11, fc=figstyle.TINT['blue'][1],
                               ec=figstyle.TINT['blue'][0], lw=1.0))
    ax.text(1.70, 0.44, '发球\n起点带', fontsize=6.5, color=figstyle.BLUE,
            ha='center', va='bottom')
    ax.add_patch(plt.Rectangle((-0.73, 0.06), 0.36, 0.24, fc=figstyle.TINT['green'][1],
                               ec=figstyle.TINT['green'][0], lw=1.0))
    ax.text(-0.55, 0.44, '落点包络\n(本侧台)', fontsize=6.5, color=figstyle.GREEN,
            ha='center', va='bottom')
    ax.plot([-1.695], [0.332], 'o', ms=5, color=figstyle.RED)
    # 文字置于红点正下方(台外), 横排会右延穿越球台左边线(审计 F1 教训)
    ax.text(-1.695, 0.20, '拍心 P0', fontsize=6.5, color=figstyle.RED,
            ha='center', va='top')
    figstyle.arrow(ax, (0.12, 0.02), (0.12, 0.52), color='#1A1A1A', lw=1.0, mut=9)
    ax.text(0.12, 0.60, 'x', fontsize=8, style='italic', ha='center')
    figstyle.arrow(ax, (0.02, -0.12), (0.52, -0.12), color='#1A1A1A', lw=1.0, mut=9)
    ax.text(0.58, -0.12, 'y', fontsize=8, style='italic', va='center')
    ax.text(-1.85, -1.22,
            'z 轴竖直向上; 发球分布的 z 相对台面上表面(绝对高度 = 0.76 m + 相对值)',
            fontsize=6.2, ha='left', color='#888888')
    ax.set_xlim(-1.90, 2.35)
    ax.set_ylim(-1.30, 1.30)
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
    # 判负兜底: 圆角折线沿底部汇入 LOSE(原斜线贯穿全图, 擦过 P1_NET 顶角与 NET 标签)
    yd = 0.32
    xc0, xc4 = x[0] + w / 2, x[4] + w / 2
    figstyle.elbow(ax, [(xc0, y1), (xc0, yd), (xc4, yd), (xc4, y2)],
                   r=0.06, color='#999999', ls='--', lw=0.9)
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
    """图 8-1 能力边界三层(弹性/切向/旋转可用性) + 注入位置。COL_W。

    排版压缩第二轮(原 FULL_W 压单栏): 行卡两行化(维度名+结论行在上一行,
    明细行在下一行), 自建模型盒移右列, 两支虚线注入箭头指切向与旋转行;
    add_axes 定位, 坐标 1 单位 = 1 英寸。
    """
    fig = plt.figure(figsize=(COL_W, 2.05))
    ax = fig.add_axes([0, 0, 1, 1])
    rows = [
        ('弹性维度 e', '可用', '三带可复现 · ITTF 达标 · 方案可区分',
         'green', 1.50),
        ('切向维度 μ', '半可用', 'μ ≥ 0.8 完全饱和 · 粘套实测区间全落饱和区',
         'orange', 0.88),
        ('旋转维度 ω', '不可用', '单帧接触抹平 · 求解器饱和 ≈100 rad/s',
         'red', 0.26),
    ]
    rx, rw, rh = 0.10, 2.30, 0.50
    for title, tag, detail, role, y in rows:
        ec, fc = figstyle.TINT[role]
        ax.add_patch(FancyBboxPatch((rx, y), rw, rh,
                                    boxstyle='round,pad=0,rounding_size=0.09',
                                    fc=fc, ec=ec, lw=1.2))
        ax.text(rx + 0.12, y + rh - 0.13, title, fontsize=8, fontweight='bold',
                va='center', color='#1A1A1A')
        ax.text(rx + rw - 0.12, y + rh - 0.13, tag, fontsize=8,
                fontweight='bold', va='center', ha='right', color=ec)
        ax.text(rx + 0.12, y + 0.12, detail, fontsize=6.5, va='center',
                color='#555555')
    figstyle.box(ax, '自建接触分析模型', 2.52, 0.55, 0.85, 1.10, role='purple',
                 detail='碰撞事件处注入\n切向冲量\n旋转传递', fs_title=6.5)
    for y_row in (1.13, 0.51):
        figstyle.arrow(ax, (2.52, y_row), (2.37, y_row),
                       color=figstyle.TINT['purple'][0], ls='--', lw=1.2)
    ax.set_xlim(0, 3.5)
    ax.set_ylim(0, 2.05)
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
    """图: 球体四组标定实验仿真场景(PyBullet 渲染)。COL_W 2x2, 栅格图。

    纠偏(排版压缩第一轮): 原 FULL_W 1x4 条带被嵌单栏, 0.489 倍缩放后
    图内字 ~2.5pt 破地板(raster 审计盲区), 重排 COL_W 2x2 字体按印刷
    尺寸设计, 嵌入 1:1 无缩水。
    """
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


def _render_shot(cid, target, distance, yaw, pitch, w=640, h=480, fov=50):
    """PyBullet 离屏渲染一帧, 返回 (h, w, 3) uint8(ER_TINY_RENDERER)。"""
    import pybullet as p
    view = p.computeViewMatrixFromYawPitchRoll(target, distance, yaw, pitch, 0, 2,
                                               physicsClientId=cid)
    proj = p.computeProjectionMatrixFOV(fov, w / h, 0.05, 12, physicsClientId=cid)
    _, _, rgb, _, _ = p.getCameraImage(w, h, viewMatrix=view, projectionMatrix=proj,
                                       renderer=p.ER_TINY_RENDERER,
                                       physicsClientId=cid)
    return (np.asarray(rgb, dtype=np.uint8).reshape(h, w, 4)[:, :, :3], view, proj)


def _proj_to_px(pts, view, proj, w_px, h_px):
    """世界坐标点投影像素坐标(imshow 坐标系, 原点左上); 返回 (px, py, 在相机前)。

    pybullet 返回的 16 元组为 OpenGL 列主序存储, 先转置成数学口径的 4x4。
    """
    Vm = np.asarray(view, dtype=float).reshape(4, 4).T
    Pm = np.asarray(proj, dtype=float).reshape(4, 4).T
    pts = np.asarray(pts, dtype=float)
    pts_h = np.hstack([pts, np.ones((len(pts), 1))])
    clip = (Pm @ (Vm @ pts_h.T)).T
    ok = clip[:, 3] > 0.06          # 近平面(0.05)内的点 ndc 爆炸, 连同负 w 一并弃
    ndc = clip[:, :3] / np.clip(np.abs(clip[:, 3])[:, None], 1e-9, None)
    return ((ndc[:, 0] * 0.5 + 0.5) * w_px,
            (1 - (ndc[:, 1] * 0.5 + 0.5)) * h_px, ok)


def _wire_sphere(ax, ctr, r, view, proj, w_px, h_px, n_seg=36, **kw):
    """解析球面碰撞骨架: 外轮廓圆(垂直于视线的大圆), 投影后画线。"""
    ctr = np.asarray(ctr, dtype=float)
    fwd = np.asarray(view, dtype=float).reshape(4, 4)[2, :3]
    fwd = fwd / np.linalg.norm(fwd)
    u = np.cross(fwd, [0, 0, 1.0])
    if np.linalg.norm(u) < 1e-6:
        u = np.array([1.0, 0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(fwd, u)
    t = np.linspace(0, 2 * np.pi, n_seg)
    circles = [np.outer(np.cos(t), u) * r + np.outer(np.sin(t), v) * r]
    for pts in circles:
        px, py, ok = _proj_to_px(pts + ctr, view, proj, w_px, h_px)
        for i in range(len(px) - 1):
            if ok[i] and ok[i + 1]:
                ax.plot([px[i], px[i + 1]], [py[i], py[i + 1]], **kw)


def _wire_mesh_silhouette(ax, verts_local, pos, view, proj, w_px, h_px, **kw):
    """网格碰撞骨架: 真实网格顶点投影后的 2D 凸包轮廓(离散多边形, 区别于解析圆)。"""
    px, py, ok = _proj_to_px(np.asarray(verts_local, dtype=float) + np.asarray(pos),
                             view, proj, w_px, h_px)
    pts = np.column_stack([px[ok], py[ok]])
    pts = sorted(set(map(tuple, np.round(pts, 2))))
    if len(pts) < 3:
        return

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for pt in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], pt) <= 0:
            lower.pop()
        lower.append(pt)
    upper = []
    for pt in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], pt) <= 0:
            upper.pop()
        upper.append(pt)
    hull = lower[:-1] + upper[:-1]
    hull.append(hull[0])
    hx, hy = zip(*hull)
    ax.plot(hx, hy, **kw)


def _load_stl_verts(path):
    """二进制 STL 顶点去重 (n,3)。"""
    raw = np.fromfile(path, dtype=np.uint8, offset=84)
    tris = raw.reshape(-1, 50)[:, 12:48].copy().view('<f4').reshape(-1, 3)
    return np.unique(np.round(tris, 6), axis=0)


def _wire_aabb(ax, aabb, view, proj, w_px, h_px, **kw):
    """盒碰撞骨架(12 棱), 输入 (min, max) 世界 AABB。"""
    lo, hi = np.asarray(aabb[0], dtype=float), np.asarray(aabb[1], dtype=float)
    if np.any(hi - lo < 1e-4):
        return
    v8 = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                   for z in (lo[2], hi[2])])
    edges = [(i, j) for i in range(8) for j in (i + 1, i + 2, i + 4) if j < 8]
    px, py, ok = _proj_to_px(v8, view, proj, w_px, h_px)
    for i, j in edges:
        if ok[i] and ok[j]:
            ax.plot([px[i], px[j]], [py[i], py[j]], **kw)


def fig45_schemes():
    """图 4-5 球体三种构建路线: 常规渲染(上排) + 碰撞骨架(下排) 2x3。COL_W。

    审稿批注 #5 新增: 上行为场景普通截图, 下行为 pybullet W 键式碰撞体线框。
    离屏 tiny renderer 不渲染 debug-line, 线框行由世界坐标碰撞轮廓
    (解析球面大圆 / 台面与网 AABB 棱)投影回像素坐标后叠加, 视觉同 GUI W 视图。
    """
    import sys
    sys.path.insert(0, ROOT)
    import pybullet as pb
    import pybullet_data
    import yaml

    ASSETS = os.path.join(ROOT, 'src', 'v2', 'assets')
    cid = pb.connect(pb.DIRECT)
    pb.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=cid)
    pb.setGravity(0, 0, -9.81, physicsClientId=cid)
    pb.loadURDF('plane.urdf', physicsClientId=cid)
    table = pb.loadURDF(os.path.join(ASSETS, 'table', 'pingpong_table5.urdf'),
                        basePosition=[0, 0, 0], useFixedBase=True,
                        physicsClientId=cid)
    robot = pb.loadURDF(os.path.join(ASSETS, 'combined_robot_paddle', 'urdf',
                                      'combined_robot_paddle.urdf'),
                        basePosition=[0, -2.5, 0], useFixedBase=True,
                        physicsClientId=cid)
    with open(os.path.join(ROOT, 'src/v2/configs/robot_return.yaml'),
              encoding='utf-8') as f:
        for j, q in enumerate(yaml.safe_load(f)['initial_joint_pos']):
            pb.resetJointState(robot, j, q, physicsClientId=cid)

    BALL_R = 0.02
    ball_pos = [0.45, -0.9, 0.78]
    vis = pb.createVisualShape(pb.GEOM_SPHERE, radius=BALL_R,
                               rgbaColor=[0.94, 0.94, 0.94, 1], physicsClientId=cid)
    col = pb.createCollisionShape(pb.GEOM_SPHERE, radius=BALL_R,
                                  physicsClientId=cid)
    bodies = {
        '基元实心球': pb.createMultiBody(baseMass=0.0027,
                                         baseVisualShapeIndex=vis,
                                         baseCollisionShapeIndex=col,
                                         basePosition=ball_pos,
                                         physicsClientId=cid),
        '网格 URDF': pb.loadURDF(os.path.join(ASSETS, 'ball', 'urdf', 'ball.urdf'),
                                 basePosition=ball_pos, physicsClientId=cid),
        '基元+显式空心惯量': pb.loadURDF(
            os.path.join(ROOT, 'archives', 'arch_v1_single_arm', 'urdf', 'ball',
                         'urdf', 'ball_hollow.urdf'),
            basePosition=ball_pos,
            flags=pb.URDF_USE_INERTIA_FROM_FILE,
            physicsClientId=cid),
    }
    # 台面各连杆 AABB(台体/网), 线框行的场景骨架
    aabbs = [pb.getAABB(table, -1, physicsClientId=cid)]
    aabbs += [pb.getAABB(table, li, physicsClientId=cid)
              for li in range(pb.getNumJoints(table, physicsClientId=cid))]

    W, H = 640, 480
    shots = {}
    for name, bid in bodies.items():
        img, view, proj = _render_shot(cid, ball_pos, 0.42, 200, -35, W, H)
        shots[name] = (img, view, proj)
    pb.disconnect(cid)

    GREEN_W = dict(color='#1E9E4B', lw=0.7, alpha=0.95, zorder=5)
    stl = _load_stl_verts(os.path.join(ASSETS, 'ball', 'meshes', 'base_link.STL'))
    fig, axs = plt.subplots(2, 3, figsize=(COL_W, 2.55))
    order = ['基元实心球', '网格 URDF', '基元+显式空心惯量']
    for k, name in enumerate(order):
        img, view, proj = shots[name]
        axs[0, k].imshow(img)
        axs[0, k].set_title(name, fontsize=6.0, pad=2)
        axs[0, k].axis('off')
        axs[1, k].imshow(img)
        axs[1, k].axis('off')
        if name == '网格 URDF':
            # 真实网格碰撞体的离散多边形轮廓(区别于解析球面的光滑圆)
            _wire_mesh_silhouette(axs[1, k], stl, ball_pos, view, proj, W, H,
                                  **GREEN_W)
        else:
            _wire_sphere(axs[1, k], ball_pos, BALL_R, view, proj, W, H, **GREEN_W)
        for bb in aabbs:
            _wire_aabb(axs[1, k], bb, view, proj, W, H, **GREEN_W)
        # 线框含画幅外投影点: 画完后钉死像素坐标范围, 由 matplotlib 裁剪
        axs[1, k].set_xlim(0, W)
        axs[1, k].set_ylim(H, 0)
    figstyle.panel(axs[0, 0], 'a', dx=-0.10)
    figstyle.panel(axs[1, 0], 'b', dx=-0.10)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.01,
                        wspace=0.03, hspace=0.06)
    save(fig, 'fig_4-7_schemes', tikz=False, raster=True,
         tex_width=r'\columnwidth',
         caption='球体三种构建路线的渲染对照(上排常规渲染, 下排绿色碰撞骨架: '
                 '球面/台面/网): 基元实心球与基元+显式空心惯量的碰撞几何同为解析'
                 '球面, 网格 URDF 为建模导出的离散网格凸包; 参数与行为见表 4-1 与 '
                 '四组标定实验')


def _smooth_noise(n, k, rng):
    """一维平滑值噪声(线性插值 + smoothstep), 供程序化木纹用。"""
    p = rng.normal(0.0, 1.0, k)
    xi = np.linspace(0.0, k - 1.0, n)
    i0 = np.floor(xi).astype(int)
    i1 = np.minimum(i0 + 1, k - 1)
    f = xi - i0
    t = f * f * (3.0 - 2.0 * f)
    return p[i0] * (1.0 - t) + p[i1] * t


def _wood_tex(w=1024, h=192, seed=48, freq=6.0, strength=0.75, fiber=0.08,
              ply=5, angle=0.0, prof=1.10, fade=0.85, ply_a=0.50,
              dark=(158, 126, 72)):
    """程序化木纹贴图(0..1 RGB): 横向细纹线(正弦相位 + 平滑噪声扰动,
    可给倾角 angle 度, 物理坐标里转相位) + 顺纹逐行明暗 + 板层胶线。
    默认值按印刷可见度调强(首版 s.30/prof.55/freq9 经 3 倍降采样后
    纹线几乎不可辨, 用户反馈后加粗加深): prof = 纹线高斯半宽(相位单位,
    越大线越粗), fade = 纹线沿线保持率下限, ply_a = 胶线加深强度
    (须大于纹线强度, 保住板层比纹路重的层级), dark = 纹线与胶线的暗色。
    底板为多层薄木片粘合, 截面呈水平分界(胶线不随纹线倾斜);
    淡棕同色系, 保持与面胶/海绵一致的扁平示意语言。固定种子保证再生确定。"""
    rng = np.random.default_rng(seed)
    base = np.array([200, 168, 112]) / 255.0
    dark = np.array(dark) / 255.0
    wav = np.zeros(w)
    for amp, k in ((1.0, 4), (0.45, 9), (0.22, 18)):
        wav += amp * _smooth_noise(w, k, rng)
    th = np.deg2rad(angle)
    yy = np.linspace(0.0, 1.0, h)[:, None]
    xx = np.arange(w)[None, :] / h   # 物理横坐标(以纹理高度为单位, 近各向同性)
    u = yy * np.cos(th) + xx * np.sin(th)
    v = np.sin(2.0 * np.pi * (u * freq + 0.04 * wav[None, :]))
    line = np.exp(-(v / prof) ** 2)
    line *= fade + (1.0 - fade) * _smooth_noise(w, 7, rng)[None, :]
    row = 0.5 + 0.5 * _smooth_noise(h, 48, rng)[:, None]
    a = np.clip(strength * line + fiber * (row - 0.5), 0.0, 1.0)
    img = (base[None, None, :] * (1 - a[..., None])
           + dark[None, None, :] * a[..., None])
    for i in range(1, ply):
        d = np.exp(-((yy[:, 0] - i / ply) * h / 2.5) ** 2)[:, None, None]
        img = img * (1 - ply_a * d) + dark[None, None, :] * (ply_a * d)
    band = np.where(np.floor(yy[:, 0] * ply) % 2 == 1, 0.05, 0.0)[:, None]
    return np.clip(img * (1 - band[..., None]), 0.0, 1.0)


def fig46_rubbers():
    """图 4-6 三套胶皮参数方案示意(自绘截面, 单栏三列)。

    审稿批注 #11 请求商家/官网图, 三品牌官方源在本机网络均不可达,
    按预批回退为自绘示意并声明; 海绵色差(蓝/橙/浅灰)为在售档位公认特征。
    三审反馈: 层名原在每格右侧重复三次, 改为只在图左端总标注一次;
    空出的标注位由色块加宽回收(占满面板宽, 与参数卡对齐);
    层间空隙减半(0.02 -> 0.01)。面板用 add_axes 固定位置, 层名与引出线
    横向取图坐标纵向取 (a) 数据坐标, 免受 save() tight_layout 重排影响。
    四审反馈: 底板由纯色改程序化木纹 + 五层板线(三候选整面板对比后
    用户拍板 B 案), imshow 贴图 + 描边矩形叠上。
    五审反馈: 三格木纹原完全相同且水平, 改分格倾角 (a) -5°/(b) 0°/(c) +4°
    (中格保持水平, 胶线恒水平不动)。
    六审反馈: 面胶下表面按反胶实际结构加颗粒齿排(top_sheet 多边形一次
    成形避免矩形拼缝), 上表面平整为摩擦面, 齿尖没入海绵上缘表达粘合。
    七审反馈: 三格面胶原为同色易被读成同一胶皮, 按档位微调色(A 旗舰
    鲜亮/B 粘套深枣红/C 普及灰砖), 沿亮度轴区分(色盲安全), 同守红系,
    色差仅示意档位气质非实物色准。
    """
    from matplotlib.lines import Line2D
    from matplotlib.transforms import blended_transform_factory

    cols = [
        ('A 旗舰混合', '参照蝴蝶\nD09c/Tenergy 05', '#3A6FBF', '蓝海绵',
         dict(mu='1.6', e='0.82'), '#C43B27', '#7E2419'),
        ('B 国产粘套', '参照红双喜\n狂飙 3', '#E07B39', '橙海绵',
         dict(mu='1.8', e='0.80'), '#99272D', '#61181D'),
        ('C 普及基准', '参照 729\n普及套', '#C9C9C9', '浅色硬海绵',
         dict(mu='1.4', e='0.84'), '#B24E42', '#743129'),
    ]
    fig = plt.figure(figsize=(COL_W, 2.05))
    # 左端留层名标注列(0.085), 面板等宽等距, 右缘 0.99 与原版一致
    left, gap = 0.085, 0.03
    w = (0.99 - left - 2 * gap) / 3
    axs = [fig.add_axes([left + i * (w + gap), 0.03, w, 0.83]) for i in range(3)]
    blades = [_wood_tex(angle=-5.0), _wood_tex(angle=0.0), _wood_tex(angle=4.0)]
    # 面胶颗粒参数: 反胶颗粒面朝海绵, 截面底缘呈齿排; 齿尖压进海绵面
    # (覆盖海绵上缘描线, 表达颗粒与海绵粘合), 齿高 0.025 约印刷 10px
    PIP_N, PIP_W = 16, 0.62          # 齿数与齿宽占节距比例

    def top_sheet():
        """面胶多边形: 上表面平整(摩擦面), 下表面一排颗粒(齿尖没入海绵)。"""
        x0, x1 = 0.02, 0.98
        y_top, y_body, y_tip = 0.95, 0.80, 0.775
        pitch = (x1 - x0) / PIP_N
        tw = PIP_W * pitch
        verts = [(x0, y_top), (x1, y_top), (x1, y_body)]
        for i in range(PIP_N - 1, -1, -1):
            c = x0 + (i + 0.5) * pitch
            verts += [(c + tw / 2, y_body), (c + tw / 2, y_tip),
                      (c - tw / 2, y_tip), (c - tw / 2, y_body)]
        return verts + [(x0, y_body)]

    for ax, blade, (tag, ref, sponge, sponge_lab, prm, rubber,
                    rubber_edge) in zip(axs, blades, cols):
        # 分层截面: 色块加宽占满面板(与参数卡对齐), 层间空隙 0.02->0.01
        ax.add_patch(plt.Rectangle((0.02, 0.42), 0.96, 0.37, fc=sponge,
                                   ec='#666666', lw=0.8))
        # 面胶色按档位微调(旗舰鲜亮/粘套深枣红/普及灰砖), 沿亮度轴区分
        # (色盲安全), 同守红系; 色差仅示意档位气质, 非实物色准
        ax.add_patch(plt.Polygon(top_sheet(), closed=True, fc=rubber,
                                 ec=rubber_edge, lw=0.8))
        # 底板: 木纹贴图 + 描边矩形叠边(aspect='auto' 防 imshow 强制等比)
        ax.imshow(blade, extent=(0.02, 0.98, 0.24, 0.41), aspect='auto',
                  interpolation='bilinear', origin='lower', zorder=1.5)
        ax.add_patch(plt.Rectangle((0.02, 0.24), 0.96, 0.17, fill=False,
                                   ec='#8A6E42', lw=0.8, zorder=2))
        # 参数卡: 白底圆角 + 7.2pt 深色大字(修复色块上深字对比度不足)
        ax.add_patch(FancyBboxPatch((0.02, 0.01), 0.96, 0.13,
                                    boxstyle='round,pad=0.008', fc='#FAFAFA',
                                    ec='#C9C9C9', lw=0.7))
        ax.text(0.28, 0.075, 'μ %s' % prm['mu'], fontsize=7.2, ha='center',
                va='center', color='#1A1A1A')
        ax.text(0.72, 0.075, 'e %s' % prm['e'], fontsize=7.2, ha='center',
                va='center', color='#1A1A1A')
        ax.text(0.50, 0.196, sponge_lab, fontsize=5.6, ha='center', va='center',
                color='#7A7A7A')
        ax.text(0.50, 1.20, tag, fontsize=6.8, ha='center', va='center',
                fontweight='bold', color='#1A1A1A')
        ax.text(0.50, 1.03, ref, fontsize=5.8, ha='center', va='center',
                color='#555555', linespacing=1.25)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.30)
        ax.set_axis_off()
    # 层名总标注: 只在面板 (a) 左侧一次, 引出线指向色块左缘
    trans = blended_transform_factory(fig.transFigure, axs[0].transData)
    edge_l = left + 0.02 * w
    for y0, y1, lab in ((0.80, 0.95, '面胶'), (0.42, 0.79, '海绵'),
                        (0.24, 0.41, '底板')):
        y_c = (y0 + y1) / 2
        fig.add_artist(Line2D([edge_l - 0.0122, edge_l], [y_c, y_c],
                              transform=trans, color='#9A9A9A', lw=0.6,
                              solid_capstyle='butt'))
        fig.text(edge_l - 0.0183, y_c, lab, transform=trans, fontsize=6.0,
                 ha='right', va='center', color='#1A1A1A')
    figstyle.panel(axs[0], 'a', dx=-0.06)
    figstyle.panel(axs[1], 'b', dx=-0.06)
    figstyle.panel(axs[2], 'c', dx=-0.06)
    save(fig, 'fig_4-8_rubbers', tikz=False, raster=True,
         tex_width=r'\columnwidth',
         caption='三套胶皮参数方案示意(自绘截面示意, 非官方商品图): A 参照蝴蝶 '
                 'D09c/Tenergy 05 一类旗舰混合套, B 参照红双喜狂飙 3 一类国产粘套, '
                 'C 参照 729 一类普及套; μ 为设定摩擦系数, e 为设定弹性(表 4-3)')


def fig82_contactmodel():
    """图 8-3 自建接触分析模型注入思路: 海报级三区全景(问题/管线/锚点)。FULL_W。

    审稿批注 #13 + 二轮意见: 每环节配仿真图示/机理小图/公式说明。
    模型属展望项, 公式为拟采用口径, 渲染取自现行环境; 淡雅色盲友好配色
    (雾蓝/赭橙/灰绿 + 文字标签, 不裸靠色相)。公式 parent ≥7.5pt
    (mathtext 下标 0.7× 后仍过 5pt 地板)。
    """
    import sys
    sys.path.insert(0, ROOT)
    import pybullet as pb
    import pybullet_data
    import yaml

    ASSETS = os.path.join(ROOT, 'src', 'v2', 'assets')
    cid = pb.connect(pb.DIRECT)
    pb.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=cid)
    pb.setGravity(0, 0, -9.81, physicsClientId=cid)
    pb.loadURDF('plane.urdf', physicsClientId=cid)
    pb.loadURDF(os.path.join(ASSETS, 'table', 'pingpong_table5.urdf'),
                basePosition=[0, 0, 0], useFixedBase=True, physicsClientId=cid)
    robot = pb.loadURDF(os.path.join(ASSETS, 'combined_robot_paddle', 'urdf',
                                      'combined_robot_paddle.urdf'),
                        basePosition=[0, -2.5, 0], useFixedBase=True,
                        physicsClientId=cid)
    with open(os.path.join(ROOT, 'src/v2/configs/robot_return.yaml'),
              encoding='utf-8') as f:
        for j, q in enumerate(yaml.safe_load(f)['initial_joint_pos']):
            pb.resetJointState(robot, j, q, physicsClientId=cid)
    face_idx = next(j for j in range(pb.getNumJoints(robot, physicsClientId=cid))
                    if 'face' in pb.getJointInfo(robot, j, physicsClientId=cid)[12]
                    .decode())
    # 拍面中心与法向取 yaml 初始位形的 face_link 正向运动学实测值
    st = pb.getLinkState(robot, face_idx, computeLinkVelocity=0,
                         computeForwardKinematics=1, physicsClientId=cid)
    p0 = np.array(st[4])
    rt = pb.getMatrixFromQuaternion(st[5])
    nrm = np.array([rt[6], rt[7], rt[8]])
    ball = p0 + nrm * 0.028
    pb.loadURDF(os.path.join(ASSETS, 'ball', 'urdf', 'ball.urdf'),
                basePosition=ball.tolist(), physicsClientId=cid)
    mid = ((p0 + ball) / 2).tolist()

    def shot(w, h, dist, yaw, pitch):
        view = pb.computeViewMatrixFromYawPitchRoll(mid, dist, yaw, pitch, 0, 2,
                                                    physicsClientId=cid)
        proj = pb.computeProjectionMatrixFOV(46, w / h, 0.05, 12,
                                             physicsClientId=cid)
        _, _, rgb, _, _ = pb.getCameraImage(w, h, viewMatrix=view,
                                            projectionMatrix=proj,
                                            renderer=pb.ER_TINY_RENDERER,
                                            physicsClientId=cid)
        img = np.asarray(rgb, dtype=np.uint8).reshape(h, w, 4)[:, :, :3]
        return img, view, proj

    img_a, _, _ = shot(427, 480, 0.42, 160, -16)   # 近接触竖幅(问题层)
    img_b, view_b, proj_b = shot(640, 258, 0.55, 150, -22)  # 宽幅(回写续算)
    pb.disconnect(cid)

    # ---- 版面: 主画布 0..100 × 0..58, 三区 ----
    fig = plt.figure(figsize=(FULL_W, 4.15))
    axm = fig.add_axes([0, 0, 1, 1])
    axm.set_xlim(0, 100)
    axm.set_ylim(0, 58)
    axm.axis('off')

    TXT, GRY, ARW = '#2B2B2B', '#7A7A7A', '#4D4D4D'
    XM = '#B0532E'                      # 丢失维度标注(哑赭, 同 S2 族)
    ZA, ZB, ZC = '#F1F3F6', '#F4F8F5', '#F8F4EA'
    C1, C2, C3, C4 = '#4A79A5', '#C0622F', '#3F8A76', '#5F6B9E'
    S1_FC, S2_FC, S3_FC, S4_FC = ('#E9F0F7', '#F8E9DC', '#E4F0EB', '#EDEBF2')

    def card(x0, y0, x1, y1, fc, ec, lw=1.1):
        # 坐标 0..100 单位极小(1u≈0.07in), pad 默认圆角仅 ~1.3pt 视同直角,
        # 显式给 rounding_size(卡片 1.4u≈7pt / 小版面 1.1u / 区底 2.0u)
        axm.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                     boxstyle='round,pad=0.25,rounding_size=1.4',
                                     fc=fc, ec=ec, lw=lw))

    def plate(x0, y0, x1, y1):
        axm.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                     boxstyle='round,pad=0.2,rounding_size=1.1',
                                     fc='#FFFFFF', ec=PL_E, lw=0.7))

    PL_E = '#D9D9D9'
    # ---- 区底色与区题 ----
    for x0, x1, bg, tt in ((1.2, 18.8, ZA, '现状: 单帧接触求解'),
                           (20.4, 75.6, ZB, '自建接触分析流程(设计构想)'),
                           (77.4, 98.8, ZC, '实测锚点(已标定)')):
        axm.add_patch(FancyBboxPatch((x0, 1.5), x1 - x0, 55,
                                     boxstyle='round,pad=0.3,rounding_size=2.0',
                                     fc=bg,
                                     ec=(0.82, 0.84, 0.86, 0.45), lw=0.8))
        axm.text((x0 + x1) / 2, 54.2, tt, ha='center', fontsize=8.2,
                 fontweight='bold', color=TXT)

    # ---- 区 A: 问题层 ----
    ax_r1 = fig.add_axes([2.8 / 100, 39 / 58, 14.4 / 100, 14 / 58])
    ax_r1.imshow(img_a)
    ax_r1.axis('off')
    axm.text(10, 37.2, '现行: 球-拍单帧接触(渲染)', fontsize=6.2, ha='center',
             color=GRY)
    axm.text(10, 32.6, '× 切向形变时序丢失', fontsize=6.2, ha='center',
             color=XM)
    axm.text(10, 29.2, '× 旋转维度不解析', fontsize=6.2, ha='center', color=XM)
    plate(2, 8, 18, 25.5)
    axm.text(10, 23.3, '现行法向冲量', fontsize=6.2, ha='center', color=GRY)
    axm.text(10, 19.4, r'$J_n = -(1{+}e)\,v_n^{\rm rel}\,/$', fontsize=8.2,
             ha='center', va='center', color=TXT)
    axm.text(10, 12.8, r'$(\,1/m_B + 1/m_s\,)$', fontsize=8.2,
             ha='center', va='center', color=TXT)
    axm.text(10, 9.6, '仅恢复法向能量, 无切向记忆', fontsize=6.2, ha='center',
             color=GRY)

    # ---- 区 B: S1..S4 管线 ----
    # S1 事件检测
    card(22.4, 33, 43.6, 50.5, S1_FC, C1)
    axm.text(23.6, 48.4, 'S1 · 接触事件检测', fontsize=7.3, fontweight='bold',
             color=C1)
    axm.text(23.6, 45.7, '1 ms 子步扫描接触流形', fontsize=6.2, color=TXT)
    axm.text(23.6, 43.2, '法向速度过零 → 事件锁存', fontsize=6.2, color=TXT)
    axm.add_patch(plt.Circle((27.5, 34.6), 1.3, fc='#C9D6E6', ec=C1, lw=1.0))
    axm.add_patch(plt.Circle((35.0, 34.6), 1.3, fc='#E9F0F7', ec=C1, lw=1.0))
    figstyle.arrow(axm, (29.1, 34.6), (33.2, 34.6), color=ARW, lw=0.9, mut=7)
    axm.text(38.9, 34.6, '子步球位', fontsize=6.2, va='center', color=GRY)
    plate(23.4, 36.2, 42.6, 41.8)
    axm.text(33.0, 39.0, '$t_c:\\ v_n(t_c)=0$', fontsize=8.2,
             ha='center', va='center', color=TXT)
    # S2 胶皮层接触分析(hero)
    card(49.4, 26, 74.0, 52.5, S2_FC, C2, lw=1.6)
    axm.text(50.8, 50.2, 'S2 · 胶皮层接触分析(自建核心)', fontsize=8.2,
             fontweight='bold', color=C2)
    # 形变机理小图(矢量): 球压胶皮, 顶缘凹陷
    sag_xs = [50.6, 53.2, 55.5, 57.8, 60.4]
    sag_ys = [38, 38, 36.4, 38, 38]
    axm.plot(sag_xs, sag_ys, color=C2, lw=1.6)
    axm.plot([50.6, 60.4], [38, 38], color=C2, lw=0.7, ls=(0, (2, 2)), alpha=0.5)
    axm.add_patch(plt.Polygon(list(zip(sag_xs, sag_ys)) + [(60.4, 31),
                                                           (50.6, 31)],
                              closed=True, fc='#F1D9C4', ec='none', alpha=0.55))
    axm.add_patch(plt.Circle((55.5, 39.4), 3.0, fc='#EFE6D2', ec='#8A6E42',
                             lw=1.1))
    figstyle.arrow(axm, (52.4, 45.2), (54.6, 42.0), color=ARW, lw=0.9, mut=7)
    axm.text(51.6, 46.0, '入射 $v$', fontsize=6.2, color=GRY)
    figstyle.arrow(axm, (58.6, 35.2), (58.6, 42.2), color=C3, lw=0.9, mut=7)
    axm.text(59.4, 39.0, '恢复', fontsize=6.2, color=C3)
    axm.text(52.7, 35.0, '$J_t$', fontsize=8.2, color=C2)
    axm.text(55.5, 30.6, '胶皮(黏弹层)', fontsize=6.2, ha='center', color=GRY)
    plate(62.6, 39.5, 73.2, 47.5)
    axm.text(67.9, 43.9, r'$J_t=\int\mu\,\lambda_n\,\mathrm{d}t$', fontsize=8.2,
             ha='center', va='center', color=TXT)
    axm.text(67.9, 40.8, '按接触时序积分', fontsize=6.2, ha='center',
             color=GRY)
    plate(62.6, 28.6, 73.2, 38.2)
    axm.text(67.9, 34.6, r'$\Delta v_t = J_t\,/\,m$', fontsize=8.2,
             ha='center', va='center', color=TXT)
    axm.text(67.9, 31.0, r'$\Delta\omega = r\,J_t\,/\,I$', fontsize=8.2,
             ha='center', va='center', color=TXT)
    axm.text(71.6, 27.2, '公式为拟采用口径', fontsize=6.2, ha='right',
             color=GRY)
    # S3 锥形摩擦限幅
    card(49.4, 3, 74.0, 23, S3_FC, C3)
    axm.text(50.8, 20.8, 'S3 · 锥形摩擦限幅', fontsize=7.3, fontweight='bold',
             color=C3)
    axm.plot([54, 51.4, 54, 56.6, 54], [5.5, 14, 15.8, 14, 5.5],
             color=C3, lw=1.1)
    figstyle.arrow(axm, (54, 5.5), (54, 15.6), color=ARW, lw=0.9, mut=7)
    axm.text(54.6, 16.7, '$J_n$', fontsize=8.2, color=TXT)
    figstyle.arrow(axm, (54, 5.5), (55.6, 11.6), color=C2, lw=1.0, mut=7)
    axm.text(56.5, 10.8, '$J_t$', fontsize=8.2, color=C2)
    axm.text(54, 4.1, '$\\mu=\\tan\\alpha$', fontsize=6.2, ha='center',
             color=GRY)
    plate(61, 8.5, 72.8, 15.5)
    axm.text(66.9, 12.2, '$|J_t| \\leq \\mu\\, J_n$', fontsize=8.2,
             ha='center', va='center', color=TXT)
    axm.text(66.9, 6.6, '超出锥面即滑动', fontsize=6.2, ha='center', color=GRY)
    # S4 状态回写与续算
    card(22.4, 3, 43.6, 23, S4_FC, C4)
    axm.text(23.6, 20.8, 'S4 · 状态回写与续算', fontsize=7.3, fontweight='bold',
             color=C4)
    plate(23.4, 14.8, 42.6, 19.3)
    axm.text(33.0, 17.0, r'$v \leftarrow v+\Delta v_t\quad'
             r'\omega \leftarrow \omega+\Delta\omega$', fontsize=8.2,
             ha='center', va='center', color=TXT)
    axm.text(23.6, 12.4, '回写后仿真继续, 回到 S1(下一子步)', fontsize=6.0,
             color=TXT)
    ax_r2 = fig.add_axes([23.4 / 100, 3.6 / 58, 19.4 / 100, 7.7 / 58])
    ax_r2.imshow(img_b)
    ax_r2.axis('off')
    px, py, ok = _proj_to_px([ball], view_b, proj_b, 640, 258)
    if ok[0]:
        th = np.linspace(np.pi * 0.15, np.pi * 1.05, 24)
        rr = 26.0
        ax_r2.plot(px[0] + rr * np.cos(th), py[0] - rr * np.sin(th) * 0.85,
                   color=C2, lw=1.2)
    # ---- 主流动线 ----
    figstyle.arrow(axm, (18.9, 41), (22.2, 41), color=ARW, lw=1.3, mut=9)
    FLOW_B = dict(fc='#FFFFFF', ec='none', alpha=0.92, pad=1.2)
    figstyle.arrow(axm, (43.7, 41.5), (49.2, 41.5), color=ARW, lw=1.3, mut=9)
    axm.text(46.5, 43.5, '冲量解', fontsize=6.2, ha='center', color=GRY,
             bbox=FLOW_B)
    figstyle.arrow(axm, (61.8, 25.8), (61.8, 23.2), color=ARW, lw=1.3, mut=9)
    axm.text(64.6, 24.4, '限幅', fontsize=6.2, ha='center', color=GRY,
             bbox=FLOW_B)
    figstyle.arrow(axm, (49.3, 13), (43.8, 13), color=ARW, lw=1.3, mut=9)
    axm.text(46.5, 15.0, '回写', fontsize=6.2, ha='center', color=GRY,
             bbox=FLOW_B)
    # ---- 区 C: 实测锚点 ----
    for y0, y1, val, lab in (
            (41, 50.5, 'e ≈ 0.78', '静止平拍回弹实测'),
            (28.5, 39, 'μ ≈ 1.7~2.8', '粘套滑角换算, 全在饱和区'),
            (16, 26.5, '$\\omega_{\\rm sat}$ ≈ 100 rad/s', '现引擎出射旋转上限')):
        card(78.4, y0, 97.8, y1, '#FFFFFF', '#D9D9D9', lw=0.8)
        axm.text(88.1, y1 - 2.6, val, fontsize=9.5, ha='center',
                 fontweight='bold', color=C3)
        axm.text(88.1, y0 + 2.4, lab, fontsize=6.2, ha='center', color=GRY)
    card(78.4, 3, 97.8, 13.5, '#FFFFFF', '#D9D9D9', lw=0.8)
    axm.text(88.1, 10.6, '训练接入点', fontsize=6.5, ha='center',
             fontweight='bold', color=C4)
    axm.text(88.1, 6.2, '随决策层训练(报告六)\n接入并在训练侧评估', fontsize=6.2,
             ha='center', va='center', color=TXT, linespacing=1.3)
    axm.plot([77.4, 74.1], [45, 45], color=GRY, lw=0.8, ls=(0, (3, 2)))
    save(fig, 'fig_8-3_contactmodel', tikz=False,
         caption='自建接触分析模型的注入思路(设计构想示意): 左为现行单帧接触求解'
                 '(仅法向冲量, 缺切向形变时序与旋转); 中为四阶段注入流程(S1 事件'
                 '检测, S2 胶皮层接触分析, S3 锥形摩擦限幅, S4 状态回写与续算, '
                 '公式为拟采用口径); 右为已标定的实测锚点与训练接入点')


if __name__ == '__main__':
    for fn in (fig41, fig42, fig43, fig44, fig45_schemes, fig46_rubbers, fig52,
               fig53, fig54, fig71, fig21, fig32, fig51, fig61, fig62, fig81,
               fig82_contactmodel, fig91,
               fig_calib_scenes, fig_bounce_mech, fig_boundary_scene,
               state_paths_md):
        try:
            fn()
        except Exception as ex:
            import traceback
            print(f'  [skip {fn.__name__}] {ex}')
            traceback.print_exc()
    dump_captions()
