"""报告四 Q4 插图生成: 数据图 4-1..4-3/5-1..5-3/6-1/7-1/8-1..8-2 + 图 4-1 复用。

数据: data/q4/*.npz(q4_exp_* 输出); 输出: docs/q4_figs/ 下三格式:
  *.png(300dpi, markdown 预览) + *.pdf(矢量, LaTeX 管线嵌入, 文字可选中)
  + *.tikz(UTF-8, preview 手册矢量嵌入, caption 见 fig_captions.md)。
图 7-1 热图走 png+pdf(无 tikz): imshow 触发 tikzplotlib 多页导出碎片 bug。
图 4-1 出射角偏折 = 复用报告三 图 4-4(不重画, 复制带引用)。
tikz 管线依赖 tools/tikz_compat.py 兼容层(mpl 3.11 × tikzplotlib 0.10.1)。
风格: figstyle 期刊基座, 全部按最终印刷尺寸设计(COL_W 3.5 / FULL_W 7.16 in)。
"""
import os
import re
import shutil

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms

import tikz_compat  # noqa: F401  必须先于 tikzplotlib import
import tikzplotlib

import figstyle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data', 'q4')
OUT = os.path.join(ROOT, 'docs', 'q4_figs')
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


def save(fig, name, caption=None, tikz=True, tex_width=r'\textwidth'):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name + '.png'), bbox_inches='tight', dpi=300)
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
    md = ['# Q4 图注建议(从图内标题迁移, 供报告 LaTeX caption 直接引用)', '',
          '> 注: 下列图无 tikz 版本(仅 png/pdf)时, LaTeX 中仍按图片嵌入: '
          '`\\includegraphics{...}` 或 pandoc 引用 png。', '']
    for name in sorted(CAPTIONS):
        has_tikz = os.path.exists(os.path.join(OUT, name + '.tikz'))
        cap = CAPTIONS[name].replace('%', '\\%')
        md.append('- `%s%s`: %s' % (name, '.tikz' if has_tikz else '.png', cap))
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(md))
    print('captions ->', path)


def fig41():
    """图 4-1 出射角偏折 = 复用报告三 图 4-4(不重画, png+pdf 复制带引用)。"""
    for ext in ('png', 'pdf'):
        src = os.path.join(ROOT, 'docs', 'q3_figs', 'fig_4-4_oblique.' + ext)
        dst = os.path.join(OUT, 'fig_4-1_oblique.' + ext)
        if os.path.exists(src):
            shutil.copy2(src, dst)
        print('copied', dst)


def fig_bounce_scene():
    """图 4-2 多弹跳衰减链实验场景+实测轨迹: PyBullet 三格与高度时间曲线
    (复用 q4_exp_bounce_scene, 曲线为同参数复跑的实测轨迹)。"""
    import q4_exp_bounce_scene
    q4_exp_bounce_scene.main()
    CAPTIONS['fig_bounce_scene'] = (
        '多弹跳衰减链实验场景与实测轨迹: 上排 PyBullet 渲染三格(下落中/首弹顶点/次弹顶点), '
        '下排实测高度时间轨迹(实线)与理论峰值衰减对照(虚线, h_n=h_0·e^{2n}, '
        '由 e=√(h_{n+1}/h_n) 推得), (a)(b)(c) 标记对应上排三格时刻')


def fig42():
    """图 4-2 多弹跳能量衰减: 峰值高度对飞行序号 + 理论衰减线两条 + 反测 e 子图。"""
    m = load('fidelity.npz')
    peaks, n = m['peaks'], len(m['peaks'])
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.5))
    ax = axes[0]
    x = np.arange(n)
    ax.plot(x, peaks, 'o-', color=BLUE, lw=1.2, ms=3.5, label='仿真连弹峰值高度')
    ax.plot(x[1:], m['line_meas'], '--', color=GREEN, lw=1.2,
            label='理论衰减线 e=%.3f(实测)' % m['e_ref_meas'])
    ax.plot(x[1:], m['line_pred'], ':', color=RED, lw=1.2,
            label='理论衰减线 e=%.2f(预测器现行)' % m['e_ref_pred'])
    ax.set_xlabel('飞行序号(0=下落段)')
    ax.set_ylabel('飞行峰值高度 (m)')
    figstyle.legend(ax, fontsize=6.2, loc='lower left')
    figstyle.panel(ax, 'a')
    ax = axes[1]
    er = m['e_ratio']
    ax.plot(x[1:], er, 's-', color=ORANGE, ms=3.5, lw=1.1)
    ax.axhline(m['e_ref_meas'], color=GREEN, ls='--', lw=1.0,
               label='落高法 e=%.3f' % m['e_ref_meas'])
    ax.set_xlabel('弹跳序号')
    ax.set_ylabel('反测恢复系数 e')
    ax.set_ylim(0.90, 1.02)
    figstyle.legend(ax, fontsize=6.2, loc='lower right')
    figstyle.panel(ax, 'b')
    save(fig, 'fig_4-2_decay',
         caption='竖直落球连弹(起点高 1.2 m)峰值高度衰减与理论衰减线对比, 横轴为飞行序号(0 为初始下落段); '
                 '(b) 由峰值序列反测恢复系数(中位 %.3f), 与落高法在首段互证' % np.median(er))


def fig43():
    """图 4-3 有无风阻轨迹对(侧视) + 弹道反解落点偏移分布。"""
    m = load('fidelity.npz')
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.5))
    ax = axes[0]
    ax.plot(m['traj_off'][:, 1], m['traj_off'][:, 2], color=ORANGE, lw=1.2,
            label='无风阻(弹道反解基准)')
    ax.plot(m['traj_on'][:, 1], m['traj_on'][:, 2], color=BLUE, lw=1.2,
            label='含风阻(β=0.134/m)')
    ax.axhline(0.76, color='k', lw=0.6)
    ax.axvline(0, color='gray', ls='--', lw=0.6)
    l_on, l_off = m['land_on'], m['land_off']
    ax.plot([l_on[1]], [0.78], 'o', color=BLUE, ms=4)
    ax.plot([l_off[1]], [0.78], 'o', color=ORANGE, ms=4)
    dx = l_off[1] - l_on[1]
    # 偏移标注放左下空白区(曲线下降通道与格线位置之外, 右移避开 y 轴脊线), 白底隔离
    ax.text(1.15, 0.845, '风阻致落点偏移\n%.1f cm' % (abs(dx) * 100),
            ha='center', va='center', fontsize=6.5, color=RED, linespacing=1.4,
            bbox=dict(facecolor='white', edgecolor='none', alpha=0.9, pad=1.5))
    ax.set_xlabel('y (m)')
    ax.set_ylabel('z (m)')
    ax.set_xlim(1.6, -1.0)
    # 图例横排置于轴上方: 右上角压橙色下降段(数据遮挡), 轴内无处可放
    figstyle.legend(ax, fontsize=6.2, loc='lower left', bbox_to_anchor=(0, 1.02),
                    ncol=2, columnspacing=0.9, handlelength=1.6)
    figstyle.panel(ax, 'a')
    ax2 = axes[1]
    off = m['off'] * 1000
    ax2.hist(off, bins=18, color=BLUE, alpha=0.75)
    ax2.axvline(np.median(off), color=RED, ls='--', lw=1.0)
    ax2.text(np.median(off) + 5, ax2.get_ylim()[1] * 0.9,
             '中位 %.0f mm' % np.median(off), fontsize=6.5, color=RED,
             bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=1.0))
    ax2.set_xlabel('反解目标落点与实际落点偏差 (mm)')
    ax2.set_ylabel('发球数')
    figstyle.panel(ax2, 'b')
    save(fig, 'fig_4-3_aero_pair',
         caption='有无风阻弹道反解回台对比与风阻致落点偏移分布(同一初速 y=%.3f m/s, '
                 '100 发): 偏移中位 %.0f mm, 方向沿飞行方向收缩'
                 % (m['serve_vel'][1], np.median(off)))


def fig51():
    """图 5-1 收敛阶双对数图: euler/mid/rk4 误差对步长。COL_W 单面板。"""
    m = load('integrators.npz')
    dt = m['dt_set']
    methods = [('欧拉', m['order3d'][0], BLUE), ('显式中点', m['order3d'][1], ORANGE),
               ('RK4(现行)', m['order3d'][2], GREEN)]
    fig, ax = plt.subplots(figsize=(COL_W, 2.9))
    for nm, err, col in methods:
        sl = -np.polyfit(np.log10(1 / dt), np.log10(err), 1)[0]
        ax.loglog(1 / dt, err, 'o-', color=col, lw=1.1, ms=3.5,
                  label='%s(实测阶 %.1f)' % (nm, sl))
    ax.set_xticks([30, 60, 120, 240, 480], ['30', '60', '120', '240', '480'])
    # 对数轴刻度改明文, 灭 mathtext 上标(设计值 0.7x 缩后跌破 5pt 地板)
    ax.set_yticks([10, 100], ['10', '100'])
    ax.minorticks_off()
    ax.set_xlabel('积分步长倒数 (1/s)')
    ax.set_ylabel('0.5 s 飞行端点位置误差 (m)')
    figstyle.legend(ax, fontsize=6.2, loc='upper right')
    save(fig, 'fig_5-1_order',
         caption='三种积分器收敛阶双对数图(RK4@1e-4 步长为参考解), 实测阶与理论阶 1/2/4 一致')


def fig52():
    """图 5-2 改进前后: 首落点误差(不变地板)与弹跳后窗轨迹误差(收益)。"""

    def bars(ax, keys):
        names = ['现行', '改进A', '改进A+B']
        med, p95 = [], []
        for k in keys:
            s = np.asarray(m[k], float)
            s = s[~np.isnan(s)]
            med.append(np.median(s) * 1000)
            p95.append(np.percentile(s, 95) * 1000)
        xpos = np.arange(3)
        ax.bar(xpos, med, 0.5, color=[BLUE, ORANGE, GREEN])
        ytop = max(p95) * 1.3  # 与 ylim 一致, 标注放须线帽顶上方, 不压须线
        for i, (me, p9) in enumerate(zip(med, p95)):
            ax.errorbar(i, me, yerr=[[me * 0.01], [max(p9 - me, 0.1)]], ecolor='k',
                        elinewidth=0.8, capsize=2.5, fmt='none')
            ax.text(i, p9 + ytop * 0.05, '%.0f' % p9, ha='center',
                    fontsize=6.5, color='k')
        ax.set_xticks(xpos)
        ax.set_xticklabels(names)
        ax.set_ylabel('误差中位数 (mm)')
        ax.set_ylim(0, max(p95) * 1.3)

    m = load('integrators.npz')
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.3))
    bars(axes[0], ['land_cur_dt240', 'land_impA_dt240', 'land_impAB_dt240'])
    bars(axes[1], ['bw_cur_dt240', 'bw_impA_dt240', 'bw_impAB_dt240'])
    figstyle.panel(axes[0], 'a')
    figstyle.panel(axes[1], 'b')
    axes[0].set_title('首落点误差(方案间偏差下界)', fontsize=8)
    axes[1].set_title('弹跳后 0.25 s 轨迹误差(改进作用段)', fontsize=8)
    save(fig, 'fig_5-2_improve',
         caption='触台处理改进前后误差对比(dt=1/240, 柱为中位数, 标注为 95 分位): '
                 '(a) 首落点误差与弹跳律无关, 构成方案间偏差下界; (b) 弹跳后轨迹误差为改进作用段')


def fig53():
    """图 5-3 耗时-误差性价比: 每积分器一条步长扫描轨迹 + rkf45 容差档。COL_W。
    印刷尺寸下图例会压线, 改用线尾直接标注; dt 档位值在表 5-3, 不逐点标注。"""
    m = load('integrators.npz')
    names = m['timing_method']
    sets = m['timing_set']
    sec, err = m['timing_sec'], m['timing_err'] * 1000
    fig, ax = plt.subplots(figsize=(COL_W, 3.0))
    # 方法名入图例(左上空白区): 三方法端点在偏差下界附近几乎重合, 线尾标注必互撞
    _wb = dict(facecolor='white', edgecolor='none', alpha=0.85, pad=1.0)
    for meth, col, lab in (('euler', BLUE, '欧拉'), ('mid', ORANGE, '显式中点'),
                           ('rk4', GREEN, 'RK4(现行)')):
        sel = np.where(names == meth)[0]
        ax.plot(sec[sel], err[sel], 'o-', color=col, ms=3, lw=1.0, label=lab)
    sel = np.where(names == 'rkf45')[0]
    ax.plot(sec[sel], err[sel], 's--', color=RED, ms=4.5, lw=1.0,
            label='RKF45(自适应)')
    # tol 档标注: 末点(最低)放点左侧同高, 其余放右上(入线来自左上, 右侧净空)
    for j, i in enumerate(sel):
        last = j == len(sel) - 1
        ax.annotate('tol=%.0e' % sets[i], (sec[i], err[i]), fontsize=6,
                    color=RED, textcoords='offset points',
                    xytext=(-8, -2) if last else (5, 4),
                    ha='right' if last else 'left', bbox=_wb)
    figstyle.legend(ax, fontsize=6.2, loc='upper left')
    ax.set_xlabel('400 发总耗时 (s)')
    ax.set_ylabel('落点误差中位数 (mm)')
    ax.set_xscale('log')
    # 对数轴刻度改明文, 灭 mathtext 上标(设计值 0.7x 缩后跌破 5pt 地板)
    ax.set_xticks([1, 10, 100], ['1', '10', '100'])
    ax.minorticks_off()
    ax.axhline(14, color='gray', ls='--', lw=0.7)
    # 下界文字放右端净空区, 与虚线留足字号间隙
    ax.text(60, 21, '方案间偏差下界≈14 mm', fontsize=6, color='gray',
            ha='center', va='bottom', bbox=_wb)
    ax.set_ylim(5, 205)
    save(fig, 'fig_5-3_cost',
         caption='积分器耗时对误差的性价比扫描(对数横轴, dt 档位值见表 5-3): 三条步长扫描'
                 '轨迹与 RKF45 自适应容差档, 灰色虚线为方案间偏差下界, 自适应路线被成本曲线排除')


def fig61():
    """图 6-1 敏感性响应曲线: 2×2 子图(β 首落点口径, e/κ 第二落点口径, Magnus 旋度口径)。"""
    m = load('sensitivity.npz')
    lev = m['levels'] * 100
    fig, axes = plt.subplots(2, 2, figsize=(FULL_W, 2.9))
    pairs = [(axes[0, 0], lev, m['dl_beta'] * 1000, 'β(风阻)—首落点指标', m['S_beta']),
             (axes[0, 1], lev, m['dl2_e'] * 1000, '台面恢复系数 e—第二落点指标', m['S_e']),
             (axes[1, 0], lev, m['dl2_kappa'] * 1000, '切向保留系数 κ—第二落点指标', m['S_kappa'])]
    for ax, lv, yy, title, sv in pairs:
        ax.plot(lv, yy, 'o-', color=BLUE, ms=3, lw=1.1)
        ax.set_xlabel('参数扰动 (%)')
        ax.set_ylabel('落点偏移中位数 (mm)')
        ax.set_title('%s   S=%.2f' % (title, sv), fontsize=7.5)
    ax = axes[1, 1]
    lv_m = np.concatenate([m['levels'], m['mag_extra']]) * 100
    yy_m = m['dl_mag_spin'] * 1000
    order = np.argsort(lv_m)
    ax.plot(lv_m[order], yy_m[order], 'o-', color=RED, ms=3, lw=1.1)
    ax.set_xlabel('Magnus 系数扰动 (%)')
    ax.set_ylabel('落点偏移中位数 (mm)')
    ax.set_title('Magnus(旋度 ±50 rad/s 批次)   S=%.2f' % m['S_magnus'], fontsize=7.5)
    figstyle.panel(axes[0, 0], 'a')
    figstyle.panel(axes[0, 1], 'b')
    figstyle.panel(axes[1, 0], 'c')
    figstyle.panel(axes[1, 1], 'd')
    save(fig, 'fig_6-1_sensitivity',
         caption='参数敏感性响应曲线(扫档至 ±100%%, 落点偏移中位数): 归一化敏感系数排序 '
                 'κ(%.2f) > e(%.2f) > β(%.2f) ≫ Magnus(旋度批次 %.2f, 无旋设定响应恒为零)'
                 % (m['S_kappa'], m['S_e'], m['S_beta'], m['S_magnus']))


def fig71():
    """图 7-1 模型×数值误差矩阵热图(png+pdf, 无 tikz: imshow 触发多页碎片 bug)。"""
    m = load('pred_matrix.npz')
    mat = m['matrix_land_med'] * 1000
    fig, ax = plt.subplots(figsize=(COL_W, 2.7))
    im = ax.imshow(mat, cmap='YlOrRd_r', aspect='auto')
    ax.set_xticks(range(3), ['欧拉', '显式中点', 'RK4(现行)'])
    ax.set_yticks(range(3), ['抛物线', '仅风阻', '风阻+Magnus'])
    for i in range(3):
        for j in range(3):
            ax.text(j, i, '%.0f' % mat[i, j], ha='center', va='center', fontsize=7,
                    color='k' if mat[i, j] > 60 else 'white')
    cb = fig.colorbar(im, ax=ax, fraction=0.046)
    cb.set_label('落点误差中位数 (mm)', fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    ax.grid(False)
    save(fig, 'fig_7-1_matrix',
         caption='模型×数值选型矩阵热图: 落点误差中位数(mm), 400 发 @dt=1/240; '
                 '模型轴主导(抛物线行 31 厘米级), 方法轴仅在离散误差未饱和处可见; '
                 '闭式解基线(一维分离) %.0f mm' % (np.nanmedian(m['cf_base_land']) * 1000),
         tikz=False)


def fig81():
    """图 8-1 重标定前后弹跳窗误差直方图两列对叠 + 标定值文字表。"""
    m = load('recalib.npz')
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.4),
                             gridspec_kw={'width_ratios': [3, 2]})
    ax = axes[0]
    a, b = m['bounce_err_before'] * 1000, m['bounce_err_after'] * 1000
    ax.hist(a, bins=20, alpha=0.6, color=BLUE, label='现行 e=0.90/κ=0.76')
    ax.hist(b, bins=20, alpha=0.6, color=GREEN,
            label='重标定 e=%.3f/κ=%.3f' % (m['e_med'], m['kappa_med']))
    ax.axvline(np.median(a), color=BLUE, ls='--', lw=0.9)
    ax.axvline(np.median(b), color=GREEN, ls='--', lw=0.9)
    # 中位数字挂轴顶外侧、与各自虚线同色对位, 不占柱体与图例区
    tr = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
    ax.text(np.median(a), 1.02, '%.1f' % np.median(a), transform=tr,
            color=BLUE, ha='center', va='bottom', fontsize=6.8)
    ax.text(np.median(b), 1.02, '%.1f' % np.median(b), transform=tr,
            color=GREEN, ha='center', va='bottom', fontsize=6.8)
    ax.set_xlabel('弹跳后 0.25 s 轨迹误差 (mm)')
    ax.set_ylabel('发球数')
    figstyle.legend(ax, fontsize=6.2, loc='upper right')
    figstyle.panel(ax, 'a')
    ax = axes[1]
    ax.axis('off')
    rows = [['参数', '现行值', '标定值', 'n'],
            ['台面恢复 e', '0.90', '%.3f' % m['e_med'], str(len(m['e_all']))],
            ['切向保留 κ', '0.76', '%.3f' % m['kappa_med'], str(len(m['kappa_all']))],
            ['e p5–p95', '—', '%.3f–%.3f' % (np.percentile(m['e_all'], 5),
                                             np.percentile(m['e_all'], 95)), ''],
            ['κ p5–p95', '—', '%.3f–%.3f' % (np.percentile(m['kappa_all'], 5),
                                              np.percentile(m['kappa_all'], 95)), '']]
    tb = ax.table(cellText=rows, loc='upper center', cellLoc='center',
                  colWidths=[0.36, 0.18, 0.32, 0.10],
                  bbox=[0.02, 0.30, 0.94, 0.62])
    tb.auto_set_font_size(False)
    tb.set_fontsize(7)
    tb.scale(1.0, 1.4)
    figstyle.panel(ax, 'b')
    save(fig, 'fig_8-1_recalib',
         caption='弹跳参数数据驱动重标定: (a) 重标定前后弹跳后轨迹误差分布(中位 %.1f→%.1f mm, '
                 '约降三成); (b) 逐发触台速度对拟合的标定值与分布'
                 % (np.median(a), np.median(b)))


def fig82():
    """图 8-2 噪声传播: σ_p 与 σ_v 两子图, 均值带 95 分位。"""
    m = load('recalib.npz')
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.3))
    for ax, xvec, mean, p95, xlab, tag in (
            (axes[0], m['sigma_p'] * 1000, m['err_p_mean'] * 1000, m['err_p_p95'] * 1000,
             '位置噪声标准差 (mm)', 'a'),
            (axes[1], m['sigma_v'] * 1000, m['err_v_mean'] * 1000, m['err_v_p95'] * 1000,
             '速度噪声标准差 (mm/s)', 'b')):
        ax.plot(xvec, mean, 'o-', color=BLUE, ms=3, lw=1.1, label='均值')
        ax.plot(xvec, p95, 's--', color=RED, ms=3, lw=1.0, label='95 分位')
        ax.set_xlabel(xlab)
        ax.set_ylabel('落点误差 (mm)')
        figstyle.legend(ax, fontsize=7, loc='upper left')
        figstyle.panel(ax, tag)
    save(fig, 'fig_8-2_noise',
         caption='观测噪声对落点误差的传播(200 发 × 5 噪声实现): (a) 位置噪声 5 mm 内基本淹没在'
                 '方案间偏差下界下, 10 mm 抬升 38%%; (b) 速度噪声 0.05 m/s 即翻倍, 速度分量为精度敏感端')


def main():
    fig41()
    fig_bounce_scene()
    fig42()
    fig43()
    fig51()
    fig52()
    fig53()
    fig61()
    fig71()
    fig81()
    fig82()
    dump_captions()


if __name__ == '__main__':
    main()
