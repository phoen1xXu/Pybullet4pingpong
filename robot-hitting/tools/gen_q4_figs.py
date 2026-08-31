"""报告五 Q5 插图生成: 图 5-1..5-10 + 图 5-3 复用。

数据: data/q5/*.npz(q5_exp_* 输出); 输出: docs/q5_figs/ 下双格式:
  *.png(200dpi, markdown 预览用) + *.tikz(UTF-8, LaTeX 矢量嵌入, caption 见 fig_captions.md)。
图 5-3 出射角偏折 = 复用报告三 图 4-4(不重画, 复制带引用)。
tikz 管线依赖 tools/tikz_compat.py 兼容层(mpl 3.11 × tikzplotlib 0.10.1)。
"""
import os
import re
import shutil

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import tikz_compat  # noqa: F401  必须先于 tikzplotlib import
import tikzplotlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data', 'q5')
OUT = os.path.join(ROOT, 'docs', 'q5_figs')
os.makedirs(OUT, exist_ok=True)

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 200

BLUE, ORANGE, GREEN, RED = '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'

CAPTIONS = {}


def load(name):
    return np.load(os.path.join(DATA, name), allow_pickle=True)


def _clean_tikz(path):
    """修 tikzplotlib 0.10.1 输出 bug:
    1. log 轴生成 pgfplots 不存在的 minor xticklabels/yticklabels 键 -> 整键删除,
       删除多行值时须吞掉值尾换行, 否则与前一行拼出空行(触发 Runaway);
    2. axis 选项区内的空行 -> 删除(pgfplots 不接受, 触发 Paragraph ended)。
    注: 初版还有"ticklabel 列表内裸逗号空条目删除", 实测该正则危害大于收益, 已移除。
    """
    with open(path, encoding='utf-8') as fh:
        t = fh.read()

    def drop_axis_blank(t):
        """axis/groupplot 选项区(第一个 [..] 平衡括号)内空行触发 Runaway, 删除。"""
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
            # 吞掉删除边界的分隔符与换行, 防止与前一行拼出空行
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


def save(fig, name, caption=None):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name + '.png'), bbox_inches='tight')
    w, h = fig.get_size_inches()
    tikzplotlib.save(os.path.join(OUT, name + '.tikz'),
                     axis_width=r'\textwidth',
                     axis_height=r'%.3f\textwidth' % (h / w),
                     encoding='utf-8')
    _clean_tikz(os.path.join(OUT, name + '.tikz'))
    if caption is not None:
        CAPTIONS[name] = caption
    plt.close(fig)
    print('saved', name)


def fig51():
    """图 5-1 有无风阻轨迹对(侧视) + 弹道反解落点偏移分布。"""
    m = load('fidelity.npz')
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    ax = axes[0]
    ax.plot(m['traj_off'][:, 1], m['traj_off'][:, 2], color=ORANGE, lw=1.6,
            label='无风阻(弹道反解基准)')
    ax.plot(m['traj_on'][:, 1], m['traj_on'][:, 2], color=BLUE, lw=1.6, label='含风阻(β=0.134/m)')
    ax.axhline(0.76, color='k', lw=0.8)
    ax.axvline(0, color='gray', ls='--', lw=0.8)
    l_on, l_off = m['land_on'], m['land_off']
    ax.plot([l_on[1]], [0.78], 'o', color=BLUE, ms=5)
    ax.plot([l_off[1]], [0.78], 'o', color=ORANGE, ms=5)
    dx = l_off[1] - l_on[1]
    ax.annotate('', xy=(l_on[1], 0.80), xytext=(l_off[1], 0.84),
                arrowprops=dict(arrowstyle='->', color=RED, lw=1.2))
    ax.text((l_on[1] + l_off[1]) / 2, 0.88, '风阻致落点偏移 %.1f cm' % (abs(dx) * 100),
            ha='center', fontsize=9, color=RED)
    ax.set_xlabel('y (m)'); ax.set_ylabel('z (m)')
    ax.set_xlim(1.6, -1.0)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax2 = axes[1]
    off = m['off'] * 1000
    ax2.hist(off, bins=18, color=BLUE, alpha=0.75)
    ax2.axvline(np.median(off), color=RED, ls='--', lw=1.2)
    ax2.text(np.median(off) + 4, ax2.get_ylim()[1] * 0.9,
             '中位 %.0f mm' % np.median(off), fontsize=9, color=RED)
    ax2.set_xlabel('反解目标落点与实际落点偏差 (mm)')
    ax2.set_ylabel('发球数')
    ax2.grid(alpha=0.3)
    save(fig, 'fig_5-1_aero_pair',
         caption='有无风阻弹道反解回台对比与风阻致落点偏移分布(同一初速 y=%.3f m/s)'
                 % m['serve_vel'][1])


def fig52():
    """图 5-2 多弹跳能量衰减: 峰值高度对飞行序号 + 理论衰减线两条 + 反测 e 子图。"""
    m = load('fidelity.npz')
    peaks, n = m['peaks'], len(m['peaks'])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax = axes[0]
    x = np.arange(n)
    ax.plot(x, peaks, 'o-', color=BLUE, lw=1.4, ms=4, label='仿真连弹峰值高度')
    ax.plot(x[1:], m['line_meas'], '--', color=GREEN, lw=1.4,
            label='理论衰减线 e=%.3f(报告三落高法实测)' % m['e_ref_meas'])
    ax.plot(x[1:], m['line_pred'], ':', color=RED, lw=1.4,
            label='理论衰减线 e=%.2f(预测器现行)' % m['e_ref_pred'])
    ax.axhline(0.78, color='gray', lw=0.6, ls='--')
    ax.set_xlabel('飞行序号(0=下落段)')
    ax.set_ylabel('飞行峰值高度 (m)')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = axes[1]
    er = m['e_ratio']
    ax.plot(x[1:], er, 's-', color=ORANGE, ms=4, lw=1.2)
    ax.axhline(m['e_ref_meas'], color=GREEN, ls='--', lw=1.2,
               label='落高法 e=%.3f' % m['e_ref_meas'])
    ax.set_xlabel('弹跳序号')
    ax.set_ylabel('反测 e = √(h$_{n+1}$/h$_n$)')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    save(fig, 'fig_5-2_decay',
         caption='竖直落球连弹(起点高 1.2 m)峰值高度衰减与理论衰减线对比; 右图由峰值序列反测'
                 '恢复系数(中位 %.3f)' % np.median(er))


def fig53():
    """图 5-3 出射角偏折 = 复用报告三 图 4-4(不重画)。"""
    src = os.path.join(ROOT, 'docs', 'q3_figs', 'fig_4-4_oblique.png')
    dst = os.path.join(OUT, 'fig_5-3_oblique.png')
    if os.path.exists(src) and not os.path.exists(dst):
        shutil.copy2(src, dst)
    print('copied', dst)


def fig54():
    """图 5-4 收敛阶双对数图: euler/mid/rk4 误差对步长。"""
    m = load('integrators.npz')
    dt = m['dt_set']
    methods = [('Euler', m['order3d'][0], 1, BLUE), ('中点 RK2', m['order3d'][1], 2, ORANGE),
               ('RK4(现行)', m['order3d'][2], 4, GREEN)]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for nm, err, ref_ord, col in methods:
        ax.loglog(1 / dt, err, 'o-', color=col, lw=1.4, ms=5, label=nm)
        sl = np.polyfit(np.log10(1 / dt), np.log10(err), 1)[0]
        ax.text(1 / dt[2], err[2] * 1.6, '实测阶 %.2f' % sl, fontsize=9, color=col)
    ax.set_xlabel('积分步长 dt 的倒数 (1/s)')
    ax.set_ylabel('0.5 s 飞行端点位置误差 (m)')
    ax.legend(fontsize=8)
    ax.grid(True, which='both', alpha=0.3)
    save(fig, 'fig_5-4_order',
         caption='三种积分器收敛阶双对数图(RK4@dt=1e-4 为参考, 实测阶见曲线标注)')


def fig55():
    """图 5-5 改进前后: 首落点误差(不变地板)与弹跳后窗轨迹误差(收益)。"""
    m = load('integrators.npz')

    def bars(ax, keys):
        names = ['现行', '改进A', '改进A+B']
        med, p95 = [], []
        for k in keys:
            s = __import__('numpy').asarray(m[k], float)
            s = s[~np.isnan(s)]
            med.append(np.median(s) * 1000)
            p95.append(np.percentile(s, 95) * 1000)
        xpos = np.arange(3)
        ax.bar(xpos, med, 0.52, color=[BLUE, ORANGE, GREEN])
        for i, (me, p9) in enumerate(zip(med, p95)):
            ax.errorbar(i, me, yerr=[[me * 0.01], [max(p9 - me, 0.1)]], ecolor='k',
                        elinewidth=1.0, capsize=3, fmt='none')
            ax.text(i, me + (p9 - me) * 0.75, '%.0f' % p9, ha='center', fontsize=8,
                    color='k')
        ax.set_xticks(xpos)
        ax.set_xticklabels(names)
        ax.set_ylabel('误差中位数 (mm)')
        ax.grid(alpha=0.3)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1))
    bars(axes[0], ['land_cur_dt240', 'land_impA_dt240', 'land_impAB_dt240'])
    bars(axes[1], ['bw_cur_dt240', 'bw_impA_dt240', 'bw_impAB_dt240'])
    save(fig, 'fig_5-5_improve',
         caption='积分器改进前后误差对比(柱为中位数, 标注为 95 分位): 左图首落点误差与弹跳律无关'
                 '(即模型失配地板), 右图为弹跳后 0.25 s 轨迹误差(dt=1/240, 改进作用段)')


def fig56():
    """图 5-6 耗时-误差性价比: 每积分器一条步长扫描轨迹 + rkf45 容差档。"""
    m = load('integrators.npz')
    names = m['timing_method']
    sets = m['timing_set']
    sec, err = m['timing_sec'], m['timing_err'] * 1000
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for meth, col in (('euler', BLUE), ('mid', ORANGE), ('rk4', GREEN)):
        sel = np.where(names == meth)[0]
        ax.plot(sec[sel], err[sel], 'o-', color=col, ms=4, lw=1.3, label=meth)
        for i in sel:
            ax.annotate('dt=%.4g' % sets[i], (sec[i], err[i]), fontsize=7,
                        textcoords='offset points', xytext=(3, 3))
    sel = np.where(names == 'rkf45')[0]
    ax.plot(sec[sel], err[sel], 's--', color=RED, ms=6, lw=1.2, label='RKF45(自适应)')
    for i in sel:
        ax.annotate('tol=%.0e' % sets[i], (sec[i], err[i]), fontsize=7,
                    textcoords='offset points', xytext=(3, -10))
    ax.set_xlabel('400 发总耗时 (s)')
    ax.set_ylabel('落点误差中位数 (mm)')
    ax.set_xscale('log')
    ax.axhline(np.median(m['bw_cur_dt240']) * 1000 if 'bw_cur_dt240' in m.files else 14,
               color='gray', ls='--', lw=0.8)
    ax.text(1.2, 13.5, '模型失配地板≈14 mm', fontsize=8, color='gray')
    ax.legend(fontsize=8)
    ax.grid(True, which='both', alpha=0.3)
    save(fig, 'fig_5-6_cost',
         caption='积分器耗时-误差性价比(对数轴): 每积分器一条步长扫描轨迹 + RKF45 自适应容差档'
                 '(标注 dt/tol 值; 灰色虚线为模型失配地板)')


def fig57():
    """图 5-7 敏感性响应曲线: 2×2 子图(β 首落点口径, e/κ 第二落点口径, Magnus 旋度口径)。"""
    m = load('sensitivity.npz')
    lev = m['levels'] * 100
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 7.2))
    pairs = [(axes[0, 0], lev, m['dl_beta'] * 1000, 'β(风阻, C_D)-首落点口径', 'S=%.2f' % m['S_beta']),
             (axes[0, 1], lev, m['dl2_e'] * 1000, '台面恢复系数 e-第二落点口径', 'S=%.2f' % m['S_e']),
             (axes[1, 0], lev, m['dl2_kappa'] * 1000, '切向保留系数 κ-第二落点口径', 'S=%.2f' % m['S_kappa'])]
    for ax, lv, yy, title, sstr in pairs:
        ax.plot(lv, yy, 'o-', color=BLUE, ms=4, lw=1.4)
        ax.set_xlabel('参数扰动 (%)'); ax.set_ylabel('落点偏移中位数 (mm)')
        ax.grid(alpha=0.3)
    ax = axes[1, 1]
    lv_m = np.concatenate([m['levels'], m['mag_extra']]) * 100
    ax.plot(lv_m, m['dl_mag_spin'] * 1000, 'o-', color=RED, ms=4, lw=1.4)
    ax.set_xlabel('Magnus 系数扰动 (%)')
    ax.set_ylabel('落点偏移中位数 (mm)')
    ax.grid(alpha=0.3)
    save(fig, 'fig_5-7_sensitivity',
         caption=('参数敏感性响应曲线(±20%% 扰动扫档, 中位数): β(风阻 C_D)-首落点口径 S=%.2f; '
                  '台面恢复系数 e-第二落点口径 S=%.2f; 切向保留系数 κ-第二落点口径 S=%.2f; '
                  'Magnus(ω_x=±50 rad/s 旋度口径) S=%.2f, 无旋口径响应恒为零'
                  % (m['S_beta'], m['S_e'], m['S_kappa'], m['S_magnus'])))


def fig58():
    """图 5-8 模型×数值误差矩阵热图。"""
    m = load('pred_matrix.npz')
    mat = m['matrix_land_med'] * 1000
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    im = ax.imshow(mat, cmap='YlOrRd_r', aspect='auto')
    ax.set_xticks(range(3))
    ax.set_xticklabels(['欧拉', '显式中点', 'RK4(现行)'])
    ax.set_yticks(range(3))
    ax.set_yticklabels(['抛物线(无阻力)', '仅风阻', '风阻+Magnus'])
    for i in range(3):
        for j in range(3):
            ax.text(j, i, '%.0f' % mat[i, j], ha='center', va='center', fontsize=10,
                    color='k' if mat[i, j] > 60 else 'white')
    fig.colorbar(im, ax=ax, label='mm')
    save(fig, 'fig_5-8_matrix',
         caption='模型×数值误差矩阵热图: 落点误差中位数(mm), 400 发 @dt=1/240; '
                 '闭式解基线(一维分离) %.0f mm' % (np.nanmedian(m['cf_base_land']) * 1000))


def fig59():
    """图 5-9 重标定前后弹跳窗误差直方图两列对叠 + 标定值文字表。"""
    m = load('recalib.npz')
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3),
                             gridspec_kw={'width_ratios': [3, 2]})
    ax = axes[0]
    a, b = m['bounce_err_before'] * 1000, m['bounce_err_after'] * 1000
    ax.hist(a, bins=20, alpha=0.6, color=BLUE, label='现行 e=0.90/κ=0.76')
    ax.hist(b, bins=20, alpha=0.6, color=GREEN, label='重标定 e=%.3f/κ=%.3f'
            % (m['e_med'], m['kappa_med']))
    ax.axvline(np.median(a), color=BLUE, ls='--', lw=1.0)
    ax.axvline(np.median(b), color=GREEN, ls='--', lw=1.0)
    ax.text(0.97, 0.9, '中位 %.1f → %.1f mm' % (np.median(a), np.median(b)),
            transform=ax.transAxes, ha='right', fontsize=9)
    ax.set_xlabel('弹跳后 0.25 s 轨迹误差 (mm)')
    ax.set_ylabel('发球数')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = axes[1]
    ax.axis('off')
    rows = [['参数', '现行值', '数据驱动标定', 'n'],
            ['台面恢复 e', '0.90', '%.3f' % m['e_med'], str(len(m['e_all']))],
            ['切向保留 κ', '0.76', '%.3f' % m['kappa_med'], str(len(m['kappa_all']))],
            ['e 分布 p5-p95', '—', '%.3f-%.3f' % (np.percentile(m['e_all'], 5),
                                                np.percentile(m['e_all'], 95)), ''],
            ['κ 分布 p5-p95', '—', '%.3f-%.3f' % (np.percentile(m['kappa_all'], 5),
                                                 np.percentile(m['kappa_all'], 95)), '']]
    tb = ax.table(cellText=rows, loc='center', cellLoc='center')
    tb.auto_set_font_size(False)
    tb.set_fontsize(9)
    tb.scale(1.0, 1.5)
    save(fig, 'fig_5-9_recalib',
         caption='重标定前后弹跳窗误差直方图对比(现行 e=0.90/κ=0.76 对数据驱动标定 '
                 'e=%.3f/κ=%.3f, 中位误差见标注); 右表为逐发触台速度拟合标定值及分布'
                 % (m['e_med'], m['kappa_med']))


def fig510():
    """图 5-10 噪声传播: σ_p 与 σ_v 两子图, 均值带 95 分位。"""
    m = load('recalib.npz')
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2))
    for ax, xvec, mean, p95, xlab, title in (
            (axes[0], m['sigma_p'] * 1000, m['err_p_mean'] * 1000, m['err_p_p95'] * 1000,
             '位置噪声 $\\sigma_p$ (mm)', '位置观测噪声'),
            (axes[1], m['sigma_v'] * 1000, m['err_v_mean'] * 1000, m['err_v_p95'] * 1000,
             '速度噪声 $\\sigma_v$ (mm/s)', '速度观测噪声')):
        ax.plot(xvec, mean, 'o-', color=BLUE, ms=4, lw=1.4, label='均值')
        ax.plot(xvec, p95, 's--', color=RED, ms=4, lw=1.1, label='95 分位')
        ax.set_xlabel(xlab)
        ax.set_ylabel('落点误差 (mm)')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    save(fig, 'fig_5-10_noise',
         caption='观测噪声对落点误差的传播(200 发 × 5 噪声实现): 左图位置噪声 $\\sigma_p$, '
                 '右图速度噪声 $\\sigma_v$; 曲线为均值与 95 分位')


def dump_captions():
    if not CAPTIONS:
        return
    path = os.path.join(OUT, 'fig_captions.md')
    md = ['# Q5 图注建议(从图内标题迁移, 供报告 LaTeX caption 直接引用)\n', '']
    for name in sorted(CAPTIONS):
        md.append('- `%s.tikz`: %s' % (name, CAPTIONS[name].replace('%', '\\%')))
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(md))
    print('captions ->', path)


def main():
    fig51()
    fig52()
    fig53()
    fig54()
    fig55()
    fig56()
    fig57()
    fig58()
    fig59()
    fig510()
    dump_captions()


if __name__ == '__main__':
    main()