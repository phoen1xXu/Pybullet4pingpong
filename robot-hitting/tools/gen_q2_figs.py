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

import tikz_compat  # noqa: F401  必须先于 tikzplotlib import
import tikzplotlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data', 'q2')
OUT = os.path.join(ROOT, 'docs', 'q2_figs')
os.makedirs(OUT, exist_ok=True)

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 200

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
    md = ['# Q2 图注建议(从图内标题迁移, 供报告 LaTeX caption 直接引用)', '',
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
    """图 4-1 相位图序列: joint5 外环三档(Kp<Ku 收敛 / Kp≈Ku 近临界 / 整定后)。"""
    m = load('pos_phase.npz')
    ph = m['phase']
    tags = ['Kp=0.5Ku(收敛)', 'Kp≈Ku(近临界)', '整定后(快速收敛)']
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, data, t in zip(axes, ph, tags):
        ax.plot(data[:, 0], data[:, 1], lw=0.8, color='#1f77b4')
        ax.plot(0, 0, 'k+', ms=8)
        ax.set_xlabel('关节位置 q (rad)')
    axes[0].set_ylabel(r'关节速度 $\dot q$ (rad/s)')
    save(fig, 'fig_4-1_phase',
         caption='位置环外环整定相位图(joint5, 1ms 子步): %s' % '; '.join(tags))


def fig42():
    """图 4-2 静态平衡力矩 vs 关节位形。"""
    m = load('pos_torque.npz')
    sweep, tq = m['sweep'], m['torque']
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    colors = plt.cm.tab10(np.linspace(0, 1, 6))
    for i, j in enumerate(ARM):
        ax.plot(sweep[i] + m['init'][j], tq[i], lw=1.6, color=colors[i],
                label=f'{JT[j]} (τg(INIT)={m["tau_init"][j]:+.1f} N·m)')
    ax.axhline(0, color='k', lw=0.6)
    ax.set_xlabel('关节位置 q (rad)'); ax.set_ylabel(r'静态平衡力矩 $\tau_g$ (N·m)')
    ax.legend(fontsize=8, ncol=2); ax.grid(alpha=0.3)
    save(fig, 'fig_4-2_tau_g',
         caption='各关节静态平衡力矩随位形变化(其余关节锁定于初始位形; 图例括注为初始位形重力矩)')


def fig51():
    """图 5-1 阶跃响应对比(纯 PD vs PD+前馈), 代表关节 joint2/4/6。"""
    m = load('pos_step.npz')
    ser = m['series']
    met = m['metrics']
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, j in zip(axes, [2, 4, 6]):
        idx = {f'{JT[j]}|{c}': i for i, (n, _, c, _, _, _) in enumerate(met)}
        for cond, c, ls in (('ff-off', '#d62728', '--'), ('ff-on', '#1f77b4', '-')):
            s = ser[idx[f'{JT[j]}|{cond}']]
            ax.plot(s[:, 0], s[:, 1], color=c, ls=ls, lw=1.3,
                    label='纯 PD(无前馈)' if cond == 'ff-off' else 'PD+前馈')
        ax.axhline(m['init'][j] + 0.3, color='k', lw=0.7, ls=':')
        ax.set_xlabel('t (s)'); ax.grid(alpha=0.3)
    axes[0].set_ylabel('q (rad)'); axes[0].legend(fontsize=8)
    save(fig, 'fig_5-1_step',
         caption='臂关节阶跃响应(纯 PD vs PD+重力前馈; 两条曲线基本重合: 位置外环的吸收特性, '
                 '见正文; 子图标题含响应关节与外环 Kp)')


def fig52():
    """图 5-2 多关节正弦跟踪(目标 vs 实际, 分轴)。"""
    m = load('pos_sine.npz')
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.6))
    for ax, j in zip(axes.ravel(), ARM):
        ax.plot(m['t'], m['qd'][:, j], 'k:', lw=1.0, label='目标')
        ax.plot(m['t'], m['q'][:, j], lw=1.2, color='#1f77b4', label='实际')
        ax.set_xlabel('t (s)'); ax.grid(alpha=0.3)
        if j == 2:
            ax.legend(fontsize=7)
    axes[0, 0].set_ylabel('q (rad)'); axes[1, 0].set_ylabel('q (rad)')
    rms_txt = ', '.join('%s=%.3f' % (JT[j], np.sqrt(np.mean(
        (m['qd'][:, j] - m['q'][:, j])[240:] ** 2))) for j in ARM)
    save(fig, 'fig_5-2_sine',
         caption='多关节正弦轨迹跟踪(A=0.2 rad, T=2 s): 目标 vs 实际; 稳态 rms= ' + rms_txt)


def fig53():
    """图 5-3 零速下坠: 纯 vc 基线 vs 重力补偿伺服保持(j4–j7 相对位移)。"""
    md = load('vel_droop.npz')
    mh = load('vel_hold.npz')
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for j, c in zip([4, 5, 6, 7], plt.cm.tab10(np.linspace(0, 0.8, 4))):
        axes[0].plot(md['t'], md['q'][:, j] - md['init'][j], lw=1.4, color=c,
                     label=JT[j])
        axes[1].plot(mh['t'], mh['q'][:, j] - mh['init'][j], lw=1.4, color=c,
                     label=JT[j])
    for ax in axes:
        ax.set_xlabel('t (s)'); ax.grid(alpha=0.3)
    axes[0].set_ylabel('Δq (rad)'); axes[0].legend(fontsize=8)
    axes[0].set_xlim(0, 1); axes[1].set_xlim(0, 2)
    save(fig, 'fig_5-3_droop',
         caption='零目标保持对照: 纯 vc(马达比例\"钉住\", 0.8s 蠕变 ~2e-4 rad) vs '
                 '重力补偿伺服(0); 仓库 0.024–0.035 rad 记录属未驱动自由下坠态; '
                 '纵轴为相对初始位形位移 Δq')


def fig54():
    """图 5-4 变速跟踪(目标 vs 实际; 分段 0.7×/0.3× 限速)。"""
    m = load('vel_track.npz')
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    for ax, j in zip(axes, [3, 6]):
        ax.plot(m['t'], m['vt'][:, j], 'k:', lw=1.0, label='目标速度')
        ax.plot(m['t'], m['v'][:, j], lw=1.3, color='#1f77b4', label='实际速度')
        ax.set_xlabel('t (s)'); ax.set_ylabel(r'$\omega$ (rad/s)'); ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    save(fig, 'fig_5-4_vel_track',
         caption='速度指令跟踪(20Hz 决策, ±70%%/±30%% 限速档): joint3 限速 %.1f rad/s, '
                 'joint6 限速 %.1f rad/s' % (m['spec'][3], m['spec'][6]))


def fig55():
    """图 5-5 笛卡尔轨迹 3D 对比(直线 + 圆弧)。"""
    fig = plt.figure(figsize=(11, 4.4))
    for k, name in enumerate(['ik_line.npz', 'ik_arc.npz']):
        m = load(name)
        ax = fig.add_subplot(1, 2, k + 1, projection='3d')
        ax.plot(*m['pt'].T, 'k:', lw=1.4, label='期望路径')
        ax.plot(*m['p'].T, lw=1.6, color='#1f77b4', label='实际路径')
        ax.scatter(*m['p'][0], color='k', s=18, marker='s')
        ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)'); ax.set_zlabel('z (m)')
    save(fig, 'fig_5-5_ik3d',
         caption='逆解控制笛卡尔轨迹跟踪(期望 vs 实际): 左直线右圆弧; '
                 '3D 图为 PNG 位图嵌入(tikzplotlib 3D 转 2D 会丢 z 语义, 已禁用)',
         tikz=False)


def fig56():
    """图 5-6 逆解跟踪误差时程(XYZ + 边界退化阴影)。"""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, name in zip(axes, ['ik_line.npz', 'ik_arc.npz', 'ik_edge.npz']):
        m = load(name)
        e = m['p'] - m['pt']
        for i, c, lab in zip(range(3), ['#d62728', '#2ca02c', '#1f77b4'], ['x', 'y', 'z']):
            ax.plot(m['t'], e[:, i], lw=1.1, color=c, label=lab)
        if name == 'ik_edge.npz':
            em = np.linalg.norm(e, axis=1)
            over = np.where(em > 0.01)[0]
            if len(over):
                ax.axvspan(m['t'][over[0]], m['t'][over[-1]], color='#ffcccc',
                           alpha=0.6, label='误差>1cm 退化区')
        ax.set_xlabel('t (s)')
        ax.set_ylabel('误差 (m)'); ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    save(fig, 'fig_5-6_ik_err',
         caption='逆解跟踪误差时程(XYZ 分量): 直线/圆弧/可达域边界(+x 加长); '
                 '后者的色带为误差>1cm 退化区')


if __name__ == '__main__':
    for fn in (fig41, fig42, fig51, fig52, fig53, fig54, fig55, fig56):
        try:
            fn()
        except Exception as ex:
            print(f'  [skip {fn.__name__}] {ex}')
    dump_captions()
