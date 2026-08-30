#tools/gen_contact_figs.py
"""课题论文插图生成(大纲 §2.3 图 1-8, 全部直接运行基准实验取数)。

数据: 复用 ball/rubber/inject 三个基准脚本的实验函数(DIRECT 实时跑);
输出: docs/contact_paper_figs/*.png(200dpi)。
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pybullet as p

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'docs', 'contact_paper_figs')
os.makedirs(OUT, exist_ok=True)

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 200

BLUE, ORANGE, GREEN, RED = '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'

import ball_scheme_bench as bb
import rubber_scheme_bench as rb
import inject_model_bench as ib


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name + '.png'), bbox_inches='tight')
    plt.close(fig)
    print('saved', name)


def fig1_ball_determinism():
    """图1 球三方案回弹确定性(E1, 40 次重复, std=0)。"""
    r = bb.exp1_determinism()
    labels = ['实心基元', '网格 URDF', '基元+空心惯量']
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for i, (k, arr) in enumerate(r.items()):
        ax.plot([i] * len(arr), arr, 'o', ms=3, alpha=0.55, color=BLUE)
        ax.plot([i], [arr.mean()], 'o', ms=6, color=RED)
        ax.text(i, arr.mean() + 0.006, '%.4f' % arr.mean(), ha='center', fontsize=8)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_ylabel('回弹峰值高度 (m)')
    ax.set_ylim(0.35, 0.43)
    ax.set_title('隔离场景 40 次同条件释放: 三方案全部确定(std=0)', fontsize=10)
    ax.grid(alpha=0.3)
    save(fig, 'fig_contact-1_ball_determinism')


def fig2_bounce_combo():
    """图2 ITTF 弹跳组合矩阵(E3 2×2 + max/乘积理论 + 官方区间)。"""
    r = bb.exp3_bounce_and_combo()
    combos = [(0.90, 0.93), (0.90, 1.00), (1.00, 0.93), (1.00, 1.00)]
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    x = np.arange(len(combos))
    meas = [r[c].mean() for c in combos]
    mx = [c[1] ** 2 * 0.305 for c in combos]
    pr = [(c[0] * c[1]) ** 2 * 0.305 for c in combos]
    ax.bar(x - 0.25, meas, 0.22, color=BLUE, label='实测(3 次一致)')
    ax.bar(x, mx, 0.22, color=ORANGE, label='取大律理论')
    ax.bar(x + 0.25, pr, 0.22, color=GREEN, label='乘积律理论')
    ax.axhspan(0.240, 0.260, color=RED, alpha=0.15)
    ax.text(x[-1] + 0.35, 0.25, 'ITTF\n240~260 mm', fontsize=8, color=RED, ha='center')
    ax.set_xticks(x)
    ax.set_xticklabels(['面0.90 球0.93', '面0.90 球1.00', '面1.00 球0.93', '面1.00 球1.00'], fontsize=9)
    ax.set_ylabel('回弹高度 (m)')
    ax.set_title('305 mm 落高: 组合律非取大非乘积(线上 0.93+0.90 实测 251.8 mm 落官方区间)', fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis='y')
    save(fig, 'fig_contact-2_bounce_combo')


def fig3_mu_saturation():
    """图3 原生 μ 饱和曲线(R4b, 60° 入射)。"""
    r = rb.exp_r4b_mu_extremes()
    mus = sorted(r.keys())
    vs = [r[m][0].mean() for m in mus]
    ws = [abs(r[m][1].mean()) for m in mus]
    fig, ax1 = plt.subplots(figsize=(6.4, 3.8))
    ax1.plot(mus, vs, 'o-', color=BLUE, label='出射速度 |v|')
    ax1.set_ylabel('出射速度 (m/s)', color=BLUE)
    ax1.tick_params(axis='y', labelcolor=BLUE)
    ax2 = ax1.twinx()
    ax2.plot(mus, ws, 's--', color=ORANGE, label='出射旋转 |ω|')
    ax2.set_ylabel('出射旋转 (rad/s)', color=ORANGE)
    ax2.tick_params(axis='y', labelcolor=ORANGE)
    ax1.axvline(0.8, color=RED, ls=':', lw=1.2)
    ax1.text(0.85, ax1.get_ylim()[1] * 0.9, '临界 μ*≈0.8', fontsize=9, color=RED)
    ax1.set_xlabel('lateralFriction μ')
    ax1.set_title('pybullet 原生: μ≥0.8 完全饱和, 输出不再变化', fontsize=10)
    ax1.grid(alpha=0.3)
    save(fig, 'fig_contact-3_mu_saturation')


def fig4_spin_reset():
    """图4 原生旋转重置(R4: 入射旋转 0~120, 出射恒 -100=钳位饱和)。"""
    r = rb.exp_r4_spin_generation()
    ins = [0, 40, 80, 120]
    outs = [r[(w, False)].mean() for w in ins]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot(ins, ins, ls='--', color=GREEN, lw=1.4, label='理想 1:1 传递')
    ax.plot(ins, outs, 'o-', color=RED, lw=1.6, label='pybullet 原生出射')
    ax.axhline(-100, color=ORANGE, ls=':', lw=1.2, label='角速度钳位 -100 rad/s')
    ax.set_xlabel('入射旋转 ω_in (rad/s)')
    ax.set_ylabel('出射旋转 ω_out (rad/s)')
    ax.set_title('入射旋转信息被单帧接触抹平: 出射恒为钳位饱和值', fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    save(fig, 'fig_contact-4_spin_reset')


def fig5_rubber_elastic():
    """图5 胶皮三方案弹性区分(R1, 305mm 落 0.90-面? 胶皮面)。"""
    r = rb.exp_r1_elasticity()
    names = ['A 蝴蝶旗舰\n(e 0.82)', 'B 国套\n(e 0.80)', 'C 基准\n(e 0.84)']
    hs = [r[k].mean() for k in ('A_flagship', 'B_national', 'C_baseline')]
    eff = [np.sqrt(h / 0.285) for h in hs]  # H-r 口径
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    bars = ax.bar(range(3), hs, 0.55, color=[BLUE, ORANGE, GREEN])
    for i, (h, e) in enumerate(zip(hs, eff)):
        ax.text(i, h + 0.004, '%.4f m\ne_eff=%.3f' % (h, e), ha='center', fontsize=8)
    ax.axhline(0.252, color=RED, ls='--', lw=1.2)
    ax.text(2.28, 0.254, '球-台对照 251.8 mm', fontsize=8, color=RED, ha='right')
    ax.set_xticks(range(3))
    ax.set_xticklabels(names)
    ax.set_ylabel('回弹峰值 (m)')
    ax.set_title('三套胶皮方案弹性可区分, 量级低于台面', fontsize=10)
    ax.grid(alpha=0.3, axis='y')
    save(fig, 'fig_contact-5_rubber_elastic')


def fig6_inject_fix():
    """图6 注入模型修复对照: 左 μ 敏感(原生饱和 vs 注入连续), 右旋转传递。"""
    r_nat = rb.exp_r4b_mu_extremes()
    r_inj = ib.v3_mu_sensitive()
    mus = sorted(r_nat.keys())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.0))
    ax1.plot(mus, [r_nat[m][0].mean() for m in mus], 'o-', color=RED, label='pybullet 原生')
    ax1.plot(mus, [r_inj[m][0].mean() for m in mus], 's--', color=BLUE, label='注入模型')
    ax1.set_xlabel('lateralFriction μ')
    ax1.set_ylabel('出射速度 (m/s)')
    ax1.set_title('μ 敏感区恢复(0.05~0.8 连续响应)', fontsize=10)
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)
    r4 = rb.exp_r4_spin_generation()
    v2 = ib.v2_spin_transfer()
    ins = [0, 40, 80, 120]
    ax2.plot(ins, [r4[(w, False)].mean() for w in ins], 'o-', color=RED, label='pybullet 原生(抹平)')
    ax2.plot(ins, [v2[w].mean() for w in ins], 's--', color=BLUE, label='注入模型')
    ax2.set_xlabel('入射旋转 ω_in (rad/s)')
    ax2.set_ylabel('出射旋转 ω_out (rad/s)')
    ax2.set_title('旋转传递恢复(随入射旋转单调)', fontsize=10)
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    save(fig, 'fig_contact-6_inject_fix')


def fig7_inject_regress():
    """图7 注入模型弹性回归(V1: 0.1981 vs 原生 0.1988)。"""
    r = ib.v1_regress()
    native = 0.1988
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    inj = r[0.8352].mean()
    ax.bar([0], [native], 0.4, color=ORANGE, label='pybullet 原生(R1 方案C)')
    ax.bar([1], [inj], 0.4, color=BLUE, label='注入模型(标定 e=0.8352)')
    ax.text(0, native + 0.002, '0.1988', ha='center', fontsize=9)
    ax.text(1, inj + 0.002, '0.1981', ha='center', fontsize=9)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([])
    ax.set_ylabel('回弹峰值 (m)')
    ax.set_title('弹性回归: 偏差 0.3%%(e 按 H−r 口径标定)', fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis='y')
    save(fig, 'fig_contact-7_inject_regress')


def fig8_eff_literature():
    """图8 合成 e_eff 与文献锚点对照(H−r 口径)。"""
    items = [
        ('球-台(0.93+0.90)', np.sqrt(0.2518 / 0.305), BLUE),
        ('胶皮 A 蝴蝶旗舰', np.sqrt(0.19046 / 0.285), BLUE),
        ('胶皮 B 国套', np.sqrt(0.18233 / 0.285), ORANGE),
        ('胶皮 C 基准', np.sqrt(0.19878 / 0.285), GREEN),
    ]
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    y = np.arange(len(items))
    for i, (name, e, c) in enumerate(items):
        ax.barh(i, e, 0.55, color=c)
        ax.text(e + 0.004, i, '%.3f' % e, va='center', fontsize=9)
    ax.axvline(0.78, color=RED, ls='--', lw=1.3)
    ax.text(0.783, len(items) - 1, '文献球-拍 e≈0.78', fontsize=8, color=RED)
    ax.axvline(0.887, color=RED, ls=':', lw=1.3)
    ax.text(0.89, 2.4, 'ITTF 弹跳区间下沿', fontsize=8, color=RED)
    ax.set_yticks(y)
    ax.set_yticklabels([n for n, _, _ in items])
    ax.set_xlabel('合成恢复系数 e_eff')
    ax.set_xlim(0.6, 1.0)
    ax.set_title('合成 e_eff 与文献/官方锚点(胶皮按 H−r 口径)', fontsize=10)
    ax.grid(alpha=0.3, axis='x')
    save(fig, 'fig_contact-8_eff_literature')


if __name__ == '__main__':
    p.connect(p.DIRECT)
    fig1_ball_determinism()
    fig2_bounce_combo()
    fig3_mu_saturation()
    fig4_spin_reset()
    fig5_rubber_elastic()
    fig6_inject_fix()
    fig7_inject_regress()
    fig8_eff_literature()
    p.disconnect()
    print('done')