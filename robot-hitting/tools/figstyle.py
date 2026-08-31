"""期刊级绘图风格模块(IEEE 双栏口径, 供 q2 系列图生成器共用)。

依据: IEEE 单栏 3.5 in / 双栏 7.16 in; Nature 图字号 5-7 pt(缩印后 7-9 pt 等效);
色盲安全用 Okabe-Ito 色板(Crameri 2020, Nat Commun); 去 top/right 脊线 + 浅网格。
用法:
    import figstyle
    figstyle.apply()                      # 全局 rcParams
    fig, ax = plt.subplots(figsize=figstyle.COL)  # 单栏尺寸
"""
import matplotlib.pyplot as plt

# IEEE 尺寸(英寸)
COL_W = 3.5
FULL_W = 7.16

# Okabe-Ito 色盲安全色板
OI = {
    'blue': '#0072B2', 'orange': '#E69F00', 'green': '#009E73',
    'red': '#D55E00', 'purple': '#CC79A7', 'sky': '#56B4E9',
    'yellow': '#F0E442', 'black': '#000000',
}
BLUE, ORANGE, GREEN, RED, PURPLE, SKY = (OI['blue'], OI['orange'], OI['green'],
                                         OI['red'], OI['purple'], OI['sky'])


def apply():
    """全局应用期刊风格 rcParams(字号按最终印刷尺寸设计, 不再缩放)。"""
    plt.rcParams.update({
        'font.size': 8,
        'axes.labelsize': 8,
        'axes.titlesize': 8.5,
        'xtick.labelsize': 7,
        'ytick.labelsize': 7,
        'legend.fontsize': 6.8,
        'pdf.fonttype': 42,  # TrueType 嵌入: PDF 图文字可选中, 无限缩放无锯齿
        'ps.fonttype': 42,
        'lines.linewidth': 1.3,
        'lines.markersize': 3.5,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.linewidth': 0.7,
        'xtick.major.width': 0.7,
        'ytick.major.width': 0.7,
        'axes.grid': True,
        'grid.alpha': 0.25,
        'grid.linewidth': 0.45,
        'legend.frameon': False,
        'axes.unicode_minus': False,
    })


def panel(ax, tag, dx=-0.28, dy=1.06):
    """面板标签 (a)/(b)/(c): 粗体, 置于轴左上角外侧(期刊惯例)。"""
    ax.text(dx, dy, '(%s)' % tag, transform=ax.transAxes,
            fontsize=9, fontweight='bold', va='bottom', ha='left')


def despine(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
