"""期刊级绘图风格模块(IEEE 双栏口径, 供 q2 系列图生成器共用)。

依据: IEEE 单栏 3.5 in / 双栏 7.16 in; Nature 图字号 5-7 pt(缩印后 7-9 pt 等效);
色盲安全用 Okabe-Ito 色板(Crameri 2020, Nat Commun); 去 top/right 脊线 + 浅网格。
用法:
    import figstyle
    figstyle.apply()                      # 全局 rcParams
    fig, ax = plt.subplots(figsize=figstyle.COL)  # 单栏尺寸
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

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


def legend(ax, **kw):
    """白底图例: 图例叠在数据区时不透柱体/曲线(审计 F 类伪阳性处置, §2.2)。"""
    kw.setdefault('frameon', True)
    kw.setdefault('facecolor', 'white')
    kw.setdefault('framealpha', 0.92)
    kw.setdefault('edgecolor', '0.75')
    kw.setdefault('fancybox', False)
    return ax.legend(**kw)


# ---------------------------------------------------------------------------
# 架构图/流程图工具箱(顶刊风格, §2.9): 语义色注册表 + 盒 + 正交箭头
# ---------------------------------------------------------------------------

# 语义色注册表: role -> (描边/强调色, 填充淡底色)
TINT = {
    'blue': ('#0072B2', '#E4EEF6'), 'orange': ('#E69F00', '#FBEEDA'),
    'green': ('#009E73', '#E3F2ED'), 'red': ('#D55E00', '#F6E3D8'),
    'purple': ('#CC79A7', '#F5EAF0'), 'gray': ('#7F7F7F', '#F0F0F0'),
}


def box(ax, title, x, y, w, h, role='orange', detail=None,
        lw=1.2, fs_title=8, fs_detail=6.5):
    """圆角盒: 粗体标题 + 灰色细节行(文本层级)。坐标为轴数据坐标。"""
    ec, fc = TINT[role]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.012',
                                fc=fc, ec=ec, lw=lw))
    if detail:
        ax.text(x + w / 2, y + h * 0.70, title, ha='center', va='center',
                fontsize=fs_title, fontweight='bold', color='#1A1A1A')
        ax.text(x + w / 2, y + h * 0.30, detail, ha='center', va='center',
                fontsize=fs_detail, color='#555555', linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha='center', va='center',
                fontsize=fs_title, fontweight='bold', color='#1A1A1A')


def arrow(ax, p0, p1, color='#555555', ls='-', lw=1.1, label=None,
          fs=6.5, mut=11, lab_dy=0.12, lab_color=None):
    """直线箭头, 可带动词标签(标签置于线段中点上方)。"""
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=mut,
                                 color=color, lw=lw, linestyle=ls,
                                 shrinkA=1.5, shrinkB=1.5))
    if label:
        mx, my = (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2
        ax.text(mx, my + lab_dy, label, ha='center', va='bottom', fontsize=fs,
                color=lab_color or color)
