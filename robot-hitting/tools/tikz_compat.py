"""tikzplotlib 0.10.1 × 现代依赖栈兼容层。

背景: tikzplotlib 0.10.1(2024-02) 为 mpl~3.8 / numpy<2 / webcolors<24 编写,
本环境 mpl 3.11.1 + numpy 2.x + webcolors 24+ 已移除/改名其依赖的一批 API。
import 本模块即完成全部 shim(幂等), **必须先于 `import tikzplotlib`**。

坑清单(spike 2026-08-31 实测确认):
1.  backend_pgf.common_texification     mpl 3.9+ 移除        -> 复刻 mpl 3.8 原版回填
2.  webcolors.CSS3_HEX_TO_NAMES         webcolors 24+ 移除   -> 函数式 API 重建映射
3.  Legend.legendHandles  -> legend_handles (改名)
4.  Legend._ncol          -> _ncols          (改名)
5.  Line2D._us_dashSeq/_us_dashOffset -> _unscaled_dash_pattern(合并元组 (offset, seq))
6.  np.float_ / np.bool_(np.bool_ 2.0 已删)                  -> 模块级别名
7.  tikzplotlib.save 默认按 Windows 系统编码写文件(GBK)     -> 调用方必须传 encoding='utf-8'
8.  tikzplotlib.clean_figure(numpy2 下 _cleanfigure._remove_NaNs 崩) -> 不可用,
    用本模块 downsample() 替代(抽稀到固定点数, 目的同为控制 pgfplots 表格规模)。
"""
import numpy as _np

if not hasattr(_np, 'float_'):
    _np.float_ = _np.float64
if not hasattr(_np, 'bool_'):
    _np.bool_ = _np.bool

import matplotlib.backends.backend_pgf as _pgf


def _common_texification(text):
    """复刻 matplotlib<=3.8 backend_pgf.common_texification。"""
    text = text.replace(r'\mathdefault', r'\mathrm')
    text = text.replace(r'\boldsymbol', r'\bm')
    text = text.replace(r'\var', r'\mathit')
    text = text.replace(r'\text', r'\mathrm')
    text = text.replace(r'%', r'\%')
    text = text.replace(r'#', r'\#')
    text = text.replace(r'&', r'\&')
    return text


if not hasattr(_pgf, 'common_texification'):
    _pgf.common_texification = _common_texification

import webcolors as _wc

if not hasattr(_wc, 'CSS3_HEX_TO_NAMES'):
    _wc.CSS3_HEX_TO_NAMES = {
        _wc.normalize_hex(_wc.name_to_hex(n)): n for n in _wc.names()
    }

from matplotlib.legend import Legend

if not hasattr(Legend, 'legendHandles'):
    Legend.legendHandles = property(lambda self: self.legend_handles)
if not hasattr(Legend, '_ncol'):
    Legend._ncol = property(lambda self: self._ncols)

import matplotlib.lines as _ml

if not hasattr(_ml.Line2D, '_us_dashSeq'):
    _ml.Line2D._us_dashSeq = property(
        lambda self: self._unscaled_dash_pattern[1]
        if self._unscaled_dash_pattern is not None else None)
    _ml.Line2D._us_dashOffset = property(
        lambda self: self._unscaled_dash_pattern[0]
        if self._unscaled_dash_pattern is not None else 0.0)


def downsample(fig, max_pts=400):
    """对 fig 内曲线/散点降采样, 防内嵌 pgfplots 表格撑爆 TeX 内存。

    clean_figure 简化阈值保守(曲线重叠才删), 大数据图须主动抽稀到 max_pts 点/线。
    仅在 tikz 输出路径调用(png 已先行导出, 不受影响)。
    """
    for ax in fig.axes:
        for ln in ax.lines:
            xd, yd = ln.get_data()
            if len(xd) > max_pts:
                step = (len(xd) + max_pts - 1) // max_pts
                ln.set_data(xd[::step], yd[::step])
        for coll in ax.collections:
            if hasattr(coll, 'get_offsets'):
                offs = coll.get_offsets()
                if offs is not None and len(offs) > max_pts:
                    step = (len(offs) + max_pts - 1) // max_pts
                    coll.set_offsets(offs[::step])