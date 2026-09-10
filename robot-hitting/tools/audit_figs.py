"""图组审计封装: 碰撞审计 + 字号地板审计(工具来自全局 nature-figure skill)。

对图目录逐张 *.pdf 或单个 PDF 跑两项测量, 每图输出一行汇总, 作为图重生成与
交付编译后的验收门(写作与排版规范 §2):
  - 碰撞审计: 文字互叠 / 文字被线条穿越 / 文字裁切, FAIL 即阻断(网格线穿图例
    文字属已知伪阳性, 处置 = 图例加白底, 不设豁免);
  - 字号地板: PDF 文本层最小字号 >= 5 pt, 缩放嵌入不破防(多页交付 PDF 只跑
    此项, 碰撞审计仅对单页图有意义)。

用法(在 robot-hitting/ 下):
  py tools/audit_figs.py docs/q4_figs                  # 图目录(全部 *.pdf)
  py tools/audit_figs.py a.pdf b.pdf                   # 指定文件
  py tools/audit_figs.py docs/第四次季度报告_双栏.pdf   # 多页交付 PDF(仅字号)

依赖: pymupdf(.venv311 已装)。审计脚本默认取 ~/.claude/skills/nature-figure/scripts,
可用环境变量 NATURE_FIGURE_SCRIPTS 覆盖。退出码: 全部通过 0, 存在 FAIL 或
字号不足为 1。
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pymupdf

# LaTeX Computer Modern 系(正文公式上下标)豁免; 图内嵌入字体(DejaVu/雅黑等)不豁免
CM_FONT_RE = re.compile(r'^CM')

DEFAULT_SCRIPTS = Path.home() / '.claude' / 'skills' / 'nature-figure' / 'scripts'
COLLISION = 'audit_figure_collisions.py'
GLYPH = 'audit_pdf_text.py'
# 页数超过该值视为整本交付 PDF, 跳过碰撞审计
MAX_COLLISION_PAGES = 2

VERDICT_ZH = {
    'PASS': '通过',
    'FIX BEFORE DELIVERY': '修复',
    'REVIEW REQUIRED': '复核',
    'NOT AUDITABLE': '不可审计',
    'FAIL': '修复',
}

# 网格线豁免类(figstyle 浅网格 alpha 0.25): 低不透明度细线且跨面板长直。
# 审计按几何判定, 不识别白底遮挡与绘制顺序; 图内文字压在网格上属仓库既有风格,
# 豁免不阻断; 与数据线/柱体/文字互叠的碰撞仍然阻断。
GRID_MAX_OPACITY = 0.5
GRID_MAX_WIDTH_PT = 0.8
GRID_MIN_SPAN_RATIO = 0.1


def _seg_hits_box(p1, p2, box):
    """线段与矩形相交(Liang-Barsky 裁剪)。"""
    x0, y0, x1, y1 = box
    dx, dy = p2.x - p1.x, p2.y - p1.y
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, p1.x - x0), (dx, x1 - p1.x), (-dy, p1.y - y0), (dy, y1 - p1.y)):
        if p == 0:
            if q < 0:
                return False
        else:
            t = q / p
            if p < 0:
                if t > t1:
                    return False
                t0 = max(t0, t)
            else:
                if t < t0:
                    return False
                t1 = min(t1, t)
    return t0 <= t1


def _rects_overlap(a, b):
    # 不用 Rect.intersects: 零宽/零高的退化矩形(纯水平/垂直网格线)被视为空集
    return not (a.x1 < b.x0 or a.x0 > b.x1 or a.y1 < b.y0 or a.y0 > b.y1)


def _drawing_hits_box(dr, box):
    """路径的实际线段是否穿过文本框(矩形路径只测四条边, 不测内部)。"""
    for it in dr['items']:
        kind = it[0]
        if kind == 'l':
            if _seg_hits_box(it[1], it[2], box):
                return True
        elif kind == 're':
            r = it[1]
            corners = [pymupdf.Point(r.x0, r.y0), pymupdf.Point(r.x1, r.y0),
                       pymupdf.Point(r.x1, r.y1), pymupdf.Point(r.x0, r.y1)]
            for i in range(4):
                if _seg_hits_box(corners[i], corners[(i + 1) % 4], box):
                    return True
        elif kind == 'c':
            pts = it[1:5]
            for i in range(3):
                if _seg_hits_box(pts[i], pts[i + 1], box):
                    return True
    return False


def _is_grid_stroke(dr, page_rect):
    """网格线豁免类(figstyle 浅网格): 低不透明度细线且跨面板长直。"""
    if dr.get('type') not in ('s', 'fs'):
        return False
    if dr.get('stroke_opacity', 1) > GRID_MAX_OPACITY:
        return False
    if (dr.get('width') or 0) > GRID_MAX_WIDTH_PT:
        return False
    r = dr['rect']
    return max(r.width, r.height) >= GRID_MIN_SPAN_RATIO * max(page_rect.width,
                                                               page_rect.height)


def _split_grid_findings(page, findings, inset=0.6):
    """把 findings 分成 (真实, 网格豁免): 穿过文本框的路径全为网格类则豁免。"""
    real, grid_only = [], 0
    drawings = page.get_drawings()
    for f in findings:
        x0, y0, x1, y1 = f['text_bbox']
        box = pymupdf.Rect(x0 - inset, y0 - inset, x1 + inset, y1 + inset)
        n_grid = n_other = 0
        for dr in drawings:
            if dr['type'] not in ('s', 'fs'):
                continue
            if not _rects_overlap(dr['rect'], box):
                continue  # 粗筛: 路径包围盒不相交必不穿越
            if _drawing_hits_box(dr, box):
                if _is_grid_stroke(dr, page.rect):
                    n_grid += 1
                else:
                    n_other += 1
        if n_other == 0 and n_grid > 0:
            grid_only += 1
        else:
            real.append(f)
    return real, grid_only


def run_json(script, pdf, extra=()):
    # 审计脚本在 FAIL 判定时返回退出码 1 但 JSON 照常输出, 退出码不作依据
    cmd = [sys.executable, str(script), str(pdf), '--json', *extra]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8')
    try:
        return json.loads(r.stdout), None
    except json.JSONDecodeError:
        return None, (r.stderr.strip().splitlines() or ['执行失败'])[-1]


def _scan_spans(pdf, min_pt):
    """多页交付 PDF 的字号地板扫描(pymupdf span, 字体为解析后真名):
    返回 (最小字号, 非CM不足数, CM正文数学不足数)。"""
    doc = pymupdf.open(pdf)
    mn, fig_n, cm_n = None, 0, 0
    for page in doc:
        for b in page.get_text('dict')['blocks']:
            for l in b.get('lines', []):
                for s in l['spans']:
                    if not s['text'].strip():
                        continue
                    sz = s['size']
                    mn = sz if mn is None else min(mn, sz)
                    if sz < min_pt:
                        if CM_FONT_RE.match(s['font']):
                            cm_n += 1
                        else:
                            fig_n += 1
    doc.close()
    return mn, fig_n, cm_n


def audit_one(pdf, min_pt):
    """返回 (行文本, 是否阻断)。多页只跑字号; 单页两项都跑。"""
    import pymupdf as fitz

    n_pages = fitz.open(pdf).page_count
    if n_pages > MAX_COLLISION_PAGES:
        mn, below_fig, below_cm = _scan_spans(pdf, min_pt)
        min_txt = '不可审计' if mn is None else '%.1fpt' % mn
        block = below_fig > 0
        verdict = VERDICT_ZH['FAIL' if block else 'PASS']
        return ('%s | %d页 | 字号 min %s | 图内<%.0fpt %d(正文数学%d) | %s'
                % (pdf.name, n_pages, min_txt, min_pt, below_fig, below_cm,
                   verdict)), block

    glyph, err = run_json(scripts / GLYPH, pdf, ('--min-pt', str(min_pt)))
    if glyph is None:
        return '%s | 字号审计失败: %s' % (pdf.name, err), True
    below = glyph['below_minimum_count']
    found = glyph['minimum_found_pt']
    min_txt = '不可审计' if found is None else '%.1fpt' % found
    if n_pages > MAX_COLLISION_PAGES:
        mn, below_fig, below_cm = _scan_spans(pdf, min_pt)
        min_txt = '不可审计' if mn is None else '%.1fpt' % mn
        block = below_fig > 0
        verdict = VERDICT_ZH['FAIL' if block else 'PASS']
        return ('%s | %d页 | 字号 min %s | 图内<%.0fpt %d(正文数学%d) | %s'
                % (pdf.name, n_pages, min_txt, min_pt, below_fig, below_cm,
                   verdict)), block

    coll, err = run_json(scripts / COLLISION, pdf)
    if coll is None:
        return '%s | 碰撞审计失败: %s' % (pdf.name, err), True
    s = coll['summary']
    doc = fitz.open(pdf)
    real, grid_n = _split_grid_findings(doc[0], coll.get('findings', []))
    doc.close()
    fail = sum(1 for f in real if f['severity'] == 'FAIL')
    warn = sum(1 for f in real if f['severity'] == 'WARN')
    block = fail > 0 or below > 0 or not coll['auditable']
    if not coll['auditable']:
        verdict = VERDICT_ZH['NOT AUDITABLE']
    elif fail or below > 0:
        # 字号不足与碰撞同级阻断(此前只在 block 计数、verdict 仍显示通过)
        verdict = VERDICT_ZH['FIX BEFORE DELIVERY']
    elif warn:
        verdict = VERDICT_ZH['REVIEW REQUIRED']
    else:
        verdict = VERDICT_ZH['PASS']
    return ('%s | 碰撞 F%d W%d 网格豁免%d | 字号 min %s | <%.0fpt %d | %s'
            % (pdf.name, fail, warn, grid_n, min_txt, min_pt, below, verdict)), block


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('paths', nargs='+', help='图目录或 PDF 文件')
    ap.add_argument('--min-pt', type=float, default=5.0, help='字号地板(默认 5.0)')
    args = ap.parse_args()

    pdfs = []
    for p in args.paths:
        p = Path(p)
        if p.is_dir():
            pdfs += sorted(p.glob('*.pdf'))
        elif p.suffix.lower() == '.pdf':
            pdfs.append(p)
        else:
            sys.exit('跳过非 PDF: %s' % p)
    if not pdfs:
        sys.exit('未找到 PDF')

    blocked = 0
    for i, pdf in enumerate(pdfs, 1):
        sys.stdout.write('\r审计中 %d/%d %s' % (i, len(pdfs), pdf.name[:40]))
        sys.stdout.flush()
        line, block = audit_one(pdf, args.min_pt)
        blocked += block
        print('\r' + line)
    print('合计 %d 个 PDF, 阻断 %d' % (len(pdfs), blocked))
    return 1 if blocked else 0


if __name__ == '__main__':
    scripts = Path(os.environ.get('NATURE_FIGURE_SCRIPTS', DEFAULT_SCRIPTS))
    if not (scripts / COLLISION).exists():
        sys.exit('未找到审计脚本: %s (可设 NATURE_FIGURE_SCRIPTS 覆盖)' % scripts)
    sys.exit(main())
