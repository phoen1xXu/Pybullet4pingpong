# -*- coding: utf-8 -*-
"""提取 PDF 中的批注(annotation)与高亮, 输出为 Markdown 清单.

用法:
    .venv311/Scripts/python.exe tools/extract_annots.py <pdf路径> [输出md路径]

每条批注输出: 序号 / 页码 / 类型 / 作者 / 日期 / 被标注文本 / 批注内容 / 参考小节.
参考小节按标注位置上方最近的标题行(罗马数字编号/数字编号/摘要/参考文献)就近推断.
"""
import io
import re
import sys
from datetime import datetime

import fitz  # PyMuPDF

TYPE_NAMES = {
    "Text": "便签",
    "Highlight": "高亮",
    "Underline": "下划线",
    "Squiggly": "波浪线",
    "StrikeOut": "删除线",
    "Square": "矩形框",
    "Circle": "椭圆框",
    "Ink": "手写笔迹",
    "FreeText": "文本框",
    "Caret": "插入符",
    "Line": "线段",
    "Polygon": "多边形",
    "PolyLine": "折线",
    "Stamp": "图章",
    "FileAttachment": "附件",
}

HEAD_RE = re.compile(
    r"^((?:[IVX]{1,6}(?:-[A-Z])?|[A-Z])\.\s*\S.{0,44}"
    r"|\d+(?:\.\d+)+\s+\S.{0,44}"
    r"|摘要|参考文献|附录|引\s*言)$"
)
# 标题行里不该出现的字符, 用于排除正文数值行误判
HEAD_FORBID = ("×", "；", "。", "±", "，")


def pdf_date(s):
    """PDF 日期 D:YYYYMMDDHHmmSS → YYYY-MM-DD HH:MM."""
    if not s:
        return ""
    s = s.lstrip("D:")
    m = re.match(r"(\d{4})(\d{2})(\d{2})(\d{2})?(\d{2})?(\d{2})?", s)
    if not m:
        return s
    parts = [p or "00" for p in m.groups()]
    try:
        t = datetime(*map(int, parts[:6]))
        return t.strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return s


def clean(s, cap=220):
    s = re.sub(r"\s+", " ", s or "").strip()
    if len(s) > cap:
        s = s[:cap] + "…"
    return s


def page_headings(page):
    """按 y 排序的本页标题行 [(y, text)]."""
    heads = []
    d = page.get_text("dict")
    for blk in d.get("blocks", []):
        if blk.get("type") != 0:
            continue
        for line in blk.get("lines", []):
            text = "".join(sp["text"] for sp in line["spans"]).strip()
            if text and len(text) <= 50 and HEAD_RE.match(text) \
                    and not any(c in text for c in HEAD_FORBID):
                heads.append((line["bbox"][1], text))
    heads.sort()
    return heads


def quoted_text(page, annot):
    """被标注的正文文本: 有 vertices 按 quad 逐段取, 否则按 rect 取."""
    quoted = ""
    if annot.vertices:
        chunks = []
        vs = annot.vertices
        for i in range(0, len(vs) - 3, 4):
            r = fitz.Quad(vs[i:i + 4]).rect & page.rect
            if not r.is_empty:
                chunks.append(page.get_textbox(r))
        quoted = " ".join(c for c in chunks if c.strip())
    elif annot.rect and annot.rect.get_area() < 0.5 * page.rect.get_area():
        r = annot.rect & page.rect
        if not r.is_empty:
            quoted = page.get_textbox(r)
    return clean(quoted)


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    pdf_path = sys.argv[1]
    out_path = (sys.argv[2] if len(sys.argv) > 2
                else re.sub(r"\.pdf$", "", pdf_path, flags=re.I) + "_批注提取.md")

    doc = fitz.open(pdf_path)
    records = []
    last_ctx = ""
    for pno, page in enumerate(doc, start=1):
        heads = page_headings(page)
        for annot in page.annots():
            tcode, tsub = annot.type
            if tsub in ("Popup", "Link"):
                continue
            info = annot.info
            ctx = last_ctx
            for y, h in heads:
                if y <= annot.rect.y0 + 2:
                    ctx = h
                else:
                    break
            last_ctx = ctx
            records.append(dict(
                pno=pno, y0=annot.rect.y0,
                tname=TYPE_NAMES.get(tsub, tsub),
                author=clean(info.get("title") or "", 40),
                date=pdf_date(info.get("creationDate") or info.get("modDate") or ""),
                quoted=quoted_text(page, annot),
                content=(info.get("content") or "").strip(),
                ctx=ctx,
            ))

    records.sort(key=lambda r: (r["pno"], r["y0"]))

    lines = [f"# {pdf_path} 批注提取", ""]
    lines.append(f"共 {len(records)} 条批注(已跳过 Popup/Link)。")
    if records:
        from collections import Counter
        cnt = Counter(r["tname"] for r in records)
        lines.append("类型分布: " + ", ".join(f"{k}×{v}" for k, v in cnt.most_common()))
        lines.append("")
    for i, r in enumerate(records, start=1):
        who = f" · {r['author']}" if r["author"] else ""
        when = f" · {r['date']}" if r["date"] else ""
        lines.append(f"## #{i} 第{r['pno']}页 · {r['tname']}{who}{when}")
        if r["ctx"]:
            lines.append(f"- 参考小节: {r['ctx']}")
        if r["quoted"]:
            lines.append(f"- 被标注: {r['quoted']}")
        lines.append(f"- 批注: {r['content'] if r['content'] else '(无文字)'}")
        lines.append("")

    text = "\n".join(lines)
    with io.open(out_path, "w", encoding="utf-8") as f:
        f.write(text)
    sys.stdout.write(text)
    if not records:
        sys.stdout.write("\n[提示] 未发现任何批注对象——批注可能已被压平(合并进页面内容), 需转图片目检。\n")


if __name__ == "__main__":
    main()
