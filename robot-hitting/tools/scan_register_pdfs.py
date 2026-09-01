# -*- coding: utf-8 -*-
"""交付 PDF 文本层违禁词扫描(含矢量图内文字)。"""
import sys
import pymupdf

sys.stdout.reconfigure(encoding='utf-8')

BANNED = [
    # 一轮+二轮词表
    '维持现值', '量化明示', '留档偏差', '正面交代', '记录在案', '不可验证即', '历史记录',
    '早期记录', '既定决议', '留档见附录', '在改写中', '真相来源', '审计记录', '构造时快照',
    '测试套件', '测试锁死', '回归通过', '回归测试', '断言', '冒烟', '单一真相', 'legacy',
    'abb_fidelity', 'set_joint', 'solve_ik', 'ik_error', '注册表', '兜底', '旋钮', '贴死',
    '坐实', '清白', '转导', '行为指纹', '对账', '工程决策', '复现线', '资产文件', '系统测试',
    '样张', '写作轨', 'md 口径', '逐比特', '119 项', '37 项',
    # 三轮新词
    '管线', '根因', '下沉', '入库', '预滚', '回灌', '回填', '推入', '覆写', '空操作', '基类',
    '交付物', '滚球', '运行时', '探针', '审计', '写清', '散弹', '门禁', '把关', '钳位', '暴增',
    '脱节', '连坏', '重采', '嫁接', '静默', '性价比', '地板', '一拍到位', '经济性', '经济后果',
    '指哪打哪', '做文章', '救不回来', 'bang-bang', 'READY_POSE', 'velocity_offset', 'thrower2',
    'left_short', 'right_deep', 'missed_', 'hit_and', 'hit_but', 'return_target', 'target_xy',
    'norm_obs', 'SubprocVecEnv', 'net_link', 'table_link', '.urdf', '历史口径', '生产形态',
    '逐位', '声明式', '单体环境', '架构重构', '行为回归', '旋度口径', '平台交付', '环境交付',
    '赚钱', '收尾环节', '保守化', '熔断', '灰度', 'workaround',
]
PDFS = [
    ('双栏二', 'docs/第二次季度报告_双栏.pdf'), ('单栏二', 'docs/第二次季度报告.pdf'),
    ('双栏三', 'docs/第三次季度报告_双栏.pdf'), ('单栏三', 'docs/第三次季度报告.pdf'),
    ('双栏四', 'docs/第四次季度报告_双栏.pdf'), ('单栏四', 'docs/第四次季度报告.pdf'),
    ('双栏五', 'docs/第五次季度报告_双栏.pdf'), ('单栏五', 'docs/第五次季度报告.pdf'),
]

total = 0
for label, path in PDFS:
    doc = pymupdf.open(path)
    text = ''.join(p.get_text() for p in doc)
    pages = doc.page_count
    doc.close()
    hits = []
    for w in BANNED:
        n = text.count(w)
        if n:
            i = text.find(w)
            ctx = text[max(0, i - 25):i + len(w) + 15].replace('\n', ' ')
            hits.append(f'    {w} ×{n}  …{ctx}…')
    total += len(hits)
    print(f'{label} ({pages}p, 口径×{text.count("口径")}): {len(hits)} 种违禁词命中' if hits
          else f'{label} ({pages}p, 口径×{text.count("口径")}): 零命中')
    for h in hits:
        print(h)
print(f'TOTAL 命中词种: {total}')
