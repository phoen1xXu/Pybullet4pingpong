// 保研面试自我介绍 PPT(两页, 16:9) — 乒乓机器人: 复现受阻 → 自研成功
// 运行: node tools/gen_ppt.js  (pptxgenjs 装在 %TEMP%/pptbuild)
const path = require('path');
const os = require('os');
const MOD = path.join(os.tmpdir(), 'pptbuild', 'node_modules');
const pptxgen = require(path.join(MOD, 'pptxgenjs'));

const OUT = path.join(__dirname, '..', 'ppt_assets', '乒乓机器人_自我介绍.pptx');
const A = path.join(__dirname, '..', 'ppt_assets');

// ---- 调色板(体育竞技: 深蓝球台 + 橙色球) ----
const NAVY = '16324F';      // 主色 深蓝
const STEEL = '2E7D8C';     // 辅助 钢青
const ORANGE = 'E8582A';    // 强调 橙(球)
const RED = 'B0413E';       // 警示 红
const INK = '1E2A38';       // 正文深灰
const MUTED = '5A6B7C';     // 次要文字
const LINE = 'D8E0E8';      // 细线
const WHITE = 'FFFFFF';
const TITLE_BG = '0D2233';  // 标题区深底

const F = 'Arial';          // QA 安全字体(中文字形由系统字体链接管)

const pptx = new pptxgen();
pptx.layout = 'LAYOUT_16x9';           // 10" x 5.625"
pptx.author = 'Phoenix';
pptx.title = '乒乓机器人: 从论文到双臂对打 — 自我介绍';
const W = 10.0, H = 5.625;

function addNotes(slide, text) { slide.addNotes(text); }

// ============ 页 1: 复现受阻 → 换方案 ============
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };

  // ---- 标题条 ----
  s.addShape('rect', { x: 0, y: 0, w: W, h: 0.86, fill: { color: TITLE_BG }, line: { type: 'none' } });
  s.addText('乒乓机器人 · 从论文到可训练的仿真', { x: 0.30, y: 0.12, w: 6.6, h: 0.50, fontFace: F, fontSize: 27, bold: true, color: WHITE, margin: 0 });
  s.addText('复现 DeepMind RSS2023 机器人乒乓球系统 · 代码闭源 · 25 年 4 月至今', { x: 0.30, y: 0.58, w: 7.6, h: 0.24, fontFace: F, fontSize: 11, color: '9FC0D4', margin: 0 });

  // ---- 左列: 可行性评估(三个实测数字) ----
  const LX = 0.30, LW = 3.62;
  s.addText('可行性评估: 论文范式在本地单机的三个硬约束', { x: LX, y: 1.02, w: LW, h: 0.30, fontFace: F, fontSize: 13.5, bold: true, color: NAVY, margin: 0 });
  const cons = [
    ['0%', '冷启动', '随机策略 60 集 0 次触球; 事件奖励是唯一梯度来源, 却永远够不着'],
    ['23-25', '集/秒 算力天花板', 'BGS 每迭代 6000 集; 瓶颈是物理引擎接触求解, 堆核无效'],
    ['8→9', '动作维度', '论文 100Hz 流式 + 8 关节指令; 策略同时学瞄准+挥拍+控制'],
  ];
  let y = 1.42;
  for (const [num, t, d] of cons) {
    s.addText(num, { x: LX, y: y, w: 1.15, h: 0.44, fontFace: F, fontSize: 27, bold: true, color: ORANGE, align: 'left', margin: 0 });
    s.addText(t, { x: LX + 1.10, y: y + 0.02, w: LW - 1.10, h: 0.24, fontFace: F, fontSize: 12, bold: true, color: INK, margin: 0 });
    s.addText(d, { x: LX + 1.10, y: y + 0.24, w: LW - 1.10, h: 0.42, fontFace: F, fontSize: 9.5, color: MUTED, lineSpacingMultiple: 1.08, margin: 0, valign: 'top' });
    y += 0.72;
  }
  // 结论带
  s.addShape('roundRect', { x: LX, y: 3.60, w: LW, h: 0.52, rectRadius: 0.05,
    fill: { color: 'FDF1EC' }, line: { color: ORANGE, width: 0.75 } });
  s.addText('结论: 论文范式需要"顶尖算力 + 强先验", 本地单机不可行 → 我换了一条路: 不改物理, 改抽象层级与训练范式。',
    { x: LX + 0.14, y: 3.62, w: LW - 0.28, h: 0.48, fontFace: F, fontSize: 10, color: ORANGE, bold: true, lineSpacingMultiple: 1.1, margin: 0, valign: 'middle' });

  // ---- 右列: 仿真搭建(场景截图 + 三卡) ----
  const RX = 4.15, RW = 5.55;
  s.addImage({ path: path.join(A, 'scene_hero.png'), x: RX, y: 1.02, w: RW, h: 2.50 });
  s.addShape('rect', { x: RX, y: 1.02, w: RW, h: 2.50, fill: { type: 'none' }, line: { color: LINE, width: 1 } });
  s.addShape('roundRect', { x: RX + RW - 1.55, y: 1.16, w: 1.35, h: 0.32, rectRadius: 0.05,
    fill: { color: NAVY }, line: { type: 'none' } });
  s.addText('pybullet 物理引擎', { x: RX + RW - 1.55, y: 1.20, w: 1.35, h: 0.24, fontFace: F,
    fontSize: 9.5, bold: true, color: WHITE, align: 'center', margin: 0 });

  const rows = [
    ['FaRobot', NAVY, '物理要"像真的"',
     '球贴台不弹跳 → 定位 pybullet 恢复系数组合缺陷并补偿; 自碰撞致关节卡死 → 改手动几何检测; 重力下坠 → 重力补偿伺服。'],
    ['FaBug', RED, '踩坑与修正',
     '风阻 0.47 固定、无马格努斯、8 帧历史观测、40Hz 决策流逐项落地; 参数单一真相源(yaml), 环境/训练/评估共用。'],
    ['FaDatabase', STEEL, '可复现是底线',
     'GUI 交互平台 + 关节级调试; 143 个自动化测试锁死物理一致性、奖励口径与观测布局。'],
  ];
  // 三卡文字收窄到 x≈7.95, 给右下角发球分布图留出 x 8.35+ 的竖条
  const CARDW = 3.80;
  y = 3.66;
  for (const [icon, bg, title, body] of rows) {
    s.addImage({ path: path.join(A, 'icons', icon + '.png'), x: RX, y: y + 0.02, w: 0.26, h: 0.26 });
    s.addText(title, { x: RX + 0.40, y: y, w: CARDW, h: 0.22, fontFace: F, fontSize: 12, bold: true, color: INK, margin: 0 });
    s.addText(body, { x: RX + 0.40, y: y + 0.22, w: CARDW, h: 0.30, fontFace: F, fontSize: 9, color: MUTED, lineSpacingMultiple: 1.08, margin: 0, valign: 'top' });
    y += 0.52;
  }
  // 发球分布小图(右下竖条)
  s.addImage({ path: path.join(A, 'serve_landing_envelope.png'), x: 8.35, y: 3.42, w: 1.45, h: 1.95 });
  s.addText('发球分布: 复刻论文 Table VII', { x: 8.20, y: 5.36, w: 1.75, h: 0.20, fontFace: F, fontSize: 8, color: MUTED, align: 'center', margin: 0 });

  s.addText('1 / 2', { x: 0.30, y: 5.30, w: 0.70, h: 0.22, fontFace: F, fontSize: 9, color: '8FA3B5', margin: 0 });

  addNotes(s, '【页1 讲稿 · 约 55 秒】\n' +
    '这个项目是让 8 自由度的机械臂学会打乒乓球, 起点是复现 DeepMind 2023 年发表在 RSS 的机器人乒乓球系统。论文有完整参数, 但代码全程闭源。\n\n' +
    '复现的第一步是可行性评估, 我按论文口径搭了环境, 测出三个数: 第一, 随机策略 60 集一次球都碰不到, 冷启动梯度为零; 第二, 本地单机吞吐只有 23-25 集每秒, 而论文算法每个迭代要 6000 集, 算力完全不够; 第三, 论文是 100Hz 流式决策加 8 关节低级指令, 策略要同时学瞄准、挥拍、控制, 对样本效率要求极高。\n\n' +
    '结论是论文范式需要顶尖算力和强先验。我没有硬啃, 而是换了一条路——物理层保持忠实, 但改变抽象层级和训练范式。\n\n' +
    '右上是搭好的仿真: 物理要"像真的", 我修了恢复系数组合缺陷、自碰撞卡死、重力下坠三个大坑; 中间是踩坑与修正的过程; 左下这张图是我复刻的论文发球分布——论文只给了 Table VII 参数, 我把它精确复现出来, 落点包络和论文一致。整个环境 143 个测试锁死行为。');
}

// ============ 页 2: 换方案 → 结果 ============
{
  const s = pptx.addSlide();
  s.background = { color: WHITE };

  // ---- 标题条 ----
  s.addShape('rect', { x: 0, y: 0, w: W, h: 0.86, fill: { color: TITLE_BG }, line: { type: 'none' } });
  s.addText('换个抽象层级: 从 0 到双臂对打', { x: 0.30, y: 0.12, w: 6.6, h: 0.50, fontFace: F, fontSize: 27, bold: true, color: WHITE, margin: 0 });
  s.addText('四个设计决策 + 课程式训练链 + 97.7% 单拍命中 · 平均连续对打 13 拍', { x: 0.30, y: 0.58, w: 7.6, h: 0.24, fontFace: F, fontSize: 11, color: '9FC0D4', margin: 0 });

  // ---- 左列: 四个设计决策对照 ----
  const LX = 0.30, LW = 4.62;
  s.addText('四个设计决策(对论文范式的回应)', { x: LX, y: 1.00, w: LW, h: 0.28, fontFace: F, fontSize: 13.5, bold: true, color: NAVY, margin: 0 });
  const dec = [
    ['论文: 8 关节速度指令', '我的选择: 9D 高层意图', '策略只输出击球点+拍面法向+挥速, 底层 IK/三段挥拍交给控制器'],
    ['论文: BGS 进化策略', 'SAC off-policy', '样本复用, 单机训得起; 实测收敛更快'],
    ['论文: 从零训练', '课程式热启动链', '每阶段从上一阶段权重继续训, 冷启动不靠运气靠台阶'],
    ['论文: 稀疏事件奖励', '事件 + shaping 混合', '命中 +50 / 漏接 -50 / 精准落点 bonus / 渐进 shaping'],
  ];
  let y = 1.34;
  for (const [a, b, d] of dec) {
    s.addText(a, { x: LX, y: y, w: LW, h: 0.22, fontFace: F, fontSize: 9.5, color: MUTED, italic: true, margin: 0 });
    s.addText(b, { x: LX, y: y + 0.20, w: LW, h: 0.24, fontFace: F, fontSize: 12, bold: true, color: ORANGE, margin: 0 });
    s.addText(d, { x: LX, y: y + 0.44, w: LW, h: 0.26, fontFace: F, fontSize: 9, color: MUTED, lineSpacingMultiple: 1.06, margin: 0, valign: 'top' });
    y += 0.72;
  }

  // ---- 右列: 课程链阶梯图 ----
  const RX = 5.10, RW = 4.60;
  s.addText('课程式训练链: 从单臂到双臂', { x: RX, y: 1.00, w: RW, h: 0.28, fontFace: F, fontSize: 13.5, bold: true, color: NAVY, margin: 0 });
  s.addImage({ path: path.join(A, 'curriculum_ladder.png'), x: RX, y: 1.28, w: RW, h: 2.28 });

  // ---- 双打截图(右下大图, 结果大字压角) ----
  s.addImage({ path: path.join(A, 'selfplay_traj_ep0.png'), x: RX, y: 3.58, w: RW, h: 1.80 });
  s.addShape('roundRect', { x: RX + RW - 2.20, y: 3.70, w: 2.00, h: 0.78, rectRadius: 0.06,
    fill: { color: '0D2233' }, line: { type: 'none' } });
  s.addText([
    { text: '97.7%', options: { fontSize: 26, bold: true, color: ORANGE } },
    { text: ' 单拍命中', options: { fontSize: 10, color: WHITE } },
  ], { x: RX + RW - 2.20, y: 3.72, w: 2.00, h: 0.40, fontFace: F, align: 'center', margin: 0 });
  s.addText('平均连续对打 13 拍(上限 20)', { x: RX + RW - 2.20, y: 4.14, w: 2.00, h: 0.26, fontFace: F, fontSize: 9, color: 'BFD6E2', align: 'center', margin: 0 });

  // ---- 底部: 成果补充 + V2 一句 ----
  s.addText('补充: 扩散策略模仿平行线独立评估命中 79%; 单臂正式评估 200 集 success 99%。',
    { x: LX, y: 4.32, w: LW, h: 0.24, fontFace: F, fontSize: 9.5, color: MUTED, margin: 0 });
  s.addText('最近也在按论文口径做忠实复现(另一条线, 进行中)。',
    { x: LX, y: 4.60, w: LW, h: 0.22, fontFace: F, fontSize: 9, italic: true, color: MUTED, margin: 0 });
  s.addText('2 / 2', { x: 0.30, y: 5.30, w: 0.70, h: 0.22, fontFace: F, fontSize: 9, color: '8FA3B5', margin: 0 });

  addNotes(s, '【页2 讲稿 · 约 60 秒】\n' +
    '这一页是换路之后的设计与结果。\n\n' +
    '四个设计决策, 每个都是对论文范式的回应: 第一, 策略只输出 9 维高层意图——击球点、拍面法向、挥拍速度, 底层逆运动学和三段式挥拍交给控制器, 策略不用学"怎么控制关节"; 第二, 算法从 BGS 换成 SAC off-policy, 样本复用, 单机训得起; 第三, 课程式热启动, 每个阶段从上一阶段权重继续; 第四, 奖励从稀疏事件改成事件加 shaping 混合。\n\n' +
    '右下角的阶梯图是整个训练的缩影: 单臂 83% → 加宽来球 69% → 评估口径 99%, 然后环境切换到双臂自对弈, 最终单拍命中 97.7%, 平均连续对打 13 拍, 上限 20 拍——也就是说, 两个机械臂能打一整回合 20 拍不失误。\n\n' +
    '左下这张轨迹图就是真实的 4 拍对打: 橙色是球的实际轨迹, 从左臂到右臂来回 4 拍, 过网、落台、弹起全都真实物理。\n\n' +
    '补充两条: 扩散策略模仿平行线独立评估命中 79%; 单臂正式评估 200 集成功率 99%。\n\n' +
    '最近我也在按论文口径做忠实复现, 作为另一条线, 还在进行中。');
}

pptx.writeFile({ fileName: OUT }).then(f => console.log('written', f));
