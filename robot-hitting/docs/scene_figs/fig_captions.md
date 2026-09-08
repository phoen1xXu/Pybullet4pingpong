# 场景插图(scene_figs)图注与插入建议

生成管线:`tools/gen_scene_figs.py`(PyBullet 离屏截图打底 + figstyle 矢量标注叠加,
2 倍超采样抗锯齿;每图 PNG 300dpi + PDF 标注层矢量)。与 q*_figs 数据图同色板同字号。
重生命令:`.venv311/Scripts/python.exe tools/gen_scene_figs.py --fig <名称>`

**插入状态(2026-09-01,双栏 IEEE 定版)**:serve_flow → q3(§5.3,自动编号图 10);
model_anatomy → q2(§3.1);swing_phases → q5(§4.5);selfplay_rally → q5(§6.3)。
素材副本已随报告入 q2/q3/q5_figs,正文均加引用句。**hero_arch 与 curriculum_top
未采用**(美感不达标暂缓,重画后再议)。注意:q2 插入时顺带修复了两个历史遗留
(附录架构图手写图号改 \captionof 自动编号并补 label{fig:arch},结论区悬空引用
随之解析;图 1–17 恢复单调)。

- **scene_serve_flow** 报告三 §3.4/§5.3 发球全流程侧视:轨迹束(灰)为基线档 n=10 采样, 主轨迹(蓝)标注抛球机出口、首触台面、过网、到达拍面平面四个关键事件。底图 PyBullet 离屏渲染, 标注矢量层。【已插入 q3 双栏】

- **scene_model_anatomy** 报告二 §3 机械臂模型解剖:旋转关节以轴线+端点标注, 双滑轨以橙色平移箭头标注, 拍面 TCP 附本体三轴。底图按标定 URDF 离屏渲染, 关节位姿为 FK 实时投影。可替换或并列于现 fig_3-1_model_render(裸渲染无标注版)。

- **scene_swing_phases** 报告五 §4.5 四段式执行场景帧带(2×2):(a) approach 残影→实拍叠加、来球尾迹虚线、p_pre 就位; (b) swing 触球瞬间(星标)、击球点 p; (c) follow 至 p_post、出球启动; (d) observe 回球飞向对方台、outcome 判定。每面板角标为段名与时长口径, 与矢量时序图 fig_4-4 构成"原理版+场景版"。

- **scene_selfplay_rally** 报告五 §6.3/§7.1 双臂自对弈多拍回合全景:球轨迹按拍切分(蓝=去程、绿=回程交替), 圈号标注拍序, 多拍回合的奖励逐拍结算结构由此可视。Stage 4B 权重真实对打录制。

- **scene_curriculum_top** 报告五 §5.4 课程扩容俯视:发球分布 Stage 1(橙实线)→ Stage 2a(蓝虚线)逐级外扩, 对侧绿色为 Stage 3 随机目标区。区间取自训练配置存档(probe_archive)。

- **scene_hero_arch** 报告五 §3.1 决策-执行分离总纲:左为场景全景(离屏渲染), 右为三层职责带(决策 20 Hz / 执行 240 Hz / 物理仿真), 虚线为观测回环。作 §3 章首总纲, 与矢量框图 fig_3-1_arch 并列。

## 插入建议(定稿纪律)

- 报告五最优先:scene_swing_phases(§4.5)、scene_selfplay_rally(§6.3/§7.1)、
  scene_curriculum_top(§5.4)、scene_hero_arch(§3.1)。
- 报告二:scene_model_anatomy 替换或并列 fig_3-1_model_render(单章单图, 漂移风险小)。
- 报告三:scene_serve_flow 插 §5.3(§3.4 亦可引用)。
- 双栏版式下横向帧带用 `figure*` 通栏;scene_curriculum_top 为单栏宽(3.5 in)。
- 每图重排会触发浮动漂移(历史教训 457bcd7), 一轮不要超过 3–4 张。
- **scene_selfplay_rally** 报告五 §6.3/§7.1 双臂自对弈多拍回合全景:球轨迹按拍切分(蓝=去程、绿=回程交替), 圈号标注拍序, 多拍回合的奖励逐拍结算结构由此可视。Stage 4B 权重, 底图离屏渲染。

- **scene_model_anatomy** 报告二 §3 机械臂模型解剖:旋转关节以轴线+端点标注, 双滑轨以橙色平移箭头标注, 拍面 TCP 附本体三轴。底图按标定 URDF 离屏渲染, 关节位姿为 FK 实时投影。

