# Q4 图注建议(从图内标题迁移, 供报告 LaTeX caption 直接引用)

> 注: 下列图无 tikz 版本(仅 png)时, LaTeX 中仍按图片嵌入: `\includegraphics{...}` 或 pandoc 引用 png。

- `fig_3-1_arch.tikz`: 决策-执行分离架构: 策略容量只用于击球点/拍面朝向/挥拍速度的语义决策, 执行由确定性管线保障; 上排为主链(策略→意图→执行器→世界), 下排为 outcome 判定与观测 10D 重构, 长回环为每回合重组观测
- `fig_4-1_action.tikz`: 高层意图动作空间 9D 的盒域约束与策略实际使用(2a): 击球点 hit_point 盒域(俯视 xy), 拍面法向 n 单位半球约束(ny≥0.1, 自动归一化), 挥拍速度 swing 盒域; 红色标注为 2a 策略均值/使用点
- `fig_4-2_pred.tikz`: 轨迹预测(RK4+气动)与观测特征提取示意: 左图为侧视弧线与特征采样点(轨迹最高点 max_height, 首落点 first_landing, 过网速度 vel_at_net), 右图为俯视起球区/落点采样带/击球点
- `fig_4-3_pose.tikz`: 意图到位姿几何: 接触时刻 t_contact 的三段关键位姿 pre_hit / hit / post_hit(侧视); 挥拍沿 s 方向, SWING_DURATION=0.14 s 两半段各 0.07 s
- `fig_4-4_timing.tikz`: 四段式挥拍执行时序与两条提前终止判据(时间按比例): approach(线性插值 80\%)/settle(保持 q_pre 20\%)/swing(pre到hit)/follow(hit到post)/observe(≤1.5 s); 判据一 approach<0.2 s 则判 missed_insufficient_time, 判据二 轨迹距 hit_point>0.20 m 则判 missed_far_from_traj
- `fig_5-1_reward.tikz`: v3 奖励结构与设计审查锚点: 左图为 outcome 基础分量(另有 proximity≤10 全时 + speed≤5 仅击中), 右图为精度/塑形奖励随误差衰减(2a 实测落点系统偏差 ≈0.20 m 处精度项仅剩 16.5, 损失 13.5 分 vs 成功 +50)
- `fig_6-6_action_usage.tikz`: 动作空间利用审计: 9D 意图空间的有效自由度; 左图为 9D 动作各维标准差(2a 单臂 vs 4b 双臂对打, 活跃旋钮仅 ~4 维, std=0.05 为准死旋钮阈值), 右图为 4b 边界触达率(swing_y 贴死下界 1.0, n_y 顶满上界 1.0)
- `fig_7-2_sensitivity.png`: 意图到落点单轴灵敏度(2a, 固定来球/目标; 绿虚线=目标 y=1.0, 点线=网/底线; 各子图标题信息迁移: 成功回合数/总扰动回合数见正文; swing_z 扰动数据超 pgfplots 数值上限, 本图为 PNG 位图嵌入)