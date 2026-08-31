# Q2 图注建议(从图内标题迁移, 供报告 LaTeX caption 直接引用)

> 注: 下列图无 tikz 版本(仅 png)时, LaTeX 中仍按图片嵌入: `\includegraphics{...}` 或 pandoc 引用 png。

- `fig_4-1_phase.tikz`: 位置环外环整定相位图(joint5, 1ms 子步): Kp=0.5Ku(收敛); Kp≈Ku(近临界); 整定后(快速收敛)
- `fig_4-2_tau_g.tikz`: 各关节静态平衡力矩随位形变化(其余关节锁定于初始位形; 图例括注为初始位形重力矩)
- `fig_5-1_step.tikz`: 臂关节阶跃响应(纯 PD vs PD+重力前馈; 两条曲线基本重合: 位置外环的吸收特性, 见正文; 子图标题含响应关节与外环 Kp)
- `fig_5-2_sine.tikz`: 多关节正弦轨迹跟踪(A=0.2 rad, T=2 s): 目标 vs 实际; 稳态 rms= joint2=0.014, joint3=0.014, joint4=0.015, joint5=0.014, joint6=0.014, joint7=0.014
- `fig_5-3_droop.tikz`: 零目标保持对照: 纯 vc(马达比例"钉住", 0.8s 蠕变 ~2e-4 rad) vs 重力补偿伺服(0); 仓库 0.024–0.035 rad 记录属未驱动自由下坠态; 纵轴为相对初始位形位移 Δq
- `fig_5-4_vel_track.tikz`: 速度指令跟踪(20Hz 决策, ±70\%/±30\% 限速档): joint3 限速 4.5 rad/s, joint6 限速 14.5 rad/s
- `fig_5-5_ik3d.png`: 逆解控制笛卡尔轨迹跟踪(期望 vs 实际): 左直线右圆弧; 3D 图为 PNG 位图嵌入(tikzplotlib 3D 转 2D 会丢 z 语义, 已禁用)
- `fig_5-6_ik_err.tikz`: 逆解跟踪误差时程(XYZ 分量): 直线/圆弧/可达域边界(+x 加长); 后者的色带为误差>1cm 退化区

- `abb_accuracy.tikz`: 精度建模的一静一动两个误差源(数值引自实测记录, 曲线为示意): 左图重复定位散布 0.01 mm 以目标侧噪声建模(与运动状态无关, 静止也存在), 按 TCP 杠杆换算各轴 σ; 右图路径精度 1.03 mm 以一阶跟踪滞后建模(目标沿运动反方向偏移 指令速度·τ), 指令静止时滞后趋零
- `abb_modes.tikz`: FidelitySwingController 三模式接口(位置/速度/逆向 IK)与双 profile 注册表(legacy 全等主线 / abb_fidelity_v1 走 ABB 规格), 自包含不依赖 env; 值为示意, 能力清单见正文
- `abb_singular.tikz`: 腕部奇异解析检测: margin(q6)=min(|q6|, π−|q6|), 默认 10° 阈值; URDF 零位(READY_POSE)恰为奇异位形(joint6=0), 工作区间挥拍三段全程远离; 实测 6×6 雅可比条件数在奇异点仅 29→36 区分度差, 故不设条件数阈值
- `abb_trapezoid.tikz`: 梯形速度剖面调度与拐角平滑: 轴速钳制于 ABB 表值, 加速度由 TCP 144 m/s² 杠杆派生并 ×2 保守化(多轴叠加实测超限); 右图为换挡点加速度阶跃经 20 ms hann 斜坡化, jerk 削减约 75\% 用时代价 +6\%; 曲线为示意, 数值引自实测记录
- `abb_wrist_fix.tikz`: 腕部极限环根因与修复验证(数值引自实测记录): 修复前 URDF 腕链惯量过低(有效 I≈3e-5 kg·m², 与拍子物理惯量差约 30 倍)致 5 N·m 满幅交替产生 ~4900-5200°/s 极限环; 运行时注入 0.002 kg·m² 后阶跃峰值 63°/s、147 步收敛, 力矩钳与轴速钳全部真实生效; 曲线为示意
- `fig_2-1_roadmap.tikz`: 三阶段研究路径: 系统建模与控制基础, 三层控制方案, 以 ABB IRB 1100 规格为基准的控制器保真化, 为报告五 RL 决策层提供可信执行通道
- `fig_3-1_model_render.png`: 机械臂仿真模型: 2 滑轨 + 6 关节(combined_robot_paddle.urdf, parallel URDF with inertia-from-file)
- `fig_6-1_arch.tikz`: RL 决策层(20 Hz 高频语义决策) → 控制层(本报告保真接口确定性执行) → 物理仿真层(240 Hz), 每回合重构观测回环
