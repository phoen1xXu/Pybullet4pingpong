# gui/main_window.py
from PySide6.QtWidgets import (QMainWindow, QTabWidget, QWidget, QVBoxLayout,
                                QPushButton, QDoubleSpinBox, QFormLayout, QLabel)
from PySide6.QtCore import QThread, Signal

class SimThread(QThread):
    step_signal = Signal(dict)
    event_signal = Signal(dict)
    done_signal = Signal(dict)

    def __init__(self, runner, serve_params, target):
        super().__init__()
        self.runner = runner
        self.serve_params = serve_params
        self.target = target

    def run(self):
        result = self.runner.run_episode(
            serve_params=self.serve_params,
            return_target_2d=self.target,
            on_step=lambda s: self.step_signal.emit(s),
            on_event=lambda e: self.event_signal.emit(e),
        )
        self.done_signal.emit(result)


class MainWindow(QMainWindow):
    def __init__(self, runner, recorder, applier):
        super().__init__()
        self.runner, self.recorder, self.applier = runner, recorder, applier
        self.setWindowTitle("乒乓机械臂仿真平台")

        tabs = QTabWidget()
        tabs.addTab(self._build_scenario_tab(), "发球场景")
        tabs.addTab(self._build_physics_tab(), "物理参数")
        tabs.addTab(self._build_plot_tab(), "数据曲线")
        self.setCentralWidget(tabs)

    def _build_scenario_tab(self):
        w = QWidget(); layout = QFormLayout(w)
        self.sp_x = QDoubleSpinBox(); self.sp_x.setRange(-1, 1); self.sp_x.setValue(0)
        self.sp_y = QDoubleSpinBox(); self.sp_y.setRange(0.5, 1.5); self.sp_y.setValue(1.2)
        self.sp_z = QDoubleSpinBox(); self.sp_z.setRange(0.7, 1.4); self.sp_z.setValue(1.0)
        self.sp_vx = QDoubleSpinBox(); self.sp_vx.setRange(-3, 3); self.sp_vx.setValue(0)
        self.sp_vy = QDoubleSpinBox(); self.sp_vy.setRange(-8, -1); self.sp_vy.setValue(-4)
        self.sp_vz = QDoubleSpinBox(); self.sp_vz.setRange(0, 5); self.sp_vz.setValue(2)
        for name, w_ in [('起点X', self.sp_x), ('起点Y', self.sp_y), ('起点Z', self.sp_z),
                         ('初速Vx', self.sp_vx), ('初速Vy', self.sp_vy), ('初速Vz', self.sp_vz)]:
            layout.addRow(name, w_)
        btn = QPushButton("发球并接击"); btn.clicked.connect(self._on_start)
        layout.addRow(btn)
        self.status = QLabel("待机"); layout.addRow("状态", self.status)
        return w

    def _build_physics_tab(self):
        w = QWidget(); layout = QFormLayout(w)
        self.grav = QDoubleSpinBox(); self.grav.setRange(0, 20); self.grav.setValue(9.8)
        self.ball_e = QDoubleSpinBox(); self.ball_e.setRange(0, 1); self.ball_e.setSingleStep(0.01); self.ball_e.setValue(0.93)
        self.table_e = QDoubleSpinBox(); self.table_e.setRange(0, 1); self.table_e.setSingleStep(0.01); self.table_e.setValue(0.90)
        self.drag = QDoubleSpinBox(); self.drag.setRange(0, 2); self.drag.setSingleStep(0.01); self.drag.setValue(0.47)
        self.magnus = QDoubleSpinBox(); self.magnus.setRange(0, 1e-4); self.magnus.setDecimals(8); self.magnus.setValue(1e-6)
        for name, w_ in [('重力 g', self.grav), ('球弹性', self.ball_e),
                         ('桌面弹性', self.table_e), ('空气阻力系数', self.drag),
                         ('马格努斯系数', self.magnus)]:
            layout.addRow(name, w_)
        btn = QPushButton("应用物理参数"); btn.clicked.connect(self._on_apply_physics)
        layout.addRow(btn)
        return w

    def _build_plot_tab(self):
        import pyqtgraph as pg
        w = QWidget(); layout = QVBoxLayout(w)
        self.plot_ball = pg.PlotWidget(title="球高度 z(t)")
        self.plot_joint = pg.PlotWidget(title="关节角度")
        layout.addWidget(self.plot_ball); layout.addWidget(self.plot_joint)
        self.curve_ball = self.plot_ball.plot(pen='y')
        self.curves_joint = [self.plot_joint.plot(pen=(i, 8)) for i in range(8)]
        return w

    def _on_start(self):
        self.recorder.reset()
        serve = {
            'start_pos': [self.sp_x.value(), self.sp_y.value(), self.sp_z.value()],
            'velocity':  [self.sp_vx.value(), self.sp_vy.value(), self.sp_vz.value()],
        }
        self.thread = SimThread(self.runner, serve, target=[0.0, -0.9])
        self.thread.step_signal.connect(self._on_step)
        self.thread.event_signal.connect(self.recorder.on_event)
        self.thread.done_signal.connect(self._on_done)
        self.status.setText("仿真中...")
        self.thread.start()

    def _on_step(self, snap):
        self.recorder.on_step(snap)
        # 简单起见每步都刷（数据量大可以降采样）
        import numpy as np
        t = np.array([s['t'] for s in self.recorder.steps])
        z = np.array([s['ball_pos'][2] for s in self.recorder.steps])
        self.curve_ball.setData(t, z)
        for i, c in enumerate(self.curves_joint):
            q = np.array([s['joint_pos'][i] for s in self.recorder.steps])
            c.setData(t, q)

    def _on_done(self, result):
        self.status.setText(f"完成: {result['info'].get('outcome')} reward={result['reward']:.2f}")

    def _on_apply_physics(self):
        self.applier.apply({
            'gravity': self.grav.value(),
            'ball_restitution': self.ball_e.value(),
            'ball_friction': 0.35,
            'table_restitution': self.table_e.value(),
            'table_friction': 0.35,
            'air_density': 1.225,
            'drag_coef': self.drag.value(),
            'magnus_coef': self.magnus.value(),
        })
