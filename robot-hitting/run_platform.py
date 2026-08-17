# run_platform.py
import sys
from PySide6.QtWidgets import QApplication
from platform.sim_runner import SimRunner
from platform.data_recorder import DataRecorder
from platform.physics_applier import PhysicsApplier
from platform.main_window import MainWindow

if __name__ == '__main__':
    app = QApplication(sys.argv)
    runner = SimRunner(
        model_path='runs/sac_20260709_212941/final_model.zip',
        vecnorm_path='runs/sac_20260709_212941/vec_normalize.pkl',
        render=True,
    )
    recorder = DataRecorder()
    applier = PhysicsApplier(runner.env)
    win = MainWindow(runner, recorder, applier)
    win.resize(500, 700)
    win.show()
    sys.exit(app.exec())
