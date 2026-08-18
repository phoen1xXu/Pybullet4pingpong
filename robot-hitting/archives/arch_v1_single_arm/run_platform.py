# run_platform.py
import sys
from PySide6.QtWidgets import QApplication
from gui.sim_runner import SimRunner
from gui.data_recorder import DataRecorder
from gui.physics_applier import PhysicsApplier
from gui.main_window import MainWindow

if __name__ == '__main__':
    app = QApplication(sys.argv)
    runner = SimRunner(
        model_path='runs/sac_stage2a_wide/final_model.zip',
        vecnorm_path='runs/sac_stage2a_wide/vec_normalize.pkl',
        render=True,
    )
    recorder = DataRecorder()
    applier = PhysicsApplier(runner.env_raw)
    win = MainWindow(runner, recorder, applier)
    win.resize(500, 700)
    win.show()
    sys.exit(app.exec())
