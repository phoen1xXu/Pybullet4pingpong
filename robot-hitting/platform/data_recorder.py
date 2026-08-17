# platform/data_recorder.py
import numpy as np
import csv

class DataRecorder:
    def __init__(self):
        self.reset()

    def reset(self):
        self.steps = []          # [{'t':..., 'ball_pos':..., 'joint_pos':...}, ...]
        self.events = []         # 碰撞事件

    def on_step(self, snapshot):
        self.steps.append(snapshot)

    def on_event(self, event):
        self.events.append(event)

    def export_csv(self, path):
        if not self.steps: return
        keys = ['t', 'ball_x', 'ball_y', 'ball_z', 'ball_vx', 'ball_vy', 'ball_vz'] \
             + [f'q{i}' for i in range(8)] + [f'qdot{i}' for i in range(8)]
        with open(path, 'w', newline='') as f:
            w = csv.writer(f); w.writerow(keys)
            for s in self.steps:
                row = [s['t'], *s['ball_pos'], *s['ball_vel'],
                       *s['joint_pos'], *s['joint_vel']]
                w.writerow(row)
