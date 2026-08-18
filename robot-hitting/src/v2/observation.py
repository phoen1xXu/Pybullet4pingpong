# src/v2/observation.py
"""观测构建(SPEC §6.1): 8 帧历史滚动窗口 dict 空间, 仿真真值无延迟(P1 口径)。

帧内容 = [ball_pos3, ball_vel3, joint_pos8, joint_vel8](22 维), 每 env.step 结算
时刻入窗一帧; 策略读到的 obs = "上一个结算时刻"的真值(流式决策语义, 延迟注入
见 P2)。warm-up 前 7 帧补零(因果卷积零填充语义)。观测归一化统计归属 BGS 训练
器侧(§8.1.6), 本模块只出原始帧。
"""
import numpy as np

N_HISTORY = 8
BALL_DIM = 6            # pos3 + vel3


class ObservationBuilder:
    def __init__(self, n_joints=8, n_history=N_HISTORY):
        self.frame_dim = BALL_DIM + 2 * n_joints
        self.n_history = n_history
        self.reset()

    def reset(self):
        """清窗为全零并返回 warm-up 观测(因果卷积零填充语义)。"""
        self._buf = np.zeros((self.n_history, self.frame_dim), dtype=np.float32)
        return self._pack()

    def update(self, ball_pos, ball_vel, joint_pos=None, joint_vel=None):
        """入窗一帧并返回观测; 机器人缺席时关节段补零。"""
        frame = np.concatenate([np.asarray(ball_pos, dtype=float),
                                np.asarray(ball_vel, dtype=float)])
        if joint_pos is not None and joint_vel is not None:
            frame = np.concatenate([frame, np.asarray(joint_pos, dtype=float),
                                    np.asarray(joint_vel, dtype=float)])
        else:
            frame = np.concatenate([frame, np.zeros(self.frame_dim - len(frame))])
        self._buf = np.roll(self._buf, -1, axis=0)
        self._buf[-1] = frame
        return self._pack()

    def _pack(self):
        return {'ball': self._buf[:, :BALL_DIM].copy(),
                'joint_state': self._buf[:, BALL_DIM:].copy()}