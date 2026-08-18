# src/v2/state_machine.py
"""语义状态机(论文 REF §3.1/§3.2)。

- 迁移表全部在 config 枚举 (state, event) → next_state; 未列出的组合 → LOSEPOINT。
- 与 MDP transition 不同: 状态粒度粗、低频变化; 只被裁判产出的事件驱动。
- 纯逻辑模块, 无 pybullet 依赖 → 可完全离线单测。
"""
import yaml

FALLBACK_STATE = 'DONE_P1_LOSEPOINT'


class StateMachine:
    def __init__(self, transitions_by_state, terminal_states):
        self._transitions = transitions_by_state          # {state: {event: next_state}}
        self._terminal = set(terminal_states)
        self.reset()

    @classmethod
    def from_yaml(cls, path):
        with open(path, encoding='utf-8') as f:
            cfg = yaml.safe_load(f)
        return cls(cfg['transitions'], cfg['terminal'])

    def reset(self, start_state='P1_LAUNCH'):
        self.state = start_state
        self.history = []

    def transition(self, event):
        """喂入一个事件, 返回新状态; 终态后再喂事件保持终态不变。"""
        if self.is_terminal:
            return self.state
        mapping = self._transitions.get(self.state, {})
        self.state = mapping.get(event, FALLBACK_STATE)
        self.history.append((event, self.state))
        return self.state

    @property
    def is_terminal(self):
        return self.state in self._terminal

    @property
    def outcome(self):
        return self.state if self.is_terminal else None