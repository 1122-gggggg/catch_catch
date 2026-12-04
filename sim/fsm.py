"""爪力 FSM: IDLE -> AIM -> DESCEND -> GRAB(一段) -> LIFT -> HOLD(二段) -> CARRY -> DROP.
途中放槍: LIFT/CARRY 階段按 release_prob 隨機鬆爪."""
from enum import Enum, auto
import random

class State(Enum):
    IDLE = auto()
    AIM = auto()
    DESCEND = auto()
    GRAB = auto()
    LIFT = auto()
    HOLD = auto()
    CARRY = auto()
    DROP = auto()
    DONE = auto()

class ClawFSM:
    def __init__(self, p):
        self.p = p
        self.s = State.IDLE
        self.t = 0.0

    def reset(self):
        self.s = State.IDLE
        self.t = 0.0

    def grip_target(self):
        """回傳當前階段應用的爪力 + 目標閉合角."""
        p = self.p
        if self.s in (State.DESCEND, State.GRAB):
            return p.grip_weak, p.claw_close_deg
        if self.s in (State.LIFT, State.HOLD, State.CARRY):
            return p.grip_strong, p.claw_close_deg
        if self.s == State.DROP:
            return 0.0, p.claw_open_deg
        return 0.0, p.claw_open_deg

    def step(self, dt, cable_z, at_top=False, at_target=False, btn_grab=False):
        """外部呼叫: 推進狀態. 回傳放槍事件 bool."""
        self.t += dt
        p = self.p
        if self.s == State.IDLE and btn_grab:
            self._go(State.AIM)
        elif self.s == State.AIM and at_target:
            self._go(State.DESCEND)
        elif self.s == State.DESCEND and cable_z >= p.cable_max * 0.98:
            self._go(State.GRAB)
        elif self.s == State.GRAB and self.t > 0.6:
            self._go(State.LIFT)
        elif self.s == State.LIFT and at_top:
            self._go(State.HOLD)
        elif self.s == State.HOLD and self.t > 0.4:
            self._go(State.CARRY)
        elif self.s == State.CARRY and at_target:
            self._go(State.DROP)
        elif self.s == State.DROP and self.t > 0.8:
            self._go(State.DONE)
        # 途中放槍: 上升/搬送段隨機觸發
        if self.s in (State.LIFT, State.CARRY):
            if random.random() < p.release_prob * dt:
                self._go(State.DROP)
                return True
        return False

    def to_grab(self):
        """鋼索被娃娃頂住時由外部強制轉抓取."""
        if self.s == State.DESCEND:
            self._go(State.GRAB)

    def to_hold(self):
        """上升卡住時由外部強制進入保持 (接受半吊現實)."""
        if self.s == State.LIFT:
            self._go(State.HOLD)

    def _go(self, ns):
        self.s = ns
        self.t = 0.0
