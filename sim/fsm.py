"""真實娃娃機爪力與動作有限狀態機 (FSM).

完整還原台灣三爪檯與日本 UFO 雙爪機台流程：
  IDLE      : 玩家操作天車移動與甩爪，爪子保持張開
  DESCEND   : 爪子保持「張開」下降；支援「二收」(下降中再按 Space 立即收爪) 與觸底/撞物感應
  GRAB      : 底部收爪 (一段爪力 grip_grab，按 claw_close_speed 平滑閉合)
  LIFT      : 回捲鋼索上升；初始保持一段爪力，起吊超過 stage2_height (或觸頂) 後切換二段爪力 (grip_hold)
              非保夾狀態且高於 release_height 時，按 release_prob 觸發途中放槍
  HOLD      : 觸頂微震 (top_jolt) + 短暫穩定
  CARRY     : 天車自動開回洞口 (台灣檯) 或待機角 (日系練台)，維持二段爪力 (或保夾強爪)
  DROP      : 抵達目標後開爪放落並等待獎品掉落出貨區
  DONE      : 本局計分完成 (不自動重置商品，支援多爪攻略)
"""
from __future__ import annotations

from enum import Enum, auto
import random
from typing import Tuple

from sim.params import ClawParams


class State(Enum):
    IDLE = auto()
    DESCEND = auto()
    GRAB = auto()
    LIFT = auto()
    HOLD = auto()
    CARRY = auto()
    DROP = auto()
    DONE = auto()


STATE_LABELS = {
    State.IDLE: "待機瞄準 (可移動/甩爪)",
    State.DESCEND: "下爪中 (再按 Space 可二收)",
    State.GRAB: "一段抓取中",
    State.LIFT: "上升起吊中",
    State.HOLD: "觸頂切換",
    State.CARRY: "自動回洞口",
    State.DROP: "開爪放落",
    State.DONE: "本局結算",
}


class ClawFSM:
    def __init__(self, p: ClawParams, rng: random.Random | None = None):
        self.p = p
        self.rng = rng or random.Random()
        self.s = State.IDLE
        self.t = 0.0

        # 本局過程狀態追蹤
        self.grab_start_z = 0.0         # 開始收爪時的鋼索深度 (用來計算已起吊高度)
        self.stage2_active = False      # 是否已切換至二段弱爪力
        self.pity_active = False        # 本局是否處於保夾模式
        self.midair_grab_used = False   # 本局是否使用了二收 (空中收爪)
        self.midair_released = False    # 本局是否發生途中放槍
        self.top_jolt_pending = False   # 觸頂瞬間觸發一次微震脈衝 (由 engine 消費)
        self.inward_toss_pending = False  # 切二段瞬間觸發一次內丟脈衝 (由 engine 消費)

    def reset(self) -> None:
        self.s = State.IDLE
        self.t = 0.0
        self.grab_start_z = 0.0
        self.stage2_active = False
        self.pity_active = False
        self.midair_grab_used = False
        self.midair_released = False
        self.top_jolt_pending = False
        self.inward_toss_pending = False

    def is_player_movable(self) -> bool:
        """真實機台僅在待機階段允許玩家移動天車 (下爪後鎖定水平移動)."""
        return self.s == State.IDLE

    def active_grip_force(self) -> float:
        """回傳當前應該施加的指尖有效爪力 (N)."""
        p = self.p
        if self.s == State.GRAB:
            return p.pity_grip if self.pity_active else p.grip_grab
        if self.s in (State.LIFT, State.HOLD, State.CARRY):
            if self.pity_active:
                return p.pity_grip
            return p.grip_hold if self.stage2_active else p.grip_grab
        # IDLE / DESCEND / DROP / DONE: 維持張開所需的輕柔伺服力道即可
        return 3.5

    def grip_target(self) -> Tuple[float, float]:
        """回傳 (指尖力 N, 目標開合角 deg)."""
        p = self.p
        force = self.active_grip_force()
        if self.s in (State.GRAB, State.LIFT, State.HOLD, State.CARRY):
            return force, p.claw_close_deg
        return force, p.claw_open_deg

    def begin_grab(self, cable_z: float, midair: bool = False) -> None:
        """由觸底感應、最長繩長或玩家二收觸發轉入 GRAB."""
        if self.s == State.DESCEND:
            self.grab_start_z = max(0.0, float(cable_z))
            self.midair_grab_used = midair
            self._go(State.GRAB)

    def force_hold(self) -> None:
        """上升超時 (例: 卡在桿或盒縫) 時強制進入 HOLD 繼續流程."""
        if self.s == State.LIFT:
            if not self.pity_active:
                self.stage2_active = True
            self._go(State.HOLD)

    def step(
        self,
        dt: float,
        cable_z: float,
        at_top: bool = False,
        at_carry_target: bool = False,
        btn_grab_edge: bool = False,
        pity_ready: bool = False,
        claw_closed_enough: bool = False,
        carry_enabled: bool = True,
    ) -> bool:
        """推進 FSM 一步。回傳本步是否觸發「途中放槍」。"""
        self.t += dt
        p = self.p
        released = False

        if self.s == State.IDLE:
            if btn_grab_edge:
                self.pity_active = bool(p.pity_enabled and pity_ready)
                self.stage2_active = False
                self.midair_grab_used = False
                self.midair_released = False
                self.top_jolt_pending = False
                self.inward_toss_pending = False
                self._go(State.DESCEND)

        elif self.s == State.DESCEND:
            # 二收 (空中收爪): 下爪超過 0.16s 防連點後再按 Space 立即收爪
            if btn_grab_edge and p.allow_midair_grab and self.t >= 0.16:
                self.begin_grab(cable_z, midair=True)
            elif cable_z >= p.cable_max * 0.985 or self.t >= 4.5:
                self.begin_grab(cable_z, midair=False)

        elif self.s == State.GRAB:
            # 等待爪子依 claw_close_speed 閉合並吃緊物件
            close_time = abs(p.claw_close_deg - p.claw_open_deg) / max(20.0, p.claw_close_speed)
            min_wait = max(0.45, min(1.35, close_time + 0.25))
            if (claw_closed_enough and self.t >= 0.45) or self.t >= min_wait:
                self._go(State.LIFT)

        elif self.s == State.LIFT:
            lifted = max(0.0, self.grab_start_z - cable_z)
            # 台灣機台核心特性: 上升超過 stage2_height 時由一段抓力切為二段弱爪力
            if not self.pity_active and not self.stage2_active and lifted >= p.stage2_height:
                self.stage2_active = True
                if p.inward_toss > 0.01:
                    self.inward_toss_pending = True

            # 途中放槍判定 (僅高於 release_height 且非保夾時)
            if (
                not self.pity_active
                and p.release_prob > 0.0
                and lifted >= p.release_height
                and self.rng.random() < p.release_prob * dt
            ):
                self.midair_released = True
                self._go(State.DROP)
                return True

            if at_top or self.t >= 4.2:
                if not self.pity_active:
                    self.stage2_active = True
                    if p.top_jolt > 0.01:
                        self.top_jolt_pending = True
                self._go(State.HOLD)

        elif self.s == State.HOLD:
            if self.t >= 0.30:
                if carry_enabled:
                    self._go(State.CARRY)
                else:
                    self._go(State.DROP)

        elif self.s == State.CARRY:
            # 運送途中若非保夾亦可能放槍 (較低機率)
            if (
                not self.pity_active
                and p.release_prob > 0.0
                and self.rng.random() < p.release_prob * 0.5 * dt
            ):
                self.midair_released = True
                self._go(State.DROP)
                return True
            if at_carry_target or self.t >= 5.5:
                self._go(State.DROP)

        elif self.s == State.DROP:
            # 等待開爪 + 讓獎品有充分時間掉進洞口光眼
            if self.t >= 1.15:
                self._go(State.DONE)

        return released

    def status_text(self) -> str:
        base = STATE_LABELS.get(self.s, self.s.name)
        tags = []
        if self.pity_active and self.s != State.IDLE:
            tags.append("保夾!")
        elif self.stage2_active and self.s in (State.LIFT, State.HOLD, State.CARRY):
            tags.append("二段弱爪")
        if self.midair_grab_used and self.s in (State.GRAB, State.LIFT):
            tags.append("二收")
        if self.midair_released and self.s in (State.DROP, State.DONE):
            tags.append("途中放槍!")
        return f"{base} [{'/'.join(tags)}]" if tags else base

    def _go(self, ns: State) -> None:
        self.s = ns
        self.t = 0.0
