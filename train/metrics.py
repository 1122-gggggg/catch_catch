"""訓練遙測與保夾統計: 出貨率 / 投幣數 / 保夾進度 / 甩幅 / 落點誤差."""
from __future__ import annotations

import math
from typing import Dict, List, Tuple


class Metrics:
    def __init__(self, hole_xy: Tuple[float, float] = (-0.265, -0.225), coin_price: int = 10):
        self.hole = hole_xy
        self.coin_price = coin_price
        self.tries = 0
        self.wins = 0
        self.consec_miss = 0
        self.last_event = "尚未開始"
        self.hist: List[Dict[str, float | bool | str]] = []

    def reset(self) -> None:
        self.tries = 0
        self.wins = 0
        self.consec_miss = 0
        self.last_event = "已重置"
        self.hist.clear()

    def score_try(
        self,
        toy_xy: Tuple[float, float],
        win: bool,
        max_swing_deg: float = 0.0,
        won_names: List[str] | None = None,
        note: str = "",
    ) -> float:
        self.tries += 1
        if win:
            self.wins += 1
            self.consec_miss = 0
        else:
            self.consec_miss += 1
        err = math.dist(toy_xy, self.hole)
        label = f"出貨! ({','.join(won_names)})" if win and won_names else ("出貨!" if win else "未出貨")
        if note:
            label = f"{label} [{note}]"
        self.last_event = label
        self.hist.append({
            "try": self.tries,
            "err": err,
            "win": win,
            "max_swing_deg": max_swing_deg,
            "label": label,
        })
        return err

    @property
    def win_rate(self) -> float:
        return self.wins / max(1, self.tries)

    @property
    def total_spent(self) -> int:
        return self.tries * self.coin_price

    def report(self) -> str:
        errs = [float(h["err"]) for h in self.hist]
        avg_err = sum(errs) / len(errs) if errs else 0.0
        swings = [float(h["max_swing_deg"]) for h in self.hist]
        avg_sw = sum(swings) / len(swings) if swings else 0.0
        return (
            f"tries={self.tries} wins={self.wins} rate={100 * self.win_rate:.1f}% "
            f"spent=${self.total_spent} consec_miss={self.consec_miss} "
            f"avg_err={avg_err:.3f}m avg_swing={avg_sw:.1f}deg"
        )
