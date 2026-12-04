"""玩家存檔與獎品收藏系統 (save/profile.json).

保存一般玩家遊戲進度：模擬代幣餘額、累計出貨數、勝率、獎品收藏櫃與個人偏好設定。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from typing import Dict, List


PRIZE_LABELS: Dict[str, str] = {
    "plush_bear": "焦糖棕熊娃娃",
    "plush_bunny": "粉紅長耳兔娃娃",
    "box_std0": "藍色限定公仔盒",
    "box_std1": "黃金一番賞公仔盒",
    "box_mini": "薄荷盲盒",
    "box_near": "藍封標準公仔盒",
    "box_long": "珊瑚長盒公仔",
    "box_mid": "金標橫向公仔盒",
    "box_back": "紫封特獎公仔盒",
    "yabox0": "山崩珊瑚盒",
    "yabox1": "山崩藍盒",
    "yabox2": "山崩金盒",
    "yabox3": "山崩薄荷盒",
    "yabox4": "山崩紫盒",
    "yabox5": "山崩頂冠金盒",
    "yabox6": "山崩前鋒盒",
    "bridge_box": "日版橋式景品盒",
    "mae_box": "日版前落景品盒",
    "hook_prize": "日版掛環景品盒",
}


def prize_display_name(body_name: str) -> str:
    return PRIZE_LABELS.get(body_name, body_name)


@dataclass
class PlayerProfile:
    coins: int = 500
    total_tries: int = 0
    total_wins: int = 0
    total_spent: int = 0
    sound_enabled: bool = True
    timer_enabled: bool = False
    last_machine: str = "ufo"
    last_preset: str = "standard"
    collection: Dict[str, int] = field(default_factory=dict)
    recent_history: List[str] = field(default_factory=list)

    @property
    def win_rate(self) -> float:
        return 100.0 * self.total_wins / max(1, self.total_tries)

    def spend_coin(self, price: int = 10) -> bool:
        if self.coins < price:
            # 餘額不足時自動免費補充體驗幣，不打斷一般玩家興致
            self.coins += 500
        self.coins -= price
        self.total_spent += price
        return True

    def add_free_coins(self, amount: int = 500) -> None:
        self.coins += amount

    def record_result(
        self,
        machine: str,
        win: bool,
        won_bodies: List[str],
        swing_deg: float,
        note: str = "",
    ) -> None:
        self.total_tries += 1
        if win:
            self.total_wins += 1
            names = []
            for b in won_bodies:
                label = prize_display_name(b)
                names.append(label)
                self.collection[label] = self.collection.get(label, 0) + 1
            tag = f" [{note}]" if note else ""
            entry = f"🎉 [{machine}] 出貨! {'+'.join(names)}{tag}"
        else:
            tag = f" [{note}]" if note else ""
            entry = f"• [{machine}] 未出貨 (甩幅 {swing_deg:.0f}°){tag}"
        self.recent_history.insert(0, entry)
        self.recent_history = self.recent_history[:30]

    def clear_stats(self) -> None:
        self.total_tries = 0
        self.total_wins = 0
        self.total_spent = 0
        self.coins = 500
        self.collection.clear()
        self.recent_history.clear()

    def save(self, path: str) -> None:
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(asdict(self), f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    @classmethod
    def load(cls, path: str) -> "PlayerProfile":
        if not os.path.exists(path):
            return cls()
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
            return cls(**valid)
        except Exception:
            return cls()
