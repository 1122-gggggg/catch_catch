"""真實夾娃娃機完整可調參數系統 (對應 8 大類機台特性 + 台灣/日本實戰預設檔).

單位皆採 SI 制，並直接映射到 MuJoCo 物理引擎：
- 爪力 (N): 以指尖有效夾持力為單位，由 engine 按力臂換算為關節力矩 (N·m)
- 一段爪力 (grip_grab): 底部抓取與初始起吊力道 (台灣機台通常較強，負責「抓起來」)
- 二段爪力 (grip_hold): 上升至切換高度或觸頂後的保持力道 (台灣機台通常調弱，造成滑落/內丟)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import random
from typing import Dict, Tuple


@dataclass
class ClawParams:
    # 1. 一段/二段爪力 + 途中放槍 + 觸頂微震
    grip_grab: float = 2.55         # 一段爪力 (指尖有效力 N: 抓取 + 初始起吊)
    grip_hold: float = 0.50         # 二段爪力 (指尖有效力 N: 上升轉弱/觸頂保持, 會對抗回彈彈簧而鬆脫)
    claw_bias: float = 0.0          # 左右/單爪偏力 (-0.4~+0.4, 模擬歪爪或日系雙爪不均)
    stage2_height: float = 0.16     # 離地起吊超過此高度(m)切二段爪力 (>=0.55 等同觸頂才切)
    top_jolt: float = 0.22          # 觸頂微震強度 (0=無, 0.3=明顯抖落弱夾)
    release_prob: float = 0.04      # 途中放槍率 (每秒機率, 僅高於 release_height 且非保夾時生效)
    release_height: float = 0.22    # 超過此起吊高度(m)才允許放槍判定

    # 2. 天車移動速度 / 加速度 / 急停減速度
    gantry_vel: float = 0.38        # 天車極速 (m/s)
    gantry_accel: float = 2.8       # 啟動加速度 (m/s^2)
    gantry_decel: float = 4.5       # 放開搖桿自然煞車減速度 (m/s^2)
    estop_decel: float = 9.5        # 急停/反向甩爪減速度 (m/s^2, 越大甩幅越猛)

    # 3. 鋼索長度 / 下放速度 / 甩爪阻尼
    cable_max: float = 0.48         # 最大下放繩長 (m, 對應下限微動開關; 越小越防摸底)
    cable_speed: float = 0.34       # 下放速度 (m/s)
    cable_lift_speed: float = 0.30  # 上升回捲速度 (m/s)
    swing_damping: float = 0.003    # 擺錘阻尼 (越小越會甩: 0.001 狂甩 ~ 0.025 防甩片)

    # 4. 爪套摩擦係數
    claw_friction: float = 0.95     # 矽膠爪套摩擦 mu (新套 ~1.15, 正常 ~0.9, 舊化打滑 ~0.35)

    # 5. 商品重量 / 重心偏移
    toy_mass_scale: float = 1.0     # 商品整體重量倍率 (0.5 輕 ~ 2.0 磚頭盒)
    com_offset: float = 0.015       # 公仔盒偏心重心偏移量 (m, 0=均勻, 0.03=極端偏重)

    # 6. 洞口 / 擋板 / 場地摩擦 / 斜坡
    baffle_height: float = 0.065    # 透明擋板高度 (m, 0.00 無擋板 ~ 0.18 高擋板)
    floor_friction: float = 0.55    # 台面摩擦 (0.25 滑鐵板 ~ 0.95 防滑墊)
    ramp_tilt: float = 0.0          # 場地斜坡傾角 (度: 正值往洞口滑, 負值往內退)
    bridge_gap: float = 0.132       # 日系橋渡し雙桿內距 (m, 僅 bridge 機台生效)

    # 7. 爪子張開/閉合角度與速度
    claw_open_deg: float = -26.0    # 張開角 (負值越張開)
    claw_close_deg: float = 14.0    # 閉合角 (正值越收緊)
    claw_close_speed: float = 105.0 # 閉合角速度 (deg/s, 越慢越吃時機/慢收)

    # 8. 台灣檯保夾機制 & 訓練設定
    pity_enabled: bool = True
    pity_after: int = 8             # 連續未出貨此次數後啟動保夾 (例: 80元保夾 = 8次)
    pity_grip: float = 4.6          # 保夾爪力 (N, 全程強爪不放槍)
    allow_midair_grab: bool = True  # 允許二收 (下爪途中再按 Space 立即收爪)
    aim_assist: bool = True         # 顯示地面垂直瞄準十字輔助線 (訓練模式)

    # 9. 台主防禦機關 (高難度技術訓練專用!)
    anti_swing: float = 0.0         # 防甩片強度 (0.0=無防甩片自由甩±42° ~ 1.0=重度防甩片鎖至±6°)
    chute_cord: bool = False        # 洞口彈力繩 / 門檻橫桿 (跨過洞口中段, 碰撞會彈回檯面!)
    chute_cord_height: float = 0.055  # 彈力繩高於檯面高度 (m, 預設 5.5cm)
    inward_toss: float = 0.0        # 內丟傾向 (0.0=無 ~ 1.0=強內丟, 觸頂/切二段時往機台內側微拉)
    claw_spin: float = 0.25         # 鋼索自然轉爪 (0.0=固定角度 ~ 1.0=下爪/上升時明顯旋轉, 練看爪角!)

    # 相容舊欄位別名 (供既有腳本/測試讀取)
    @property
    def grip_weak(self) -> float:
        return self.grip_hold

    @grip_weak.setter
    def grip_weak(self, v: float) -> None:
        self.grip_hold = float(v)

    @property
    def grip_strong(self) -> float:
        return self.grip_grab

    @grip_strong.setter
    def grip_strong(self, v: float) -> None:
        self.grip_grab = float(v)

    def copy(self) -> "ClawParams":
        return ClawParams(**asdict(self))

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, s: str) -> "ClawParams":
        data = json.loads(s)
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


DEFAULT = ClawParams()

# 實戰台主預設檔 (可直接從 UI 或 CLI --preset 切換)
PRESETS: Dict[str, Tuple[str, Dict[str, float | int | bool]]] = {
    "standard": (
        "台灣標準技術台",
        dict(
            grip_grab=2.55, grip_hold=0.50, stage2_height=0.16, top_jolt=0.22,
            release_prob=0.04, gantry_vel=0.38, gantry_accel=2.8, estop_decel=9.5,
            swing_damping=0.003, claw_friction=0.82, baffle_height=0.065,
            floor_friction=0.55, claw_close_speed=100.0, pity_after=8, pity_grip=4.6,
            anti_swing=0.0, chute_cord=False, inward_toss=0.15, claw_spin=0.25, ramp_tilt=0.0,
        ),
    ),
    "kind": (
        "良心新手台 (好抓練習)",
        dict(
            grip_grab=3.60, grip_hold=1.95, stage2_height=0.40, top_jolt=0.04,
            release_prob=0.0, gantry_vel=0.34, gantry_accel=2.4, estop_decel=7.0,
            swing_damping=0.006, claw_friction=1.05, baffle_height=0.035,
            floor_friction=0.45, claw_close_speed=115.0, pity_after=5, pity_grip=5.2,
            anti_swing=0.0, chute_cord=False, inward_toss=0.0, claw_spin=0.0, ramp_tilt=0.0,
        ),
    ),
    "anti_whip": (
        "防甩高擋技術台 (含防甩片+彈力繩)",
        dict(
            grip_grab=2.50, grip_hold=0.42, stage2_height=0.14, top_jolt=0.25,
            release_prob=0.05, gantry_vel=0.38, gantry_accel=2.8, estop_decel=9.5,
            swing_damping=0.004, claw_friction=0.72, baffle_height=0.100,
            floor_friction=0.65, claw_close_speed=95.0, pity_after=10, pity_grip=4.5,
            anti_swing=0.75, chute_cord=True, chute_cord_height=0.055,
            inward_toss=0.45, claw_spin=0.45, ramp_tilt=-1.5,
        ),
    ),
    "hell": (
        "台灣惡魔魔鬼台 (重防甩+摸摸+內丟)",
        dict(
            grip_grab=1.55, grip_hold=0.25, stage2_height=0.08, top_jolt=0.35,
            release_prob=0.14, gantry_vel=0.42, gantry_accel=3.4, estop_decel=11.0,
            swing_damping=0.005, claw_friction=0.40, baffle_height=0.125,
            floor_friction=0.80, claw_close_speed=75.0, pity_after=15, pity_grip=4.2,
            anti_swing=0.90, chute_cord=True, chute_cord_height=0.065,
            inward_toss=0.75, claw_spin=0.65, ramp_tilt=-3.0,
        ),
    ),
    "whip": (
        "甩爪專練台 (無防甩極低阻尼)",
        dict(
            grip_grab=2.70, grip_hold=0.48, stage2_height=0.18, top_jolt=0.20,
            release_prob=0.02, gantry_vel=0.46, gantry_accel=4.0, estop_decel=14.0,
            swing_damping=0.0012, claw_friction=0.85, baffle_height=0.07,
            floor_friction=0.40, claw_close_speed=110.0, pity_after=10, pity_grip=4.6,
            anti_swing=0.0, chute_cord=False, inward_toss=0.0, claw_spin=0.20, ramp_tilt=0.0,
        ),
    ),
    "jp_ufo": (
        "日系 UFO 雙爪標準設定",
        dict(
            grip_grab=2.10, grip_hold=1.05, claw_bias=0.08, stage2_height=0.35, top_jolt=0.05,
            release_prob=0.0, gantry_vel=0.32, gantry_accel=2.2, estop_decel=5.5,
            swing_damping=0.015, claw_friction=0.60, baffle_height=0.0,
            floor_friction=0.55, claw_open_deg=-28.0, claw_close_deg=12.0,
            claw_close_speed=85.0, pity_enabled=False,
            anti_swing=0.50, chute_cord=False, inward_toss=0.0, claw_spin=0.0, ramp_tilt=0.0,
        ),
    ),
}

# Domain randomization 範圍 (技術適應力訓練)
RANDOMIZE = {
    "grip_grab": (1.5, 3.6),
    "grip_hold": (0.25, 1.5),
    "claw_bias": (-0.25, 0.25),
    "stage2_height": (0.08, 0.35),
    "release_prob": (0.0, 0.12),
    "gantry_vel": (0.28, 0.48),
    "estop_decel": (5.5, 13.5),
    "swing_damping": (0.0012, 0.014),
    "claw_friction": (0.38, 1.05),
    "toy_mass_scale": (0.75, 1.45),
    "com_offset": (0.0, 0.028),
    "baffle_height": (0.02, 0.12),
    "floor_friction": (0.30, 0.85),
    "claw_close_speed": (65.0, 140.0),
    "anti_swing": (0.0, 0.85),
    "inward_toss": (0.0, 0.65),
    "claw_spin": (0.0, 0.60),
}


def apply_preset(p: ClawParams, preset_name: str) -> ClawParams:
    if preset_name not in PRESETS:
        raise KeyError(f"Unknown preset: {preset_name}")
    _, overrides = PRESETS[preset_name]
    for k, v in overrides.items():
        setattr(p, k, v)
    return p


def randomize_params(p: ClawParams, rng: random.Random | None = None) -> ClawParams:
    r = rng or random
    for k, (lo, hi) in RANDOMIZE.items():
        setattr(p, k, r.uniform(lo, hi))
    # 保持合理關係: 一段通常 >= 二段
    if p.grip_hold > p.grip_grab:
        p.grip_grab, p.grip_hold = p.grip_hold, p.grip_grab
    return p
