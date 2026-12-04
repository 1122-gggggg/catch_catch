"""全部可調參數: 對應 8 組機台特性. 一處改, 全模擬生效."""
from dataclasses import dataclass, field

@dataclass
class ClawParams:
    # --- 一段/二段爪力 (N, 對應 actuator forcerange) + 途中放槍率 ---
    grip_weak: float = 1.2        # 一段爪力: 下降抓取時
    grip_strong: float = 2.8      # 二段爪力: 頂部上升時
    release_prob: float = 0.05    # 途中放槍機率 / 每秒
    release_height: float = 0.45  # 超過此高度才允許放槍判定
    # --- 天車移動速度 / 急停加速度 ---
    gantry_vel: float = 0.35      # m/s
    gantry_accel: float = 1.5     # m/s^2
    estop_decel: float = 6.0      # 急停減速度 (越大越會甩爪/滑娃)
    # --- 鋼索 / 甩爪 ---
    cable_max: float = 0.55       # 最大繩長 m
    cable_speed: float = 0.30    # 下放速度 m/s
    swing_damping: float = 0.05  # 越小晃越久 (甩爪幅度)
    # --- 爪套摩擦 ---
    claw_friction: float = 1.0    # 矽膠套 mu (新套~1.1, 舊化~0.4)
    # --- 商品 ---
    toy_mass: float = 0.20        # kg (randomize 時取範圍)
    toy_mass_range: tuple = (0.08, 0.35)
    com_offset: float = 0.015     # 重心偏移 m
    # --- 洞口 / 擋板 / 斜坡 ---
    hole_xy: tuple = (0.28, 0.19)
    baffle_height: float = 0.06
    baffle_x: float = 0.15
    ramp_tilt: float = 15.0       # 度
    floor_z: float = 0.10         # 洞口高度
    # --- 保夾機制 (台灣檯標配) ---
    pity_enabled: bool = True
    pity_after: int = 8           # 連續 miss 此次數後保夾
    pity_grip: float = 4.5        # 保夾爪力 N
    # --- 爪子閉合 ---
    claw_open_deg: float = -5.0
    claw_close_deg: float = 42.0
    claw_close_speed: float = 120.0  # deg/s (sim 端限速)

DEFAULT = ClawParams()

# domain randomization 預設 (技術訓練用: 每局抽一組)
RANDOMIZE = {
    "grip_weak": (0.6, 1.8),
    "grip_strong": (1.5, 3.5),
    "claw_friction": (0.35, 1.15),
    "toy_mass": (0.08, 0.35),
    "swing_damping": (0.01, 0.15),
    "estop_decel": (3.0, 9.0),
}
