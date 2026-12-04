"""真實夾娃娃機 MJCF 物理模型生成器 (6 種實戰機台).

修正並徹底升級原型模型：
- 真實台灣機台比例 (內空間 76x68x90cm)，含真實開孔洞口 + 可調 L 型透明擋板 + 實體碰撞玻璃牆
- 真實天車高度：待機時爪尖離地 29cm，動態鋼索 (<tendon>) 隨伸縮與擺動真實拉長
- 真實甩爪擺錘：移除過大 armature 與過阻尼，呈現真實單擺週期 T = 2*pi*sqrt(L/g)
- 100% 數學對稱 120° 折彎台灣三爪 (含矽膠爪套) 與日系 UFO 180° 雙爪 (含內勾爪尖)
- 多樣真實商品：複合軟接觸絨毛娃娃、偏心重心標準公仔盒/長盒、山崩盒堆、橋式橫盒、前落盒、掛環景品
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Dict, List, Tuple

from sim.params import ClawParams


@dataclass(frozen=True)
class MachineSpec:
    key: str
    label: str
    claw_type: str              # "3prong" | "2prong"
    mode: str                   # "chute" (台灣洞口出貨) | "drop" (日系掉落判定)
    carry_xy: Tuple[float, float]
    auto_pick_xy: Tuple[float, float]
    prize_bodies: Tuple[str, ...]
    win_z_threshold: float
    chute_bounds: Tuple[float, float, float, float] | None  # (xmin, xmax, ymin, ymax)
    default_preset: str
    default_cam: str
    xml_filename: str


MACHINES: Dict[str, MachineSpec] = {
    "ufo": MachineSpec(
        key="ufo",
        label="台灣三爪綜合台 (娃娃+公仔盒)",
        claw_type="3prong",
        mode="chute",
        carry_xy=(-0.265, -0.225),
        auto_pick_xy=(0.06, -0.02),
        prize_bodies=("plush_bear", "plush_bunny", "box_std0", "box_std1", "box_mini"),
        win_z_threshold=0.175,
        chute_bounds=(-0.39, -0.145, -0.35, -0.105),
        default_preset="standard",
        default_cam="front",
        xml_filename="claw_machine.xml",
    ),
    "box": MachineSpec(
        key="box",
        label="台灣公仔盒技術台 (標準盒/長盒)",
        claw_type="3prong",
        mode="chute",
        carry_xy=(-0.265, -0.225),
        auto_pick_xy=(-0.03, -0.14),
        prize_bodies=("box_near", "box_long", "box_mid", "box_back"),
        win_z_threshold=0.175,
        chute_bounds=(-0.39, -0.145, -0.35, -0.105),
        default_preset="standard",
        default_cam="front",
        xml_filename="box.xml",
    ),
    "yama": MachineSpec(
        key="yama",
        label="台灣山崩台 (盒堆連鎖崩落)",
        claw_type="3prong",
        mode="chute",
        carry_xy=(-0.265, -0.225),
        auto_pick_xy=(-0.04, -0.04),
        prize_bodies=("yabox0", "yabox1", "yabox2", "yabox3", "yabox4", "yabox5", "yabox6"),
        win_z_threshold=0.175,
        chute_bounds=(-0.39, -0.145, -0.35, -0.105),
        default_preset="standard",
        default_cam="front",
        xml_filename="yama.xml",
    ),
    "bridge": MachineSpec(
        key="bridge",
        label="日本 UFO 雙爪橋渡し (Bridge)",
        claw_type="2prong",
        mode="drop",
        carry_xy=(-0.26, -0.22),
        auto_pick_xy=(0.045, 0.055),
        prize_bodies=("bridge_box",),
        win_z_threshold=0.16,
        chute_bounds=None,
        default_preset="jp_ufo",
        default_cam="front",
        xml_filename="bridge.xml",
    ),
    "mae": MachineSpec(
        key="mae",
        label="日本 UFO 雙爪前落とし (前落)",
        claw_type="2prong",
        mode="drop",
        carry_xy=(-0.26, -0.22),
        auto_pick_xy=(0.0, 0.03),
        prize_bodies=("mae_box",),
        win_z_threshold=0.18,
        chute_bounds=None,
        default_preset="jp_ufo",
        default_cam="side",
        xml_filename="maetoshi.xml",
    ),
    "hook": MachineSpec(
        key="hook",
        label="日本 UFO 雙爪 D-環掛鉤台 (Hook)",
        claw_type="2prong",
        mode="drop",
        carry_xy=(-0.26, -0.22),
        auto_pick_xy=(0.0, 0.005),
        prize_bodies=("hook_prize",),
        win_z_threshold=0.16,
        chute_bounds=None,
        default_preset="jp_ufo",
        default_cam="side",
        xml_filename="hook.xml",
    ),
}

# 力臂常數 (m): 爪關節轉軸到指尖的有效距離, 用於 指尖力(N) <-> 關節力矩(N·m) 換算
CLAW_LEVER_ARM = 0.130


def _assets_xml() -> str:
    return """  <asset>
    <texture name="grid_tex" type="2d" builtin="checker" width="512" height="512"
             rgb1="0.20 0.22 0.26" rgb2="0.25 0.27 0.32" mark="edge" markrgb="0.33 0.36 0.42"/>
    <texture name="wood_tex" type="2d" builtin="flat" width="64" height="64" rgb1="0.88 0.72 0.42"/>
    <texture name="sky_tex" type="skybox" builtin="gradient" width="256" height="256"
             rgb1="0.14 0.17 0.24" rgb2="0.05 0.06 0.09"/>

    <material name="playfield_mat" texture="grid_tex" texrepeat="6 5" reflectance="0.08"/>
    <material name="cabinet_dark" rgba="0.12 0.13 0.17 1" specular="0.3" shininess="0.3"/>
    <material name="cabinet_accent" rgba="0.88 0.22 0.26 1" specular="0.4" shininess="0.4"/>
    <material name="frame_alu" rgba="0.72 0.75 0.80 1" specular="0.8" shininess="0.7"/>
    <material name="chrome" rgba="0.82 0.85 0.89 1" specular="0.9" shininess="0.85"/>
    <material name="led_bar" rgba="1.0 0.97 0.88 1" emission="0.9"/>
    <material name="glass_front" rgba="0.85 0.94 1.0 0.05"/>
    <material name="glass_side" rgba="0.78 0.90 1.0 0.11"/>
    <material name="glass_back" rgba="0.14 0.18 0.26 0.85"/>
    <material name="baffle_acrylic" rgba="0.55 0.88 1.0 0.32"/>
    <material name="baffle_trim" rgba="1.0 0.65 0.12 0.95"/>
    <material name="anti_swing_flap" rgba="0.96 0.28 0.14 0.72"/>
    <material name="cord_neon" rgba="1.0 0.22 0.62 0.96" emission="0.25"/>
    <material name="chute_dark" rgba="0.07 0.08 0.10 1"/>
    <material name="sensor_glow" rgba="0.15 0.95 0.45 0.85" emission="0.7"/>
    <material name="gantry_body" rgba="0.18 0.20 0.26 1" specular="0.5"/>
    <material name="gantry_yellow" rgba="0.96 0.76 0.15 1"/>
    <material name="tipmat" rgba="0.95 0.24 0.18 1" specular="0.2" shininess="0.2"/>
    <material name="bar_silicone" rgba="0.92 0.42 0.18 1" specular="0.15"/>
    <material name="shelf_acrylic" rgba="0.82 0.92 1.0 0.45"/>

    <!-- 商品材質 -->
    <material name="plush_bear" rgba="0.78 0.52 0.32 1" specular="0.05"/>
    <material name="plush_belly" rgba="0.95 0.85 0.72 1" specular="0.05"/>
    <material name="plush_pink" rgba="0.96 0.62 0.74 1" specular="0.05"/>
    <material name="plush_white" rgba="0.97 0.96 0.95 1" specular="0.05"/>
    <material name="box_blue" rgba="0.22 0.56 0.90 1" specular="0.25"/>
    <material name="box_gold" rgba="0.94 0.72 0.22 1" specular="0.25"/>
    <material name="box_coral" rgba="0.92 0.36 0.34 1" specular="0.25"/>
    <material name="box_mint" rgba="0.28 0.78 0.58 1" specular="0.25"/>
    <material name="box_purple" rgba="0.62 0.42 0.88 1" specular="0.25"/>
    <material name="box_stripe" rgba="0.98 0.98 0.96 1"/>
    <material name="ring_gold" rgba="0.96 0.80 0.22 1" specular="0.8" shininess="0.6"/>
  </asset>"""


def _cabinet_shell_xml(include_chute_pedestal: bool = True) -> str:
    """機台外框、燈條、真實碰撞玻璃四壁 (玻璃不阻擋視線但真實碰撞獎品)."""
    pedestal = ""
    if include_chute_pedestal:
        pedestal = """      <!-- 底座圍板 (左前角預留洞口取物視窗，僅台灣洞口機台顯示) -->
      <geom name="base_right" type="box" size="0.265 0.34 0.11" pos="0.115 0 0.11" material="cabinet_dark" contype="0" conaffinity="0"/>
      <geom name="base_back_l" type="box" size="0.115 0.225 0.11" pos="-0.265 0.115 0.11" material="cabinet_dark" contype="0" conaffinity="0"/>"""
    return f"""    <!-- 機台外框與玻璃 (真實碰撞 contype=1 conaffinity=3) -->
    <body name="cabinet_shell" pos="0 0 0">
      <!-- 四角鋁擠柱 (前兩柱採細邊設計, 45° 側視角不遮擋視線) -->
      <geom name="post_fl" type="box" size="0.008 0.008 0.46" pos="-0.392 -0.352 0.46" material="frame_alu" contype="0" conaffinity="0"/>
      <geom name="post_fr" type="box" size="0.008 0.008 0.46" pos="0.392 -0.352 0.46" material="frame_alu" contype="0" conaffinity="0"/>
      <geom name="post_bl" type="box" size="0.015 0.015 0.46" pos="-0.395 0.355 0.46" material="frame_alu" contype="0" conaffinity="0"/>
      <geom name="post_br" type="box" size="0.015 0.015 0.46" pos="0.395 0.355 0.46" material="frame_alu" contype="0" conaffinity="0"/>

      <!-- 頂框與內部 LED 燈條 -->
      <geom name="top_beam_f" type="box" size="0.41 0.02 0.025" pos="0 -0.355 0.91" material="cabinet_accent" contype="0" conaffinity="0"/>
      <geom name="top_beam_b" type="box" size="0.41 0.02 0.025" pos="0 0.355 0.91" material="cabinet_dark" contype="0" conaffinity="0"/>
      <geom name="top_beam_l" type="box" size="0.02 0.37 0.025" pos="-0.395 0 0.91" material="cabinet_dark" contype="0" conaffinity="0"/>
      <geom name="top_beam_r" type="box" size="0.02 0.37 0.025" pos="0.395 0 0.91" material="cabinet_dark" contype="0" conaffinity="0"/>
      <geom name="led_strip_f" type="box" size="0.36 0.008 0.005" pos="0 -0.32 0.895" material="led_bar" contype="0" conaffinity="0"/>
      <geom name="led_strip_b" type="box" size="0.36 0.008 0.005" pos="0 0.32 0.895" material="led_bar" contype="0" conaffinity="0"/>

      <!-- 固定側向天車 X 導軌 -->
      <geom name="fixed_rail_f" type="cylinder" fromto="-0.37 -0.32 0.855 0.37 -0.32 0.855" size="0.007" material="chrome" contype="0" conaffinity="0"/>
      <geom name="fixed_rail_b" type="cylinder" fromto="-0.37 0.32 0.855 0.37 0.32 0.855" size="0.007" material="chrome" contype="0" conaffinity="0"/>

{pedestal}
      <geom name="base_bottom" type="box" size="0.40 0.35 0.015" pos="0 0 0.015" material="cabinet_dark" contype="1" conaffinity="3"/>

      <!-- 四面實體碰撞玻璃 (低摩擦, 確保獎品不會穿牆飛出) -->
      <geom name="glass_f" type="box" size="0.38 0.005 0.44" pos="0 -0.345 0.45" material="glass_front" friction="0.15 0.01 0.01" contype="1" conaffinity="3"/>
      <geom name="glass_b" type="box" size="0.38 0.005 0.44" pos="0 0.345 0.45" material="glass_back" friction="0.15 0.01 0.01" contype="1" conaffinity="3"/>
      <geom name="glass_l" type="box" size="0.005 0.34 0.44" pos="-0.385 0 0.45" material="glass_side" friction="0.15 0.01 0.01" contype="1" conaffinity="3"/>
      <geom name="glass_r" type="box" size="0.005 0.34 0.44" pos="0.385 0 0.45" material="glass_side" friction="0.15 0.01 0.01" contype="1" conaffinity="3"/>
    </body>"""


def _taiwan_chute_deck_xml(p: ClawParams) -> str:
    """台灣機台平台 + 真實左前角開孔洞口 + 可調高度 L 型透明擋板 + 出貨感應區."""
    bh = max(0.0, min(0.20, p.baffle_height))
    bh_half = max(0.002, bh / 2.0)
    b_alpha = 1.0 if bh > 0.004 else 0.0
    ff = f"{p.floor_friction:.3f} 0.04 0.02"
    # 正值 ramp_tilt 讓右區略往左(-X, 洞口方向)傾斜
    tilt_y = -float(p.ramp_tilt)
    return f"""    <!-- 台灣機台商品平台 (左前角 x∈[-0.38,-0.15], y∈[-0.34,-0.11] 真實挖空洞口!) -->
    <body name="deck_body" pos="0 0 0">
      <geom name="floor_right" type="box" size="0.265 0.34 0.01" pos="0.115 0 0.23"
            euler="0 {tilt_y:.2f} 0" material="playfield_mat" friction="{ff}" contype="1" conaffinity="3"/>
      <geom name="floor_back_left" type="box" size="0.115 0.225 0.01" pos="-0.265 0.115 0.23"
            material="playfield_mat" friction="{ff}" contype="1" conaffinity="3"/>

      <!-- 洞口內壁與傾斜出貨滑道 -->
      <geom name="chute_wall_x" type="box" size="0.004 0.115 0.105" pos="-0.146 -0.225 0.12"
            material="chute_dark" friction="0.2 0.01 0.01" contype="1" conaffinity="3"/>
      <geom name="chute_wall_y" type="box" size="0.115 0.004 0.105" pos="-0.265 -0.106 0.12"
            material="chute_dark" friction="0.2 0.01 0.01" contype="1" conaffinity="3"/>
      <geom name="chute_ramp" type="box" size="0.112 0.112 0.008" pos="-0.265 -0.225 0.055"
            euler="12 0 0" material="chute_dark" friction="0.25 0.01 0.01" contype="1" conaffinity="3"/>

      <!-- 出貨紅外線感應光眼視覺框 -->
      <geom name="chute_led_x" type="box" size="0.003 0.11 0.003" pos="-0.152 -0.225 0.185"
            material="sensor_glow" contype="0" conaffinity="0"/>
      <geom name="chute_led_y" type="box" size="0.11 0.003 0.003" pos="-0.265 -0.112 0.185"
            material="sensor_glow" contype="0" conaffinity="0"/>

      <!-- 可調高度 L 型壓克力擋板 (baffle_x + baffle_y) + 頂部警示膠條 -->
      <geom name="baffle_x" type="box" size="0.004 0.115 {bh_half:.4f}" pos="-0.150 -0.225 {0.24 + bh_half:.4f}"
            material="baffle_acrylic" friction="0.35 0.02 0.01" contype="1" conaffinity="3"/>
      <geom name="baffle_y" type="box" size="0.115 0.004 {bh_half:.4f}" pos="-0.265 -0.110 {0.24 + bh_half:.4f}"
            material="baffle_acrylic" friction="0.35 0.02 0.01" contype="1" conaffinity="3"/>
      <geom name="baffle_trim_x" type="box" size="0.005 0.116 0.0035" pos="-0.150 -0.225 {0.24 + bh:.4f}"
            rgba="1.0 0.65 0.12 {b_alpha:.2f}" contype="0" conaffinity="0"/>
      <geom name="baffle_trim_y" type="box" size="0.116 0.005 0.0035" pos="-0.265 -0.110 {0.24 + bh:.4f}"
            rgba="1.0 0.65 0.12 {b_alpha:.2f}" contype="0" conaffinity="0"/>

      <!-- 洞口彈力繩 / 門檻橫桿 (跨過洞口中段, 撞擊回彈模擬實機彈跳線; 可即時開關) -->
      <geom name="chute_cord" type="capsule" size="0.0055 0.112" pos="-0.265 -0.185 {0.24 + p.chute_cord_height if p.chute_cord else -0.50:.4f}"
            euler="0 90 0" rgba="1.0 0.22 0.62 {0.96 if p.chute_cord else 0.0:.2f}"
            friction="0.70 0.05 0.02" solref="-3200 -42" solimp="0.9 0.95 0.004"
            contype="{1 if p.chute_cord else 0}" conaffinity="{3 if p.chute_cord else 0}"/>
    </body>"""


def _gantry_and_claw_xml(claw_type: str, p: ClawParams) -> Tuple[str, str]:
    """天車 + 真實單擺甩爪 + 伸縮鋼索 + 3爪/2爪結構, 同時回傳 actuator XML."""
    sd = max(0.0005, p.swing_damping)
    cf = f"{p.claw_friction:.3f} 0.05 0.02"
    tau = max(0.05, p.grip_grab * CLAW_LEVER_ARM)

    if claw_type == "3prong":
        angles = [0, 120, 240]
        finger_blocks = []
        act_blocks = []
        for idx, ang in enumerate(angles):
            finger_blocks.append(f"""              <body name="finger_mount_{idx}" pos="0 0 -0.024" euler="0 0 {ang}">
                <body name="finger{idx}" pos="0.025 0 0">
                  <joint name="claw{idx}" type="hinge" axis="0 1 0" range="-34 26" damping="0.008" armature="0.0005" stiffness="0.042" springref="-26"/>
                  <geom name="arm_u{idx}" type="capsule" fromto="0 0 0 0.046 0 -0.052" size="0.0045" mass="0.018"
                        material="chrome" contype="2" conaffinity="1"/>
                  <geom name="arm_l{idx}" type="capsule" fromto="0.046 0 -0.052 0.024 0 -0.114" size="0.0045" mass="0.018"
                        material="chrome" contype="2" conaffinity="1"/>
                  <geom name="tip{idx}" type="capsule" fromto="0.024 0 -0.114 0.009 0 -0.130" size="0.0072" mass="0.010"
                        material="tipmat" friction="{cf}" solref="-4500 -180" solimp="0.9 0.95 0.005"
                        contype="2" conaffinity="1"/>
                </body>
              </body>""")
            act_blocks.append(
                f'    <position name="ac{idx}" joint="claw{idx}" kp="10.0" kv="0.10" forcerange="{-tau:.4f} {tau:.4f}"/>'
            )
    else:
        # 日系 UFO 雙爪 (180° 對稱折彎爪 + 內勾平爪尖)
        angles = [0, 180]
        finger_blocks = []
        act_blocks = []
        for idx, ang in enumerate(angles):
            finger_blocks.append(f"""              <body name="finger_mount_{idx}" pos="0 0 -0.024" euler="0 0 {ang}">
                <body name="finger{idx}" pos="0.026 0 0">
                  <joint name="claw{idx}" type="hinge" axis="0 1 0" range="-35 28" damping="0.008" armature="0.0005" stiffness="0.036" springref="-28"/>
                  <geom name="arm_u{idx}" type="capsule" fromto="0 0 0 0.058 0 -0.048" size="0.0045" mass="0.018"
                        material="chrome" contype="2" conaffinity="1"/>
                  <geom name="arm_l{idx}" type="capsule" fromto="0.058 0 -0.048 0.036 0 -0.118" size="0.0045" mass="0.018"
                        material="chrome" contype="2" conaffinity="1"/>
                  <geom name="tip{idx}" type="capsule" fromto="0.036 0 -0.118 0.008 0 -0.126" size="0.0062" mass="0.010"
                        material="tipmat" friction="{cf}" solref="-5000 -180" solimp="0.9 0.95 0.004"
                        contype="2" conaffinity="1"/>
                </body>
              </body>""")
            act_blocks.append(
                f'    <position name="ac{idx}" joint="claw{idx}" kp="10.0" kv="0.10" forcerange="{-tau:.4f} {tau:.4f}"/>'
            )

    fingers_xml = "\n".join(finger_blocks)
    acts_xml = "\n".join(act_blocks)

    gantry_xml = f"""    <!-- 天車系統: X 橫梁 -> Y 滑車 -> 真實低阻尼甩爪擺錘 -> 伸縮鋼索 -> 爪座 -->
    <body name="gantry_x" pos="0 0 0.855">
      <joint name="jx" type="slide" axis="1 0 0" range="-0.30 0.30" damping="4.0" armature="0.05"/>
      <geom name="rail_y_l" type="cylinder" fromto="-0.022 -0.32 0 -0.022 0.32 0" size="0.006" material="chrome" contype="0" conaffinity="0"/>
      <geom name="rail_y_r" type="cylinder" fromto="0.022 -0.32 0 0.022 0.32 0" size="0.006" material="chrome" contype="0" conaffinity="0"/>
      <geom name="bridge_end_f" type="box" size="0.034 0.014 0.014" pos="0 -0.32 0" material="gantry_body" contype="0" conaffinity="0"/>
      <geom name="bridge_end_b" type="box" size="0.034 0.014 0.014" pos="0 0.32 0" material="gantry_body" contype="0" conaffinity="0"/>

      <body name="carriage" pos="0 0 0">
        <joint name="jy" type="slide" axis="0 1 0" range="-0.26 0.26" damping="4.0" armature="0.05"/>
        <geom name="carriage_box" type="box" size="0.044 0.044 0.022" pos="0 0 -0.005" mass="0.35" material="gantry_body" contype="0" conaffinity="0"/>
        <geom name="carriage_trim" type="box" size="0.045 0.012 0.006" pos="0 -0.038 -0.005" material="gantry_yellow" contype="0" conaffinity="0"/>
        <site name="pulley_site" pos="0 0 -0.027" size="0.004" rgba="0.8 0.8 0.8 0"/>

        <!-- 3D 可視防甩片 (4片式防甩膠條/壓克力通道，強度越大夾越緊並鎖住擺角) -->
        <geom name="anti_swing_l" type="box" size="0.003 0.034 0.045" pos="-0.038 0 -0.072"
              rgba="0.96 0.28 0.14 0.0" contype="0" conaffinity="0"/>
        <geom name="anti_swing_r" type="box" size="0.003 0.034 0.045" pos="0.038 0 -0.072"
              rgba="0.96 0.28 0.14 0.0" contype="0" conaffinity="0"/>
        <geom name="anti_swing_f" type="box" size="0.034 0.003 0.045" pos="0 -0.038 -0.072"
              rgba="0.96 0.28 0.14 0.0" contype="0" conaffinity="0"/>
        <geom name="anti_swing_b" type="box" size="0.034 0.003 0.045" pos="0 0.038 -0.072"
              rgba="0.96 0.28 0.14 0.0" contype="0" conaffinity="0"/>

        <!-- 甩爪單擺節點 (低 armature 確保真實擺動慣量與週期; 防甩片會動態縮限 range 並加重阻尼) -->
        <body name="swing" pos="0 0 -0.027">
          <joint name="swing_x" type="hinge" axis="1 0 0" range="-42 42" damping="{sd:.5f}" armature="0.0001"/>
          <joint name="swing_y" type="hinge" axis="0 1 0" range="-42 42" damping="{sd:.5f}" armature="0.0001"/>
          <geom name="pulley_vis" type="cylinder" size="0.012 0.006" mass="0.005" material="chrome" contype="0" conaffinity="0"/>

          <!-- 伸縮鋼索滑塊 + Z軸自然轉爪關節 (待機 jz=0 時爪座在 z=0.688, 爪尖離地 29cm) -->
          <body name="claw_hub" pos="0 0 -0.14">
            <joint name="jz" type="slide" axis="0 0 -1" range="0 0.56" damping="2.5" armature="0.005"/>
            <joint name="claw_yaw" type="hinge" axis="0 0 1" limited="false" damping="0.012" armature="0.0004"/>
            <site name="hub_top_site" pos="0 0 0.028" size="0.004" rgba="0.8 0.8 0.8 0"/>
            <site name="claw_tip_ref" pos="0 0 -0.145" size="0.004" rgba="1 0 0 0"/>
            <geom name="hub_coil" type="cylinder" size="0.024 0.026" mass="0.16" material="chrome" contype="2" conaffinity="1"/>
            <geom name="hub_cap" type="cylinder" size="0.027 0.006" pos="0 0 0.022" mass="0.01" material="cabinet_accent" contype="0" conaffinity="0"/>
            <geom name="hub_spider" type="cylinder" size="0.029 0.007" pos="0 0 -0.022" mass="0.02" material="gantry_body" contype="2" conaffinity="1"/>
{fingers_xml}
          </body>
        </body>
      </body>
    </body>"""

    actuators_xml = f"""  <actuator>
    <position name="ax" joint="jx" kp="360" kv="28" forcerange="-80 80"/>
    <position name="ay" joint="jy" kp="360" kv="28" forcerange="-80 80"/>
    <position name="az" joint="jz" kp="450" kv="24" forcerange="-45 45"/>
{acts_xml}
  </actuator>"""
    return gantry_xml, actuators_xml


def _plush_xml(name: str, pos: Tuple[float, float, float], body_mat: str, accent_mat: str,
               mass: float, yaw: float = 0.0, long_ears: bool = False) -> str:
    """複合軟接觸絨毛娃娃 (底部配重豆袋平坐穩, 頭+身+肚+雙耳+四肢, 爪子可自然卡住脖子與腋下)."""
    ear_len = 0.024 if long_ears else 0.010
    m_base = mass * 0.45
    m_body = mass * 0.30
    m_head = mass * 0.17
    m_limb = mass * 0.02
    x, y, z = pos
    return f"""    <body name="{name}" pos="{x:.3f} {y:.3f} {z:.3f}" euler="0 0 {yaw:.1f}">
      <freejoint name="{name}_j"/>
      <!-- 娃娃配重平底 (模擬豆袋坐姿穩定不亂滾, 軟接觸 solref 模擬絨毛微變形) -->
      <geom name="{name}_base" type="cylinder" size="0.036 0.014" pos="0 0 -0.026" mass="{m_base:.4f}"
            material="{body_mat}" friction="0.85 0.06 0.02" solref="-3200 -160" solimp="0.85 0.95 0.008"
            contype="1" conaffinity="3"/>
      <geom name="{name}_torso" type="ellipsoid" size="0.039 0.035 0.040" pos="0 0 0.004" mass="{m_body:.4f}"
            material="{body_mat}" friction="0.82 0.06 0.02" solref="-3200 -160" solimp="0.85 0.95 0.008"
            contype="1" conaffinity="3"/>
      <geom name="{name}_belly" type="ellipsoid" size="0.025 0.012 0.026" pos="0 -0.028 0.002" mass="0.001"
            material="{accent_mat}" contype="0" conaffinity="0"/>
      <geom name="{name}_head" type="sphere" size="0.032" pos="0 0 0.056" mass="{m_head:.4f}"
            material="{body_mat}" friction="0.82 0.06 0.02" solref="-3200 -160" solimp="0.85 0.95 0.008"
            contype="1" conaffinity="3"/>
      <geom name="{name}_ear_l" type="capsule" fromto="-0.020 0 0.076 -0.024 0 {0.076 + ear_len:.3f}" size="0.010" mass="0.003"
            material="{body_mat}" contype="1" conaffinity="3"/>
      <geom name="{name}_ear_r" type="capsule" fromto="0.020 0 0.076 0.024 0 {0.076 + ear_len:.3f}" size="0.010" mass="0.003"
            material="{body_mat}" contype="1" conaffinity="3"/>
      <geom name="{name}_arm_l" type="capsule" fromto="-0.034 0 0.012 -0.049 -0.008 -0.004" size="0.011" mass="{m_limb:.4f}"
            material="{body_mat}" contype="1" conaffinity="3"/>
      <geom name="{name}_arm_r" type="capsule" fromto="0.034 0 0.012 0.049 -0.008 -0.004" size="0.011" mass="{m_limb:.4f}"
            material="{body_mat}" contype="1" conaffinity="3"/>
      <geom name="{name}_leg_l" type="capsule" fromto="-0.020 -0.014 -0.028 -0.022 -0.034 -0.028" size="0.011" mass="{m_limb:.4f}"
            material="{accent_mat}" contype="1" conaffinity="3"/>
      <geom name="{name}_leg_r" type="capsule" fromto="0.020 -0.014 -0.028 0.022 -0.034 -0.028" size="0.011" mass="{m_limb:.4f}"
            material="{accent_mat}" contype="1" conaffinity="3"/>
    </body>"""


def _box_prize_xml(name: str, pos: Tuple[float, float, float], half_size: Tuple[float, float, float],
                   mat: str, mass: float, com_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0),
                   yaw: float = 0.0, friction: float = 0.65) -> str:
    """公仔盒 / 景品盒 (含顯眼頂部與正面封條視覺, 清楚看出翻轉與偏心重心)."""
    x, y, z = pos
    hx, hy, hz = half_size
    cx, cy, cz = com_offset
    # 避免 MuJoCo 4.x 把 inertial pos=(0,0,0) 編譯為 simple sameframe 導致熱調重心偏移報錯
    if abs(cx) < 1e-5 and abs(cy) < 1e-5 and abs(cz) < 1e-5:
        cz = -1e-4
    # 計算均質盒對角慣性矩
    ix = mass * (4 * hy * hy + 4 * hz * hz) / 12.0
    iy = mass * (4 * hx * hx + 4 * hz * hz) / 12.0
    iz = mass * (4 * hx * hx + 4 * hy * hy) / 12.0
    return f"""    <body name="{name}" pos="{x:.3f} {y:.3f} {z:.3f}" euler="0 0 {yaw:.1f}">
      <freejoint name="{name}_j"/>
      <inertial pos="{cx:.4f} {cy:.4f} {cz:.4f}" mass="{mass:.4f}" diaginertia="{ix:.6f} {iy:.6f} {iz:.6f}"/>
      <geom name="{name}_g" type="box" size="{hx:.4f} {hy:.4f} {hz:.4f}"
            material="{mat}" friction="{friction:.3f} 0.04 0.02"
            solref="-6000 -200" solimp="0.9 0.95 0.004" contype="1" conaffinity="3"/>
      <geom name="{name}_top_band" type="box" size="{hx * 0.92:.4f} {hy * 0.22:.4f} 0.001" pos="0 0 {hz + 0.0005:.4f}"
            material="box_stripe" contype="0" conaffinity="0"/>
      <geom name="{name}_front_badge" type="box" size="{hx * 0.55:.4f} 0.001 {hz * 0.45:.4f}" pos="0 {-hy - 0.0005:.4f} 0"
            material="box_stripe" contype="0" conaffinity="0"/>
    </body>"""


def _prizes_and_stage_xml(machine: str, p: ClawParams) -> str:
    ms = max(0.3, min(3.0, p.toy_mass_scale))
    co = p.com_offset

    if machine == "ufo":
        deck = _taiwan_chute_deck_xml(p)
        prizes = "\n".join([
            _plush_xml("plush_bear", (0.06, -0.02, 0.285), "plush_bear", "plush_belly", 0.19 * ms, yaw=12),
            _plush_xml("plush_bunny", (-0.06, 0.10, 0.285), "plush_pink", "plush_white", 0.17 * ms, yaw=-20, long_ears=True),
            _box_prize_xml("box_std0", (-0.02, -0.15, 0.295), (0.048, 0.038, 0.052), "box_blue", 0.23 * ms, (co, 0, -0.008), yaw=8),
            _box_prize_xml("box_std1", (0.19, 0.12, 0.295), (0.048, 0.038, 0.052), "box_gold", 0.25 * ms, (-co, 0, -0.008), yaw=-15),
            _box_prize_xml("box_mini", (0.18, -0.14, 0.275), (0.036, 0.036, 0.034), "box_mint", 0.15 * ms, (0, co * 0.5, 0), yaw=22),
        ])
        return deck + "\n" + prizes

    if machine == "box":
        deck = _taiwan_chute_deck_xml(p)
        prizes = "\n".join([
            # 靠近擋板的標準盒 (專練捏盒、翻盒、過擋板)
            _box_prize_xml("box_near", (-0.03, -0.14, 0.285), (0.055, 0.040, 0.044), "box_blue", 0.25 * ms, (co, 0, -0.006), yaw=10),
            # 長盒 (專練包盒、拖拉、甩進洞口)
            _box_prize_xml("box_long", (0.11, -0.02, 0.280), (0.075, 0.036, 0.038), "box_coral", 0.28 * ms, (co * 1.2, 0, -0.005), yaw=-8),
            # 橫向公仔盒
            _box_prize_xml("box_mid", (-0.21, 0.05, 0.285), (0.042, 0.056, 0.044), "box_gold", 0.24 * ms, (0, -co, -0.006), yaw=5),
            # 後排備用盒
            _box_prize_xml("box_back", (0.15, 0.16, 0.295), (0.052, 0.040, 0.054), "box_purple", 0.26 * ms, (-co, 0, -0.008), yaw=-18),
        ])
        return deck + "\n" + prizes

    if machine == "yama":
        deck = _taiwan_chute_deck_xml(p)
        # 3-2-1 金字塔盒堆 + 1 顆靠近洞口擋板的前導盒 (推倒會連鎖滾入左前洞口)
        hz = 0.034
        z0 = 0.24 + hz + 0.001
        z1 = z0 + 2 * hz + 0.001
        z2 = z1 + 2 * hz + 0.001
        prizes = "\n".join([
            _box_prize_xml("yabox0", (-0.07, -0.06, z0), (0.050, 0.040, hz), "box_coral", 0.21 * ms, (0, 0, 0), yaw=0),
            _box_prize_xml("yabox1", (0.045, -0.06, z0), (0.050, 0.040, hz), "box_blue", 0.21 * ms, (0, 0, 0), yaw=0),
            _box_prize_xml("yabox2", (0.160, -0.06, z0), (0.050, 0.040, hz), "box_gold", 0.21 * ms, (0, 0, 0), yaw=0),
            _box_prize_xml("yabox3", (-0.012, -0.06, z1), (0.050, 0.040, hz), "box_mint", 0.20 * ms, (0, 0, 0), yaw=0),
            _box_prize_xml("yabox4", (0.102, -0.06, z1), (0.050, 0.040, hz), "box_purple", 0.20 * ms, (0, 0, 0), yaw=0),
            _box_prize_xml("yabox5", (0.045, -0.06, z2), (0.050, 0.040, hz), "box_gold", 0.19 * ms, (co * 0.5, 0, 0), yaw=0),
            _box_prize_xml("yabox6", (-0.07, -0.17, z0), (0.048, 0.038, hz), "box_coral", 0.19 * ms, (-co * 0.5, 0, 0), yaw=12),
        ])
        return deck + "\n" + prizes

    if machine == "bridge":
        # 日本 UFO 橋渡し: 雙矽膠圓桿 (可調間距 bridge_gap), 盒寬 9.6cm < 隙 13.2cm < 盒長 16.0cm
        bar_r = 0.011
        bar_y = p.bridge_gap / 2.0 + bar_r
        bar_f = f"{max(0.25, p.floor_friction):.3f} 0.05 0.02"
        stage = f"""    <!-- 日本橋渡し (Bridge): 雙平行矽膠桿 + 下方緩衝接箱底盤 -->
    <body name="bridge_stage" pos="0 0 0">
      <geom name="bar0" type="capsule" fromto="-0.30 {bar_y:.4f} 0.28 0.30 {bar_y:.4f} 0.28" size="{bar_r}"
            material="bar_silicone" friction="{bar_f}" contype="1" conaffinity="3"/>
      <geom name="bar1" type="capsule" fromto="-0.30 {-bar_y:.4f} 0.28 0.30 {-bar_y:.4f} 0.28" size="{bar_r}"
            material="bar_silicone" friction="{bar_f}" contype="1" conaffinity="3"/>
      <!-- 支撐立柱 -->
      <geom name="bar_post0" type="cylinder" size="0.010 0.13" pos="-0.31 {bar_y:.4f} 0.15" material="frame_alu" contype="0" conaffinity="0"/>
      <geom name="bar_post1" type="cylinder" size="0.010 0.13" pos="0.31 {bar_y:.4f} 0.15" material="frame_alu" contype="0" conaffinity="0"/>
      <geom name="bar_post2" type="cylinder" size="0.010 0.13" pos="-0.31 {-bar_y:.4f} 0.15" material="frame_alu" contype="0" conaffinity="0"/>
      <geom name="bar_post3" type="cylinder" size="0.010 0.13" pos="0.31 {-bar_y:.4f} 0.15" material="frame_alu" contype="0" conaffinity="0"/>
      <!-- 下方出貨區感應燈條 -->
      <geom name="drop_zone_pad" type="box" size="0.35 0.28 0.01" pos="0 0 0.04"
            material="playfield_mat" friction="0.5 0.04 0.02" contype="1" conaffinity="3"/>
      <geom name="drop_glow_l" type="box" size="0.28 0.004 0.004" pos="0 -0.14 0.15" material="sensor_glow" contype="0" conaffinity="0"/>
      <geom name="drop_glow_r" type="box" size="0.28 0.004 0.004" pos="0 0.14 0.15" material="sensor_glow" contype="0" conaffinity="0"/>
    </body>"""
        # 橫跨雙桿的景品盒 (X=9.6cm 可掉入 13.2cm 縫隙, Y=16.0cm 初始穩壓雙桿)
        box = _box_prize_xml(
            "bridge_box", (0.0, 0.0, 0.28 + bar_r + 0.029),
            (0.048, 0.080, 0.028), "box_gold", 0.24 * ms, (0.0, co * 0.6, 0.0), yaw=0.0, friction=0.58,
        )
        return stage + "\n" + box

    if machine == "mae":
        # 日本前落とし: 透明層板 + 前緣橘色防滑圓條 + 前方開放掉落槽
        ff = f"{max(0.25, p.floor_friction):.3f} 0.04 0.02"
        stage = f"""    <!-- 日本前落とし (Maetoshi): 層板 + 前緣防滑條 + 前方掉落槽 -->
    <body name="mae_stage" pos="0 0 0">
      <geom name="shelf" type="box" size="0.30 0.15 0.012" pos="0 0.13 0.30"
            euler="{-float(p.ramp_tilt):.2f} 0 0" material="shelf_acrylic" friction="{ff}" contype="1" conaffinity="3"/>
      <geom name="front_lip" type="capsule" fromto="-0.30 -0.02 0.312 0.30 -0.02 0.312" size="0.007"
            material="bar_silicone" friction="0.75 0.05 0.02" contype="1" conaffinity="3"/>
      <geom name="backstop" type="box" size="0.30 0.010 0.075" pos="0 0.28 0.37"
            material="frame_alu" contype="1" conaffinity="3"/>
      <geom name="shelf_leg_l" type="cylinder" size="0.010 0.14" pos="-0.28 0.13 0.16" material="frame_alu" contype="0" conaffinity="0"/>
      <geom name="shelf_leg_r" type="cylinder" size="0.010 0.14" pos="0.28 0.13 0.16" material="frame_alu" contype="0" conaffinity="0"/>
      <geom name="drop_zone_pad" type="box" size="0.36 0.30 0.01" pos="0 0 0.04"
            material="playfield_mat" friction="0.5 0.04 0.02" contype="1" conaffinity="3"/>
      <geom name="drop_glow_f" type="box" size="0.28 0.004 0.004" pos="0 -0.14 0.17" material="sensor_glow" contype="0" conaffinity="0"/>
    </body>"""
        box = _box_prize_xml(
            "mae_box", (0.0, 0.032, 0.345),
            (0.054, 0.044, 0.030), "box_blue", 0.23 * ms, (0.0, -co * 0.5, 0.0), yaw=0.0, friction=0.58,
        )
        return stage + "\n" + box

    if machine == "hook":
        # 日本 D-環 / ペラ輪 掛桿台: 環掛在橫桿上, 爪尖伸入環內往前勾落出貨
        stage = """    <!-- 日本 D-環掛鉤台 (Hook): 立柱 + 橫向矽膠掛桿 + 前方落槽 -->
    <body name="hook_stage" pos="0 0 0">
      <geom name="hook_post" type="cylinder" size="0.014 0.20" pos="0 0.20 0.24" material="frame_alu" contype="1" conaffinity="3"/>
      <geom name="hook_bar" type="capsule" fromto="0 0.20 0.34 0 -0.055 0.34" size="0.008"
            material="bar_silicone" friction="0.48 0.04 0.02" contype="1" conaffinity="3"/>
      <!-- 輕微前端止擋凸緣, 需勾住拉過 -->
      <geom name="hook_tip_stop" type="sphere" size="0.010" pos="0 -0.058 0.343"
            material="chrome" friction="0.35 0.02 0.01" contype="1" conaffinity="3"/>
      <geom name="drop_zone_pad" type="box" size="0.36 0.30 0.01" pos="0 0 0.04"
            material="playfield_mat" friction="0.5 0.04 0.02" contype="1" conaffinity="3"/>
      <geom name="drop_glow_f" type="box" size="0.24 0.004 0.004" pos="0 -0.16 0.15" material="sensor_glow" contype="0" conaffinity="0"/>
    </body>"""
        # 12 段高解析堅固圓環 (內徑 ~6.2cm, 方便單邊爪尖精準插進環內勾動) + 底下懸掛小獎品盒
        r_ring = 0.036
        ring_segs: List[str] = []
        n_seg = 12
        for k in range(n_seg):
            a0 = 2.0 * math.pi * k / n_seg
            a1 = 2.0 * math.pi * (k + 1) / n_seg
            x0, z0 = r_ring * math.cos(a0), r_ring * math.sin(a0)
            x1, z1 = r_ring * math.cos(a1), r_ring * math.sin(a1)
            ring_segs.append(
                f'      <geom name="ring_s{k}" type="capsule" fromto="{x0:.4f} 0 {z0:.4f} {x1:.4f} 0 {z1:.4f}" '
                f'size="0.0048" mass="0.005" material="ring_gold" friction="0.45 0.03 0.01" contype="1" conaffinity="3"/>'
            )
        segs_xml = "\n".join(ring_segs)
        # 環掛在 hook_bar (z=0.34) 上: 環內頂點在 z_center + 0.0312, 令 z_center = 0.314 恰好跨掛桿上!
        prize = f"""    <body name="hook_prize" pos="0 0.005 0.314">
      <freejoint name="hook_prize_j"/>
{segs_xml}
      <!-- 連接桿與下方懸掛景品盒 -->
      <geom name="hook_stem" type="capsule" fromto="0 0 -0.038 0 0 -0.068" size="0.004" mass="0.005"
            material="chrome" contype="1" conaffinity="3"/>
      <geom name="hook_box_g" type="box" size="0.044 0.032 0.026" pos="0 0 -0.095" mass="{0.18 * ms:.4f}"
            material="box_purple" friction="0.55 0.04 0.02" contype="1" conaffinity="3"/>
      <geom name="hook_box_badge" type="box" size="0.028 0.001 0.014" pos="0 -0.0325 -0.095"
            material="box_stripe" contype="0" conaffinity="0"/>
    </body>"""
        return stage + "\n" + prize

    raise ValueError(f"Unknown machine: {machine}")


def build_machine_xml(machine: str, params: ClawParams | None = None) -> str:
    """組裝完整可編譯的 MuJoCo MJCF XML 字串."""
    if machine not in MACHINES:
        raise KeyError(f"Unknown machine '{machine}', choose from {list(MACHINES)}")
    p = params or ClawParams()
    spec = MACHINES[machine]
    gantry_xml, actuators_xml = _gantry_and_claw_xml(spec.claw_type, p)
    stage_and_prizes = _prizes_and_stage_xml(machine, p)

    return f"""<mujoco model="catch_catch_{machine}">
  <!-- 真實夾娃娃機物理模擬器: {spec.label} -->
  <compiler angle="degree" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" iterations="80" solver="Newton" impratio="4">
    <flag contact="enable"/>
  </option>

  <visual>
    <global offwidth="1280" offheight="720"/>
    <quality shadowsize="2048"/>
    <headlight diffuse="0.55 0.55 0.58" ambient="0.32 0.32 0.36" specular="0.3 0.3 0.3"/>
    <rgba haze="0.10 0.12 0.16 1"/>
  </visual>

  <default>
    <geom contype="1" conaffinity="3" condim="4" friction="0.65 0.04 0.02"
          solref="-5000 -180" solimp="0.9 0.95 0.005"/>
    <joint damping="0.05" armature="0.001"/>
  </default>

{_assets_xml()}

  <worldbody>
    <light directional="true" pos="0 -0.6 2.2" dir="0 0.2 -1" diffuse="0.78 0.78 0.80" specular="0.35 0.35 0.35" castshadow="true"/>
    <light directional="true" pos="0.8 0.4 1.6" dir="-0.5 -0.2 -1" diffuse="0.35 0.38 0.44" castshadow="false"/>
    <geom name="room_floor" type="plane" size="4 4 0.1" pos="0 0 0" rgba="0.08 0.09 0.12 1" contype="0" conaffinity="0"/>

{_cabinet_shell_xml(include_chute_pedestal=(spec.mode == "chute"))}

{stage_and_prizes}

{gantry_xml}
  </worldbody>

  <!-- 動態可視鋼索: 自動連接滑車輪與爪座頂端 -->
  <tendon>
    <spatial name="steel_cable" width="0.0024" rgba="0.82 0.85 0.90 1">
      <site site="pulley_site"/>
      <site site="hub_top_site"/>
    </spatial>
  </tendon>

{actuators_xml}
</mujoco>
"""


def export_static_xmls(out_dir: str | None = None) -> List[str]:
    """將 6 種機台的預設 MJCF XML 輸出至 model/ 資料夾，方便版本控管與檢視."""
    base = out_dir or os.path.dirname(__file__)
    written = []
    for key, spec in MACHINES.items():
        p = ClawParams()
        from sim.params import apply_preset
        apply_preset(p, spec.default_preset)
        xml = build_machine_xml(key, p)
        path = os.path.join(base, spec.xml_filename)
        with open(path, "w", encoding="utf-8") as f:
            f.write(xml)
        written.append(path)
    return written
