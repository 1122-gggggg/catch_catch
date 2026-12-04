# catch_catch — 娃娃機物理訓練模擬器 (MuJoCo)

可調 8 組機台參數, 接 USB 街機搖桿練技術.

## 快速開始

```bash
pip install -r requirements.txt
python main.py              # 開 viewer (鍵盤: 方向鍵移動, Space 下爪, E 急停)
python main.py --headless   # 無視窗 smoke test
python main.py --randomize  # 每局隨機機台 (練適應力)
```

## 參數 (sim/params.py 一處改)

| 機台特性 | 參數 | 說明 |
|---|---|---|
| 一段/二段爪力 | `grip_weak`, `grip_strong` | N, 切換 actuator forcerange |
| 途中放槍 | `release_prob`, `release_height` | /秒隨機鬆爪 |
| 天車/急停 | `gantry_vel`, `gantry_accel`, `estop_decel` | m/s, m/s² |
| 鋼索/甩爪 | `cable_max`, `cable_speed`, `swing_damping` | 摆週期 $T = 2\pi\sqrt{L/g}$ |
| 爪套摩擦 | `claw_friction` | 新套~1.1 / 舊化~0.4 |
| 商品 | `toy_mass_range`, `com_offset` | 重量/偏心重心 |
| 洞口/擋板/斜坡 | `hole_xy`, `baffle_height`, `ramp_tilt`, `floor_z` | 直接改 geom |
| 閉合 | `claw_open_deg`, `claw_close_deg`, `claw_close_speed` | 度, 度/秒 |

## 結構

```
model/claw_machine.xml  # 機台 MJCF (天車->擺錘->鋼索->三爪)
sim/params.py           # 8 組可調參數 + RANDOMIZE 範圍
sim/fsm.py              # 爪力 FSM (一段/二段/放槍)
input/stick.py          # USB 搖桿 (pygame/inputs/鍵盤)
train/metrics.py        # 成功率 / 落點誤差
main.py                 # 梯形速度規劃 + 模擬主迴圈
```

## 機器 (youtool クレトレ對應練台)

```bash
python main.py --machine ufo     # 三爪洞口台 (預設)
python main.py --machine bridge  # 橋渡し: 箱壓雙桿, 推一端進縫
python main.py --machine mae     # 前落とし: 層板邊緣, 一點一點往前頂
python main.py --machine hook    # フック: 勾起金屬環掛上橫銷
```

## 台灣檯訓練

- 5 種機台：`ufo` 三爪洞口 / `bridge` 橋渡し / `mae` 前落とし / `hook` フック / `yama` 山崩檯
- 保夾：連敗 `pity_after` 次後，上升段強制 `pity_grip`（`sim/params.py` 可調）
- 視角：`--cam front|side|top`，側面練甩爪時機
- 自動試玩：`--auto` 打一局並計分；`--headless` 預設自動

## 回放

```bash
python main.py --machine ufo --record demo.npz  # 玩一局並錄下操作
python main.py --replay demo.npz                # 循環重播 (確定性, 跨進程 bit-identical)
```

重播還原初始狀態 + 每步 `ctrl` + 爪力 `forcerange`；headless 重播會自動比對終點 `qpos`（`replay check: MATCH`）。

## 操作

- 移動：方向鍵 / WASD（按住，天車跟著走）
- 下爪：Space；急停甩爪：E；重置：R；離開：Q
- 視角：滑鼠左鍵拖曳旋轉、滾輪縮放、右鍵拖曳平移（viewer 內建）
- 重播中按任意操作鍵（移動/下爪/急停/重置）即接管轉手動
