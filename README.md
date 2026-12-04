# catch_catch — 高擬真台灣 / 日本夾娃娃機物理訓練模擬器 (MuJoCo)

以 **MuJoCo 4.x** 物理引擎打造的可調式夾娃娃機技術訓練模擬器，完整還原台灣三爪公仔機與日本 UFO 雙爪練台的核心物理機制，支援 **USB 實體街機搖桿 (Windows XInput 免裝套件 / pygame)**、**WASD 鍵鼠控制**與**即時台主調台面板**。

## 快速開始

```bash
pip install -r requirements.txt
python main.py                        # 開啟 3D 模擬視窗 + 台主調台面板 (預設台灣三爪綜合台)
python main.py --machine box          # 台灣公仔盒技術台 (標準盒 / 長盒)
python main.py --machine yama         # 台灣山崩台 (盒堆連鎖崩落)
python main.py --machine bridge       # 日本 UFO 雙爪橋渡し (Bridge)
python main.py --machine mae          # 日本 UFO 雙爪前落とし (前落)
python main.py --machine hook         # 日本 UFO 雙爪 D-環掛鉤台 (Hook)
```

其他常用參數：

```bash
python main.py --preset kind          # 良心新手台 (好抓練習)
python main.py --preset standard      # 台灣標準技術台 (一段抓起、二段自然滑落)
python main.py --preset anti_whip     # 防甩高擋技術台 (75%防甩片 + 洞口彈力繩 + 高擋板 + 內丟 + 轉爪)
python main.py --preset hell          # 台灣惡魔魔鬼台 (90%重防甩 + 摸摸爪 + 彈力繩 + 強內丟 + 倒斜)
python main.py --preset whip          # 甩爪專練台 (無防甩、極低阻尼、高急停減速)
python main.py --randomize            # 隨機抽取台主設定 (Domain Randomization)
python main.py --cam side             # 初始鏡頭: front | side | top | chute
python main.py --record demo.npz      # 錄製操作 (含物理參數與狀態)
python main.py --replay demo.npz      # 位元級確定性循環重播 (按任意鍵立即接管轉手動)
python main.py --no-panel             # 僅開 3D 視窗 (不開 Tkinter 調台面板)
python main.py --headless --machine ufo  # 無介面自動試玩驗證
```

## 操作說明

| 輸入 | 功能 |
|---|---|
| `WASD` / 方向鍵 / USB 搖桿 | 四向移動天車（快速左右/前後反推可激發真實甩爪擺盪） |
| `Q` / `E` / `Z` / `C` | **四個斜方向單鍵移動**：`Q`=左後、`E`=右後、`Z`=左前（往洞口）、`C`=右前 |
| `Space` / 搖桿 A | 下爪；**下降途中再按一次 = 二收（空中收爪）** |
| `X` / `Shift` / 搖桿 B | 急停煞車（激發大甩爪幅） |
| `V` | 切換 **三視角同屏（正面 + 左 45° + 右 45°）** / 單視角 |
| `0` | 重置三視角全部鏡頭回預設角度 |
| `1` / `2` / `3` / `4` | 切換主鏡頭：正面 / 側面 / 俯視 / 洞口特寫 |
| `L` | 開關 3D 地面垂直瞄準輔助雷射 |
| `R` / 搖桿 X | 重置商品擺位（平時未出貨不重置，支援多爪攻略） |
| `Esc` | 離開模擬器 |
| 滑鼠左鍵 / 滾輪 / 右鍵 | 自由旋轉 / 縮放 / 平移 3D 視角 |

## 擬真物理特性（全 8 大類參數即時可調）

1. **一段/二段爪力與放槍**：底部抓取採一段抓力（`grip_grab`），起吊超過設定高度或觸頂時切換二段弱爪力（`grip_hold`），搭配觸頂微震（`top_jolt`）、途中放槍率（`release_prob`）與偏爪力差（`claw_bias`）。
2. **真實天車加減速與急停甩爪**：獨立極速（`gantry_vel`）、啟動加速（`gantry_accel`）、自然煞車與反向急停減速（`estop_decel`）。
3. **真實變長單擺鋼索**：動態 `<tendon>` 鋼索，低慣量單擺軸承，擺週期遵守 $T = 2\pi\sqrt{L/g}$，可調擺錘阻尼（`swing_damping`）與下限深度（`cable_max` 防摸底）。
4. **矽膠爪套摩擦**：`claw_friction` 可由老化打滑（`0.35`）一路調至全新高磨（`1.20`）。
5. **多樣真實商品與偏心重心**：複合軟接觸絨毛娃娃、含封條標記與可調偏心重心（`com_offset`）之公仔盒/長盒、重量倍率（`toy_mass_scale`）。
6. **真實開孔洞口與擋板**：台灣台左前角真實挖空出貨洞口 + 傾斜出貨道 + 紅外線出貨光眼判定 + 可調高度 L 型透明擋板（`baffle_height`）+ 場地摩擦與斜坡（`ramp_tilt`）。
7. **對稱 120° 折彎三爪 / 180° 日系雙爪**：可調張開角、閉合角與閉合速度（`claw_close_speed`）。
8. **台灣檯保夾機制**：追蹤累計投幣與連敗次數，達標自動鎖定保夾爪力且取消放槍直到真實出貨。

## 驗證測試

```bash
python tests/verify_sim.py
```

驗證項目包含：爪指幾何對稱、甩爪擺幅、良心台實際抓起→帶回洞口→真實落洞出貨、地獄台二段滑脫、二收空中收爪、保夾觸發、全參數熱更新、6 機台完整流程，以及位元級一致（`max_qpos_err = 0.00e+00`）錄製重播。
