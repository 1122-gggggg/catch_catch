"""台主即時調台與訓練遙測面板 (Tkinter, 零額外依賴, 主執行緒協作更新).

特色：
- 即時調整全部 8 大類物理參數 (拖動滑桿立即寫入 MuJoCo，免重啟)
- 一鍵切換 6 種台灣/日本機台與 5 組實戰預設檔 + 隨機台主
- 即時顯示機台狀態、保夾進度條、投幣金額、出貨率、甩幅與目前爪力
"""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Callable, Dict, List, Optional, Tuple

from model.builder import MACHINES
from sim.params import ClawParams, PRESETS


SLIDER_GROUPS: List[Tuple[str, List[Tuple[str, str, float, float, float, str]]]] = [
    ("1. 台主防禦機關 (防甩片 / 內丟 / 轉爪)", [
        ("anti_swing", "防甩片強度 (0=無~1=死鎖)", 0.0, 1.0, 0.05, "{:.0%}"),
        ("chute_cord_height", "洞口彈力繩高度 (m)", 0.015, 0.140, 0.005, "{:.3f} m"),
        ("inward_toss", "內丟傾向 (往內拉回)", 0.0, 1.0, 0.05, "{:.0%}"),
        ("claw_spin", "鋼索轉爪 (練看爪角)", 0.0, 1.0, 0.05, "{:.0%}"),
    ]),
    ("2. 爪力 / 二段 / 放槍", [
        ("grip_grab", "一段抓力 (N)", 0.50, 6.00, 0.05, "{:.2f} N"),
        ("grip_hold", "二段頂力 (N)", 0.10, 4.00, 0.05, "{:.2f} N"),
        ("stage2_height", "二段切換高度 (m)", 0.04, 0.55, 0.01, "{:.2f} m"),
        ("release_prob", "途中放槍率 (/s)", 0.0, 0.30, 0.01, "{:.2f}"),
        ("top_jolt", "觸頂微震強度", 0.0, 0.50, 0.02, "{:.2f}"),
        ("claw_bias", "偏爪 / 左右力差", -0.40, 0.40, 0.02, "{:+.2f}"),
    ]),
    ("3. 天車與急停甩爪", [
        ("gantry_vel", "天車極速 (m/s)", 0.15, 0.65, 0.01, "{:.2f}"),
        ("gantry_accel", "啟動加速度", 0.8, 6.0, 0.1, "{:.1f}"),
        ("estop_decel", "急停/反衝減速", 2.0, 16.0, 0.5, "{:.1f}"),
    ]),
    ("4. 鋼索與甩爪擺幅", [
        ("cable_max", "最大下放繩長 (m)", 0.20, 0.52, 0.01, "{:.2f} m"),
        ("cable_speed", "下放速度 (m/s)", 0.15, 0.60, 0.01, "{:.2f}"),
        ("swing_damping", "擺錘阻尼 (小=狂甩)", 0.0008, 0.030, 0.0004, "{:.4f}"),
    ]),
    ("5. 爪套 / 商品 / 洞口擋板", [
        ("claw_friction", "爪套摩擦係數 μ", 0.25, 1.35, 0.02, "{:.2f}"),
        ("toy_mass_scale", "商品重量倍率", 0.50, 2.00, 0.05, "{:.2f}x"),
        ("com_offset", "公仔盒重心偏移 (m)", 0.0, 0.032, 0.002, "{:.3f} m"),
        ("baffle_height", "擋板高度 (m)", 0.0, 0.18, 0.005, "{:.3f} m"),
        ("floor_friction", "檯面/桿面摩擦 μ", 0.20, 1.10, 0.02, "{:.2f}"),
        ("ramp_tilt", "場地斜坡傾角 (°)", -12.0, 12.0, 0.5, "{:+.1f}°"),
        ("bridge_gap", "橋桿內距 (m,橋台)", 0.105, 0.165, 0.002, "{:.3f} m"),
    ]),
    ("6. 爪角速度與保夾", [
        ("claw_open_deg", "張開角度 (°)", -34.0, -10.0, 1.0, "{:.0f}°"),
        ("claw_close_deg", "閉合角度 (°)", 0.0, 24.0, 1.0, "{:.0f}°"),
        ("claw_close_speed", "閉合速度 (°/s)", 35.0, 200.0, 5.0, "{:.0f}°/s"),
        ("pity_after", "保夾連敗次數", 1.0, 20.0, 1.0, "{:.0f} 次"),
        ("pity_grip", "保夾爪力 (N)", 2.0, 7.0, 0.1, "{:.1f} N"),
    ]),
]


class ControlPanel:
    def __init__(
        self,
        params: ClawParams,
        machine: str,
        on_param_change: Callable[[], None],
        on_action: Callable[[str, Optional[str]], None],
    ):
        self.params = params
        self.machine = machine
        self.on_param_change = on_param_change
        self.on_action = on_action
        self.closed = False
        self._syncing = False

        self.root = tk.Tk()
        self.root.title("catch_catch — 台主調台 & 訓練面板")
        self.root.geometry("430x780+24+24")
        self.root.configure(bg="#141821")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        # 避免在面板點過按鈕後按 Space 下爪時誤觸發該按鈕
        self.root.bind_class("TButton", "<KeyPress-space>", lambda _e: "break")
        self.root.bind_class("TCheckbutton", "<KeyPress-space>", lambda _e: "break")

        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("TFrame", background="#141821")
        style.configure("Card.TFrame", background="#1c2230")
        style.configure("TLabel", background="#141821", foreground="#e6ebf5", font=("Microsoft JhengHei UI", 9))
        style.configure("Card.TLabel", background="#1c2230", foreground="#e6ebf5", font=("Microsoft JhengHei UI", 9))
        style.configure("Head.TLabel", background="#1c2230", foreground="#7dd3fc", font=("Microsoft JhengHei UI", 10, "bold"))
        style.configure("Big.TLabel", background="#1c2230", foreground="#fbbf24", font=("Microsoft JhengHei UI", 10, "bold"))
        style.configure("TButton", font=("Microsoft JhengHei UI", 9))
        style.configure("TCheckbutton", background="#1c2230", foreground="#e6ebf5", font=("Microsoft JhengHei UI", 9))

        # --- 頂部狀態卡片 ---
        hud = ttk.Frame(self.root, style="Card.TFrame", padding=8)
        hud.pack(fill="x", padx=8, pady=(8, 4))

        self.lbl_state = ttk.Label(hud, text="待機瞄準", style="Big.TLabel")
        self.lbl_state.pack(anchor="w")

        self.lbl_stats = ttk.Label(hud, text="出貨: 0 / 0 (0.0%) | 投幣: $0", style="Card.TLabel")
        self.lbl_stats.pack(anchor="w", pady=(2, 0))

        self.lbl_live = ttk.Label(hud, text="爪力: 0.0N | 繩長: 0.0cm | 甩幅: 0.0°", style="Card.TLabel")
        self.lbl_live.pack(anchor="w", pady=(2, 0))

        self.lbl_last = ttk.Label(hud, text="最近結算: 尚未開始", style="Card.TLabel")
        self.lbl_last.pack(anchor="w", pady=(2, 2))

        pity_row = ttk.Frame(hud, style="Card.TFrame")
        pity_row.pack(fill="x", pady=(2, 0))
        self.lbl_pity = ttk.Label(pity_row, text="保夾進度 0/8", style="Card.TLabel")
        self.lbl_pity.pack(side="left")
        self.pity_bar = ttk.Progressbar(pity_row, length=240, mode="determinate", maximum=100)
        self.pity_bar.pack(side="right", fill="x", expand=True, padx=(8, 0))

        # --- 機台 / 預設 / 視角 / 功能鍵 ---
        ctrl = ttk.Frame(self.root, style="Card.TFrame", padding=8)
        ctrl.pack(fill="x", padx=8, pady=4)

        row_m = ttk.Frame(ctrl, style="Card.TFrame")
        row_m.pack(fill="x", pady=(0, 4))
        ttk.Label(row_m, text="機台:", style="Card.TLabel").pack(side="left")
        self.machine_var = tk.StringVar(value=self._machine_display(machine))
        self.machine_cb = ttk.Combobox(
            row_m,
            textvariable=self.machine_var,
            values=[self._machine_display(k) for k in MACHINES],
            state="readonly",
            width=32,
        )
        self.machine_cb.pack(side="left", padx=(6, 0), fill="x", expand=True)
        self.machine_cb.bind("<<ComboboxSelected>>", self._on_machine_selected)

        row_p = ttk.Frame(ctrl, style="Card.TFrame")
        row_p.pack(fill="x", pady=(0, 4))
        for pkey, short in [
            ("kind", "良心"),
            ("standard", "標準"),
            ("anti_whip", "防甩高擋"),
            ("hell", "魔鬼台"),
            ("whip", "純甩爪"),
            ("jp_ufo", "日系"),
        ]:
            ttk.Button(row_p, text=short, width=6, command=lambda k=pkey: self.on_action("preset", k)).pack(side="left", padx=1)

        row_c = ttk.Frame(ctrl, style="Card.TFrame")
        row_c.pack(fill="x", pady=(0, 4))
        for cam_key, txt in [("front", "1正面"), ("side", "2側面"), ("top", "3俯視"), ("chute", "4洞口")]:
            ttk.Button(row_c, text=txt, width=5, command=lambda c=cam_key: self.on_action("cam", c)).pack(side="left", padx=1)
        ttk.Button(row_c, text="三視角(V)", width=8, command=lambda: self.on_action("toggle_multiview", None)).pack(side="left", padx=1)
        ttk.Button(row_c, text="隨機台主", width=7, command=lambda: self.on_action("randomize", None)).pack(side="right", padx=1)

        row_a = ttk.Frame(ctrl, style="Card.TFrame")
        row_a.pack(fill="x")
        ttk.Button(row_a, text="重置擺位(R)", width=10, command=lambda: self.on_action("reset", None)).pack(side="left", padx=1)
        ttk.Button(row_a, text="自動示範", width=8, command=lambda: self.on_action("auto", None)).pack(side="left", padx=1)
        self.btn_rec = ttk.Button(row_a, text="開始錄製", width=9, command=lambda: self.on_action("toggle_record", None))
        self.btn_rec.pack(side="left", padx=1)
        ttk.Button(row_a, text="播上次錄檔", width=10, command=lambda: self.on_action("play_last_rec", None)).pack(side="left", padx=1)

        # 勾選開關
        row_chk = ttk.Frame(ctrl, style="Card.TFrame")
        row_chk.pack(fill="x", pady=(4, 0))
        self.var_pity = tk.BooleanVar(value=params.pity_enabled)
        self.var_midair = tk.BooleanVar(value=params.allow_midair_grab)
        self.var_aim = tk.BooleanVar(value=params.aim_assist)
        self.var_cord = tk.BooleanVar(value=params.chute_cord)
        ttk.Checkbutton(row_chk, text="保夾", variable=self.var_pity, command=self._on_check_change).pack(side="left", padx=(0, 6))
        ttk.Checkbutton(row_chk, text="二收", variable=self.var_midair, command=self._on_check_change).pack(side="left", padx=(0, 6))
        ttk.Checkbutton(row_chk, text="瞄準線(L)", variable=self.var_aim, command=self._on_check_change).pack(side="left", padx=(0, 6))
        ttk.Checkbutton(row_chk, text="洞口彈力繩", variable=self.var_cord, command=self._on_check_change).pack(side="left")

        # --- 可捲動參數滑桿區 ---
        outer = ttk.Frame(self.root)
        outer.pack(fill="both", expand=True, padx=8, pady=4)
        canvas = tk.Canvas(outer, bg="#141821", highlightthickness=0)
        sb = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        self.scroll_frame = ttk.Frame(canvas, style="Card.TFrame", padding=6)
        self.scroll_frame.bind(
            "<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        canvas.create_window((0, 0), window=self.scroll_frame, anchor="nw", width=392)
        canvas.configure(yscrollcommand=sb.set)
        canvas.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

        # 滾輪捲動
        def _on_wheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        canvas.bind_all("<MouseWheel>", _on_wheel)

        self._vars: Dict[str, tk.DoubleVar] = {}
        self._val_lbls: Dict[str, Tuple[ttk.Label, str]] = {}

        for group_title, items in SLIDER_GROUPS:
            ttk.Label(self.scroll_frame, text=group_title, style="Head.TLabel").pack(anchor="w", pady=(6, 2))
            for attr, label, lo, hi, step, fmt in items:
                row = ttk.Frame(self.scroll_frame, style="Card.TFrame")
                row.pack(fill="x", pady=1)
                ttk.Label(row, text=label, style="Card.TLabel", width=18).pack(side="left")
                val = float(getattr(self.params, attr))
                var = tk.DoubleVar(value=val)
                self._vars[attr] = var
                vlbl = ttk.Label(row, text=fmt.format(val), style="Card.TLabel", width=9, anchor="e")
                vlbl.pack(side="right")
                self._val_lbls[attr] = (vlbl, fmt)
                sc = ttk.Scale(
                    row,
                    from_=lo,
                    to=hi,
                    variable=var,
                    command=lambda _v, a=attr, s=step: self._on_slider(a, s),
                )
                sc.pack(side="left", fill="x", expand=True, padx=4)

        # 底部操作提示
        tip = ttk.Label(
            self.root,
            text="WASD/QEZC:八向移動 | Space:下爪/二收 | X/Shift:急停 | V:三視角 | R:重置 | Esc:離開",
            foreground="#94a3b8",
            background="#141821",
            font=("Microsoft JhengHei UI", 8),
        )
        tip.pack(fill="x", padx=8, pady=(0, 6))

    @staticmethod
    def _machine_display(key: str) -> str:
        return f"{key} — {MACHINES[key].label}"

    def _on_close(self) -> None:
        self.closed = True
        try:
            self.root.destroy()
        except Exception:
            pass

    def _on_machine_selected(self, _event) -> None:
        raw = self.machine_var.get()
        key = raw.split(" — ")[0].strip()
        if key in MACHINES and key != self.machine:
            self.machine = key
            self.on_action("switch_machine", key)

    def _on_slider(self, attr: str, step: float) -> None:
        if self._syncing:
            return
        raw = float(self._vars[attr].get())
        snapped = round(raw / step) * step
        if attr == "pity_after":
            setattr(self.params, attr, max(1, int(round(snapped))))
            disp_val = float(getattr(self.params, attr))
        else:
            setattr(self.params, attr, float(snapped))
            disp_val = snapped
        lbl, fmt = self._val_lbls[attr]
        lbl.configure(text=fmt.format(disp_val))
        self.on_param_change()

    def _on_check_change(self) -> None:
        if self._syncing:
            return
        self.params.pity_enabled = bool(self.var_pity.get())
        self.params.allow_midair_grab = bool(self.var_midair.get())
        self.params.aim_assist = bool(self.var_aim.get())
        self.params.chute_cord = bool(self.var_cord.get())
        self.on_param_change()

    def bind_params(self, params: ClawParams, machine: str) -> None:
        self.params = params
        self.machine = machine
        self.sync_from_params()

    def sync_from_params(self) -> None:
        if self.closed:
            return
        self._syncing = True
        try:
            self.machine_var.set(self._machine_display(self.machine))
            self.var_pity.set(bool(self.params.pity_enabled))
            self.var_midair.set(bool(self.params.allow_midair_grab))
            self.var_aim.set(bool(self.params.aim_assist))
            self.var_cord.set(bool(self.params.chute_cord))
            for attr, var in self._vars.items():
                v = float(getattr(self.params, attr))
                var.set(v)
                lbl, fmt = self._val_lbls[attr]
                lbl.configure(text=fmt.format(v))
        finally:
            self._syncing = False

    def update_hud(self, tele: Dict[str, object]) -> None:
        if self.closed:
            return
        state_txt = str(tele["state"])
        if tele.get("replaying"):
            state_txt = "🎬 重播錄檔中 (按任意操作鍵立即接管)"
        self.lbl_state.configure(
            text=state_txt,
            foreground="#f97316" if tele.get("pity_ready") else "#fbbf24",
        )
        self.lbl_stats.configure(
            text=f"出貨: {tele['wins']} / {tele['tries']} ({tele['win_rate']:.1f}%) | 投幣: ${tele['spent']}"
        )
        self.lbl_live.configure(
            text=f"目前爪力: {tele['grip_n']:.2f}N | 繩長: {tele['cable_cm']:.1f}cm | 甩幅: {tele['swing_mag']:.1f}°"
        )
        self.lbl_last.configure(text=f"最近結算: {tele['last_event']}")

        pity_after = max(1, int(tele["pity_after"]))
        cm = int(tele["consec_miss"])
        if tele.get("pity_enabled"):
            pct = min(100.0, 100.0 * cm / pity_after)
            self.pity_bar["value"] = pct
            if tele.get("pity_ready"):
                self.lbl_pity.configure(text=f"🔥 保夾已啟動 ({cm}/{pity_after})", foreground="#fb7185")
            else:
                self.lbl_pity.configure(text=f"保夾進度 {cm}/{pity_after}", foreground="#e6ebf5")
        else:
            self.pity_bar["value"] = 0
            self.lbl_pity.configure(text="保夾關閉", foreground="#94a3b8")

        self.btn_rec.configure(text="停止並存檔" if tele.get("recording") else "開始錄製")

    def poll(self) -> bool:
        """在主迴圈單執行緒刷新 UI。若視窗仍開著回傳 True."""
        if self.closed:
            return False
        try:
            self.root.update_idletasks()
            self.root.update()
            return not self.closed
        except tk.TclError:
            self.closed = True
            return False

    def destroy(self) -> None:
        if not self.closed:
            self._on_close()
