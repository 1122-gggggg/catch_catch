"""catch_catch — 玩家友善街機控制面板 (遊玩大廳 + 虛擬搖桿 + 台主進階調台 + 獎品收藏櫃).

分頁設計讓一般使用者 5 秒上手，硬核玩家仍擁有完整物理調台權限：
- Tab 1「🕹️ 遊玩大廳」：選機台、選難度、模擬代幣/保夾進度、滑鼠可按的虛擬八向街機搖桿與紅色下爪鍵、音效/倒數/三視角開關與玩法教學
- Tab 2「⚙️ 台主調台」：全 8 大類 + 防甩片/彈力繩/內丟/轉爪即時滑桿，支援 JSON 匯出/匯入機台設定
- Tab 3「🏆 收藏回放」：本機永久存檔獎品收藏櫃、最近 30 局戰績、操作錄製與循環重播
"""
from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Callable, Dict, List, Optional, Tuple

from model.builder import MACHINES
from sim.params import ClawParams, PRESETS
from train.profile import PlayerProfile


MACHINE_TIPS: Dict[str, str] = {
    "ufo": "🧸 台灣綜合台：夾起娃娃或公仔盒帶到左前洞口。標準台上升後會轉弱爪，善用甩爪或二收！",
    "box": "📦 公仔盒技術台：標準盒與長盒搭配高/低擋板，練習捏角、翻盒、拖進洞口。",
    "yama": "🏔️ 山崩檯：推倒或拉動上層/邊緣盒子，引發連鎖崩落衝進左前洞口！",
    "bridge": "🌉 日本橋渡し：日系雙爪！抓角落讓盒子旋轉對準雙桿縫隙，或把一端推進縫裡掉落出貨。",
    "mae": "📐 日本前落とし：用雙爪把盒子一點一點往前頂過橘色防滑條，使其翻落前方洞槽。",
    "hook": "🪝 日本 D-環掛鉤台：把單邊爪尖伸進金色圓環內往前勾動，把整組掛環拉離矽膠桿！",
}

MACHINE_SHORT_CARDS: List[Tuple[str, str]] = [
    ("ufo", "🧸 台灣綜合台"),
    ("box", "📦 公仔盒台"),
    ("yama", "🏔️ 山崩檯"),
    ("bridge", "🌉 日本橋渡し"),
    ("mae", "📐 日本前落"),
    ("hook", "🪝 日本掛環"),
]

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
        profile: PlayerProfile,
        on_param_change: Callable[[], None],
        on_action: Callable[[str, Optional[str]], None],
    ):
        self.params = params
        self.machine = machine
        self.profile = profile
        self.on_param_change = on_param_change
        self.on_action = on_action
        self.closed = False
        self._syncing = False

        # 虛擬街機搖桿即時狀態 (讓一般使用者用滑鼠也能直接遊玩!)
        self._vix = 0.0
        self._viy = 0.0
        self._vgrab = False
        self._vestop = False

        self.root = tk.Tk()
        self.root.title("catch_catch — 台灣實戰夾娃娃機")
        self.root.geometry("430x780+18+24")
        self.root.configure(bg="#121620")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        # 避免按 Space 下爪時誤觸發上一次點過的按鈕
        self.root.bind_class("TButton", "<KeyPress-space>", lambda _e: "break")
        self.root.bind_class("TCheckbutton", "<KeyPress-space>", lambda _e: "break")
        self.root.bind_class("Button", "<KeyPress-space>", lambda _e: "break")

        self._setup_style()
        self._build_top_hud()

        self.nb = ttk.Notebook(self.root)
        self.nb.pack(fill="both", expand=True, padx=8, pady=(4, 6))

        self.tab_play = ttk.Frame(self.nb, style="TFrame")
        self.tab_pro = ttk.Frame(self.nb, style="TFrame")
        self.tab_records = ttk.Frame(self.nb, style="TFrame")
        self.nb.add(self.tab_play, text=" 🕹️ 遊玩大廳 ")
        self.nb.add(self.tab_pro, text=" ⚙️ 台主調台 ")
        self.nb.add(self.tab_records, text=" 🏆 收藏回放 ")

        self._build_play_tab()
        self._build_pro_tab()
        self._build_records_tab()
        self.refresh_profile_views()

    def _setup_style(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("TFrame", background="#121620")
        style.configure("Card.TFrame", background="#1b2232")
        style.configure("TNotebook", background="#121620", borderwidth=0)
        style.configure("TNotebook.Tab", background="#1b2232", foreground="#cbd5e1", padding=(8, 5), font=("Microsoft JhengHei UI", 9, "bold"))
        style.map("TNotebook.Tab", background=[("selected", "#2563eb")], foreground=[("selected", "#ffffff")])
        style.configure("TLabel", background="#121620", foreground="#e6ebf5", font=("Microsoft JhengHei UI", 9))
        style.configure("Card.TLabel", background="#1b2232", foreground="#e6ebf5", font=("Microsoft JhengHei UI", 9))
        style.configure("Sub.TLabel", background="#1b2232", foreground="#94a3b8", font=("Microsoft JhengHei UI", 8))
        style.configure("Head.TLabel", background="#1b2232", foreground="#7dd3fc", font=("Microsoft JhengHei UI", 9, "bold"))
        style.configure("Big.TLabel", background="#1b2232", foreground="#fbbf24", font=("Microsoft JhengHei UI", 10, "bold"))
        style.configure("TButton", font=("Microsoft JhengHei UI", 9))
        style.configure("TCheckbutton", background="#1b2232", foreground="#e6ebf5", font=("Microsoft JhengHei UI", 9))

    def _build_top_hud(self) -> None:
        hud = ttk.Frame(self.root, style="Card.TFrame", padding=8)
        hud.pack(fill="x", padx=8, pady=(8, 2))

        row1 = ttk.Frame(hud, style="Card.TFrame")
        row1.pack(fill="x")
        self.lbl_state = ttk.Label(row1, text="待機瞄準 — 準備夾取！", style="Big.TLabel")
        self.lbl_state.pack(side="left")
        self.lbl_timer = ttk.Label(row1, text="自由練習", style="Head.TLabel")
        self.lbl_timer.pack(side="right")

        row2 = ttk.Frame(hud, style="Card.TFrame")
        row2.pack(fill="x", pady=(3, 0))
        self.lbl_wallet = ttk.Label(row2, text="🪙 代幣: $500 | 🎁 出貨: 0", style="Card.TLabel")
        self.lbl_wallet.pack(side="left")
        tk.Button(
            row2, text="+免費領$500", bg="#0f766e", fg="#ffffff", relief="flat",
            font=("Microsoft JhengHei UI", 8, "bold"), padx=6, pady=1, cursor="hand2",
            command=lambda: self.on_action("add_coins", None),
        ).pack(side="right")

        self.lbl_live = ttk.Label(hud, text="台面剩餘: 5/5 | 本次勝率: 0% | 甩幅: 0.0°", style="Sub.TLabel")
        self.lbl_live.pack(anchor="w", pady=(2, 2))

        pity_row = ttk.Frame(hud, style="Card.TFrame")
        pity_row.pack(fill="x")
        self.lbl_pity = ttk.Label(pity_row, text="保夾 $0 / $80", style="Card.TLabel")
        self.lbl_pity.pack(side="left")
        self.pity_bar = ttk.Progressbar(pity_row, length=230, mode="determinate", maximum=100)
        self.pity_bar.pack(side="right", fill="x", expand=True, padx=(8, 0))

    def _build_play_tab(self) -> None:
        # 1. 選機台卡片 (2x3)
        card_m = ttk.Frame(self.tab_play, style="Card.TFrame", padding=8)
        card_m.pack(fill="x", pady=(6, 4))
        ttk.Label(card_m, text="選擇機台 (點擊即秒換台)", style="Head.TLabel").pack(anchor="w", pady=(0, 4))

        grid_m = ttk.Frame(card_m, style="Card.TFrame")
        grid_m.pack(fill="x")
        self._machine_btns: Dict[str, tk.Button] = {}
        for idx, (mkey, label) in enumerate(MACHINE_SHORT_CARDS):
            r, c = divmod(idx, 3)
            b = tk.Button(
                grid_m, text=label, bg="#263147", fg="#f1f5f9", activebackground="#3b82f6",
                activeforeground="#ffffff", relief="flat", font=("Microsoft JhengHei UI", 9, "bold"),
                pady=5, cursor="hand2", command=lambda k=mkey: self.on_action("switch_machine", k),
            )
            b.grid(row=r, column=c, sticky="ew", padx=2, pady=2)
            self._machine_btns[mkey] = b
        for c in range(3):
            grid_m.columnconfigure(c, weight=1)

        self.lbl_tip = ttk.Label(card_m, text=MACHINE_TIPS.get(self.machine, ""), style="Sub.TLabel", wraplength=385)
        self.lbl_tip.pack(anchor="w", pady=(5, 0))

        # 2. 難度一鍵選單
        card_d = ttk.Frame(self.tab_play, style="Card.TFrame", padding=8)
        card_d.pack(fill="x", pady=4)
        ttk.Label(card_d, text="選擇難度 / 場地設定", style="Head.TLabel").pack(anchor="w", pady=(0, 4))

        row_d1 = ttk.Frame(card_d, style="Card.TFrame")
        row_d1.pack(fill="x")
        diff_specs = [
            ("kind", "🟢 新手良心", "#15803d"),
            ("standard", "🟡 台灣標準", "#b45309"),
            ("anti_whip", "🟠 防甩技術", "#c2410c"),
            ("hell", "🔴 地獄魔鬼", "#b91c1c"),
        ]
        for pkey, txt, bg in diff_specs:
            tk.Button(
                row_d1, text=txt, bg=bg, fg="#ffffff", relief="flat",
                font=("Microsoft JhengHei UI", 8, "bold"), pady=4, cursor="hand2",
                command=lambda k=pkey: self.on_action("preset", k),
            ).pack(side="left", fill="x", expand=True, padx=2)

        row_d2 = ttk.Frame(card_d, style="Card.TFrame")
        row_d2.pack(fill="x", pady=(4, 0))
        ttk.Button(row_d2, text="💨 純甩爪練功", command=lambda: self.on_action("preset", "whip")).pack(side="left", fill="x", expand=True, padx=2)
        ttk.Button(row_d2, text="🇯🇵 日系雙爪", command=lambda: self.on_action("preset", "jp_ufo")).pack(side="left", fill="x", expand=True, padx=2)
        ttk.Button(row_d2, text="🎲 隨機台主", command=lambda: self.on_action("randomize", None)).pack(side="left", fill="x", expand=True, padx=2)

        # 3. 虛擬街機搖桿 + 超大紅色下爪鍵 (滑鼠按住直接玩!)
        card_pad = ttk.Frame(self.tab_play, style="Card.TFrame", padding=8)
        card_pad.pack(fill="x", pady=4)
        ttk.Label(card_pad, text="虛擬街機操控 (支援滑鼠按住 / 鍵盤 WASD+QEZC / USB 搖桿)", style="Head.TLabel").pack(anchor="w", pady=(0, 6))

        pad_body = ttk.Frame(card_pad, style="Card.TFrame")
        pad_body.pack(fill="x")

        dpad = ttk.Frame(pad_body, style="Card.TFrame")
        dpad.pack(side="left", padx=(2, 10))
        pad_layout = [
            [("↖\nQ", -1.0, 1.0), ("⬆\nW", 0.0, 1.0), ("↗\nE", 1.0, 1.0)],
            [("⬅\nA", -1.0, 0.0), ("⏹\n急停", None, None), ("➡\nD", 1.0, 0.0)],
            [("↙\nZ", -1.0, -1.0), ("⬇\nS", 0.0, -1.0), ("↘\nC", 1.0, -1.0)],
        ]
        for r, row_items in enumerate(pad_layout):
            for c, (txt, vx, vy) in enumerate(row_items):
                is_stop = vx is None
                btn = tk.Button(
                    dpad, text=txt, width=5, height=2,
                    bg="#475569" if is_stop else "#2b3752",
                    fg="#ffffff", activebackground="#38bdf8",
                    relief="raised", bd=2, font=("Microsoft JhengHei UI", 8, "bold"),
                    cursor="hand2",
                )
                btn.grid(row=r, column=c, padx=2, pady=2)
                if is_stop:
                    btn.bind("<ButtonPress-1>", lambda _e: self._set_vestop(True))
                    btn.bind("<ButtonRelease-1>", lambda _e: self._set_vestop(False))
                    btn.bind("<Leave>", lambda _e: self._set_vestop(False))
                else:
                    btn.bind("<ButtonPress-1>", lambda _e, x=vx, y=vy: self._set_vdir(x, y))
                    btn.bind("<ButtonRelease-1>", lambda _e: self._set_vdir(0.0, 0.0))
                    btn.bind("<Leave>", lambda _e: self._set_vdir(0.0, 0.0))

        action_col = ttk.Frame(pad_body, style="Card.TFrame")
        action_col.pack(side="left", fill="both", expand=True)

        grab_btn = tk.Button(
            action_col,
            text="🔴 下爪 / 空中二收\n(按住或按 Space)",
            bg="#dc2626", fg="#ffffff", activebackground="#ef4444", activeforeground="#ffffff",
            relief="raised", bd=3, font=("Microsoft JhengHei UI", 11, "bold"),
            height=3, cursor="hand2",
        )
        grab_btn.pack(fill="x", pady=(2, 6))
        grab_btn.bind("<ButtonPress-1>", lambda _e: self._set_vgrab(True))
        grab_btn.bind("<ButtonRelease-1>", lambda _e: self._set_vgrab(False))
        grab_btn.bind("<Leave>", lambda _e: self._set_vgrab(False))

        sub_act = ttk.Frame(action_col, style="Card.TFrame")
        sub_act.pack(fill="x")
        ttk.Button(sub_act, text="🔄 重置擺位 (R)", command=lambda: self.on_action("reset", None)).pack(side="left", fill="x", expand=True, padx=(0, 3))
        ttk.Button(sub_act, text="🤖 AI示範", command=lambda: self.on_action("auto", None)).pack(side="left", fill="x", expand=True, padx=(3, 0))

        # 4. 視角 & 常用開關 & 教學
        card_opt = ttk.Frame(self.tab_play, style="Card.TFrame", padding=8)
        card_opt.pack(fill="x", pady=4)

        row_cam = ttk.Frame(card_opt, style="Card.TFrame")
        row_cam.pack(fill="x", pady=(0, 5))
        ttk.Button(row_cam, text="👁️ 三視角/單視角(V)", command=lambda: self.on_action("toggle_multiview", None)).pack(side="left", fill="x", expand=True, padx=1)
        ttk.Button(row_cam, text="🔄 重置三鏡頭(0)", command=lambda: self.on_action("reset_cams", None)).pack(side="left", fill="x", expand=True, padx=1)
        ttk.Button(row_cam, text="📖 玩法教學", command=self._show_help).pack(side="left", padx=1)

        row_cam2 = ttk.Frame(card_opt, style="Card.TFrame")
        row_cam2.pack(fill="x", pady=(0, 5))
        for cam_key, txt in [("front", "1正面"), ("side", "2側面"), ("top", "3俯視"), ("chute", "4洞口特寫")]:
            ttk.Button(row_cam2, text=txt, command=lambda c=cam_key: self.on_action("cam", c)).pack(side="left", fill="x", expand=True, padx=1)

        row_sw = ttk.Frame(card_opt, style="Card.TFrame")
        row_sw.pack(fill="x")
        self.var_sound = tk.BooleanVar(value=self.profile.sound_enabled)
        self.var_timer = tk.BooleanVar(value=self.profile.timer_enabled)
        self.var_aim = tk.BooleanVar(value=self.params.aim_assist)
        ttk.Checkbutton(row_sw, text="🔊 街機音效", variable=self.var_sound, command=lambda: self.on_action("toggle_sound", "1" if self.var_sound.get() else "0")).pack(side="left", padx=(0, 8))
        ttk.Checkbutton(row_sw, text="⏱️ 30秒倒數", variable=self.var_timer, command=lambda: self.on_action("toggle_timer", "1" if self.var_timer.get() else "0")).pack(side="left", padx=(0, 8))
        ttk.Checkbutton(row_sw, text="🎯 瞄準雷射(L)", variable=self.var_aim, command=self._on_check_change).pack(side="left")

        self._highlight_machine_button()

    def _build_pro_tab(self) -> None:
        top = ttk.Frame(self.tab_pro, style="Card.TFrame", padding=6)
        top.pack(fill="x", pady=(6, 4))

        row_chk = ttk.Frame(top, style="Card.TFrame")
        row_chk.pack(fill="x", pady=(0, 4))
        self.var_pity = tk.BooleanVar(value=self.params.pity_enabled)
        self.var_midair = tk.BooleanVar(value=self.params.allow_midair_grab)
        self.var_cord = tk.BooleanVar(value=self.params.chute_cord)
        ttk.Checkbutton(row_chk, text="啟用保夾", variable=self.var_pity, command=self._on_check_change).pack(side="left", padx=(0, 8))
        ttk.Checkbutton(row_chk, text="允許二收", variable=self.var_midair, command=self._on_check_change).pack(side="left", padx=(0, 8))
        ttk.Checkbutton(row_chk, text="洞口彈力繩", variable=self.var_cord, command=self._on_check_change).pack(side="left")

        row_io = ttk.Frame(top, style="Card.TFrame")
        row_io.pack(fill="x")
        ttk.Button(row_io, text="💾 匯出機台參數", command=self._export_params_json).pack(side="left", fill="x", expand=True, padx=2)
        ttk.Button(row_io, text="📂 匯入機台參數", command=self._import_params_json).pack(side="left", fill="x", expand=True, padx=2)
        ttk.Button(row_io, text="🎲 隨機化", command=lambda: self.on_action("randomize", None)).pack(side="left", padx=2)

        outer = ttk.Frame(self.tab_pro)
        outer.pack(fill="both", expand=True)
        canvas = tk.Canvas(outer, bg="#121620", highlightthickness=0)
        sb = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        self.scroll_frame = ttk.Frame(canvas, style="Card.TFrame", padding=6)
        self.scroll_frame.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=self.scroll_frame, anchor="nw", width=386)
        canvas.configure(yscrollcommand=sb.set)
        canvas.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

        def _on_wheel(event):
            if self.nb.index(self.nb.select()) == 1:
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
                    row, from_=lo, to=hi, variable=var,
                    command=lambda _v, a=attr, s=step: self._on_slider(a, s),
                )
                sc.pack(side="left", fill="x", expand=True, padx=4)

    def _build_records_tab(self) -> None:
        # 錄製與回放控制
        rec_card = ttk.Frame(self.tab_records, style="Card.TFrame", padding=8)
        rec_card.pack(fill="x", pady=(6, 4))
        ttk.Label(rec_card, text="🎬 精采操作錄製與重播", style="Head.TLabel").pack(anchor="w", pady=(0, 4))
        row_r = ttk.Frame(rec_card, style="Card.TFrame")
        row_r.pack(fill="x")
        self.btn_rec = ttk.Button(row_r, text="⏺ 開始錄製", command=lambda: self.on_action("toggle_record", None))
        self.btn_rec.pack(side="left", fill="x", expand=True, padx=2)
        ttk.Button(row_r, text="▶ 重播上次錄檔", command=lambda: self.on_action("play_last_rec", None)).pack(side="left", fill="x", expand=True, padx=2)
        ttk.Button(row_r, text="🗑 清除紀錄", command=self._confirm_clear_stats).pack(side="left", padx=2)

        # 獎品收藏櫃
        col_card = ttk.Frame(self.tab_records, style="Card.TFrame", padding=8)
        col_card.pack(fill="x", pady=4)
        self.lbl_career = ttk.Label(col_card, text="生涯總計: 0 次 / 0 出貨 (0.0%)", style="Head.TLabel")
        self.lbl_career.pack(anchor="w", pady=(0, 4))
        self.txt_collection = tk.Text(
            col_card, height=8, bg="#0f1522", fg="#fde68a", relief="flat",
            font=("Microsoft JhengHei UI", 9), state="disabled", wrap="word",
        )
        self.txt_collection.pack(fill="x")

        # 最近紀錄
        hist_card = ttk.Frame(self.tab_records, style="Card.TFrame", padding=8)
        hist_card.pack(fill="both", expand=True, pady=4)
        ttk.Label(hist_card, text="📜 最近對戰紀錄 (最新 30 局)", style="Head.TLabel").pack(anchor="w", pady=(0, 4))
        self.txt_history = tk.Text(
            hist_card, bg="#0f1522", fg="#cbd5e1", relief="flat",
            font=("Microsoft JhengHei UI", 9), state="disabled", wrap="word",
        )
        self.txt_history.pack(fill="both", expand=True)

    # --- 虛擬搖桿回呼 ---
    def _set_vdir(self, vx: float, vy: float) -> None:
        self._vix = vx
        self._viy = vy

    def _set_vgrab(self, down: bool) -> None:
        self._vgrab = down

    def _set_vestop(self, down: bool) -> None:
        self._vestop = down

    def virtual_input(self) -> Tuple[float, float, bool, bool]:
        return self._vix, self._viy, self._vgrab, self._vestop

    def _highlight_machine_button(self) -> None:
        for k, btn in self._machine_btns.items():
            if k == self.machine:
                btn.configure(bg="#2563eb", fg="#ffffff")
            else:
                btn.configure(bg="#263147", fg="#e2e8f0")
        self.lbl_tip.configure(text=MACHINE_TIPS.get(self.machine, ""))

    def _show_help(self) -> None:
        messagebox.showinfo(
            "玩法教學 — catch_catch 台灣實戰夾娃娃機",
            "【超簡單上手】\n"
            "1. 移動天車：滑鼠按住左側虛擬方向鍵、或用鍵盤 WASD / 方向鍵 / QEZC 四斜向，亦直接支援 USB 街機搖桿！\n"
            "2. 看三視角對準：左側正面 + 右上左45° + 右下右45°，搭配地面雷射準心，完全不需切視角就能精準對位！\n"
            "3. 下爪與二收：按紅色大按鈕或 Space 下爪；下降途中再按一次可「空中二收」精準捏角！\n"
            "4. 甩爪技巧：左右快速反推或按「急停 (X / Shift)」激發單擺擺幅，趁擺盪瞬間下爪把獎品甩進左前洞口！\n"
            "5. 保夾機制：連續未出貨達保夾金額後，自動啟動最強保夾爪力直到出貨！\n\n"
            "【想自訂台主設定？】\n"
            "切換上方「⚙️ 台主調台」分頁，可即時調整防甩片、洞口彈力繩、一段/二段爪力、內丟、轉爪與全部物理參數！",
            parent=self.root,
        )

    def _export_params_json(self) -> None:
        path = filedialog.asksaveasfilename(
            parent=self.root,
            title="匯出機台物理參數",
            defaultextension=".json",
            filetypes=[("JSON 機台設定檔", "*.json")],
            initialfile=f"claw_{self.machine}_preset.json",
        )
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(self.params.to_json())
            messagebox.showinfo("匯出成功", f"已將目前機台參數儲存至：\n{path}", parent=self.root)
        except Exception as e:
            messagebox.showerror("匯出失敗", str(e), parent=self.root)

    def _import_params_json(self) -> None:
        path = filedialog.askopenfilename(
            parent=self.root,
            title="載入機台物理參數",
            filetypes=[("JSON 機台設定檔", "*.json")],
        )
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                loaded = ClawParams.from_json(f.read())
            for k in ClawParams.__dataclass_fields__:
                setattr(self.params, k, getattr(loaded, k))
            self.on_param_change()
            self.sync_from_params()
            messagebox.showinfo("載入成功", "已套用自訂機台設定！", parent=self.root)
        except Exception as e:
            messagebox.showerror("載入失敗", str(e), parent=self.root)

    def _confirm_clear_stats(self) -> None:
        if messagebox.askyesno("清除紀錄", "確定要清除所有本機獎品收藏與戰績紀錄嗎？", parent=self.root):
            self.on_action("clear_stats", None)

    def _on_close(self) -> None:
        self.closed = True
        try:
            self.root.destroy()
        except Exception:
            pass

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
        self._highlight_machine_button()
        self.sync_from_params()

    def sync_from_params(self) -> None:
        if self.closed:
            return
        self._syncing = True
        try:
            self.var_pity.set(bool(self.params.pity_enabled))
            self.var_midair.set(bool(self.params.allow_midair_grab))
            self.var_aim.set(bool(self.params.aim_assist))
            self.var_cord.set(bool(self.params.chute_cord))
            self.var_sound.set(bool(self.profile.sound_enabled))
            self.var_timer.set(bool(self.profile.timer_enabled))
            for attr, var in self._vars.items():
                v = float(getattr(self.params, attr))
                var.set(v)
                lbl, fmt = self._val_lbls[attr]
                lbl.configure(text=fmt.format(v))
        finally:
            self._syncing = False

    def refresh_profile_views(self) -> None:
        if self.closed:
            return
        p = self.profile
        self.lbl_career.configure(
            text=f"🏆 生涯累計: {p.total_wins} 出貨 / {p.total_tries} 次 ({p.win_rate:.1f}%) | 累計投入 ${p.total_spent}"
        )
        self.txt_collection.configure(state="normal")
        self.txt_collection.delete("1.0", "end")
        if not p.collection:
            self.txt_collection.insert("end", "尚未夾中任何獎品 — 快到遊玩大廳挑戰你的第一隻吧！\n")
        else:
            items = sorted(p.collection.items(), key=lambda kv: -kv[1])
            for name, cnt in items:
                self.txt_collection.insert("end", f"  🎁 {name}  × {cnt}\n")
        self.txt_collection.configure(state="disabled")

        self.txt_history.configure(state="normal")
        self.txt_history.delete("1.0", "end")
        if not p.recent_history:
            self.txt_history.insert("end", "尚無對戰紀錄。\n")
        else:
            self.txt_history.insert("end", "\n".join(p.recent_history))
        self.txt_history.configure(state="disabled")

    def update_hud(self, tele: Dict[str, object]) -> None:
        if self.closed:
            return
        state_txt = str(tele["state"])
        if tele.get("replaying"):
            state_txt = "🎬 重播精采片段中 (按操作鍵接管)"
        self.lbl_state.configure(
            text=state_txt,
            foreground="#f97316" if tele.get("pity_ready") else "#fbbf24",
        )
        if tele.get("timer_enabled"):
            tl = float(tele["timer_left"])
            self.lbl_timer.configure(
                text=f"⏱️ {tl:04.1f}s",
                foreground="#fb7185" if tl <= 7.0 else "#7dd3fc",
            )
        else:
            self.lbl_timer.configure(text="無限時練習", foreground="#94a3b8")

        self.lbl_wallet.configure(
            text=f"🪙 代幣: ${self.profile.coins} | 🎁 總出貨: {self.profile.total_wins}"
        )
        self.lbl_live.configure(
            text=f"剩餘商品: {tele['remaining_prizes']}/{tele['total_prizes']} | 本場: {tele['wins']}/{tele['tries']} | 甩幅: {tele['swing_mag']:.1f}°"
        )

        pity_after = max(1, int(tele["pity_after"]))
        cm = int(tele["consec_miss"])
        cur_amt, max_amt = cm * 10, pity_after * 10
        if tele.get("pity_enabled"):
            pct = min(100.0, 100.0 * cm / pity_after)
            self.pity_bar["value"] = pct
            if tele.get("pity_ready"):
                self.lbl_pity.configure(text=f"🔥 保夾啟動！(${cur_amt}/${max_amt})", foreground="#fb7185")
            else:
                self.lbl_pity.configure(text=f"保夾金額 ${cur_amt} / ${max_amt}", foreground="#e6ebf5")
        else:
            self.pity_bar["value"] = 0
            self.lbl_pity.configure(text="本台無保夾", foreground="#94a3b8")

        self.btn_rec.configure(text="⏹ 停止並存檔" if tele.get("recording") else "⏺ 開始錄製")

    def poll(self) -> bool:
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
