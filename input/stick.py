"""USB 實體街機搖桿 + Windows 焦點感知鍵盤輸入.

硬體搖桿偵測優先序 (皆自動降級，免強制安裝額外套件):
1. Windows 原生 XInput (xinput1_4.dll via ctypes) — 免裝任何套件即支援 XInput 街機搖桿/手把
2. pygame.joystick (若有安裝 pygame) — 支援 DirectInput / 通用 USB 搖桿
3. 鍵盤模式 (WASD / 方向鍵 + Space 下爪/二收 + E 急停甩爪 + 1~4 切換視角 + R 重置 + L 輔助線)
"""
from __future__ import annotations

import ctypes
import os
from typing import Dict, Set, Tuple


class _XInputGamepad(ctypes.Structure):
    _fields_ = [
        ("wButtons", ctypes.c_ushort),
        ("bLeftTrigger", ctypes.c_ubyte),
        ("bRightTrigger", ctypes.c_ubyte),
        ("sThumbLX", ctypes.c_short),
        ("sThumbLY", ctypes.c_short),
        ("sThumbRX", ctypes.c_short),
        ("sThumbRY", ctypes.c_short),
    ]


class _XInputState(ctypes.Structure):
    _fields_ = [
        ("dwPacketNumber", ctypes.c_uint),
        ("Gamepad", _XInputGamepad),
    ]


class Stick:
    """回傳標準化雙軸 (ax, ay) ∈ [-1, 1] 與按鈕 (grab, estop, reset)."""

    def __init__(self):
        self.mode = "keyboard"
        self._xinput = None
        self._xinput_idx = -1
        self._pg = None
        self._js = None

        # 1. Windows 原生 XInput (零依賴支援絕大多數 USB 街機搖桿與手把)
        if os.name == "nt":
            for dll_name in ("xinput1_4.dll", "xinput1_3.dll", "xinput9_1_0.dll"):
                try:
                    lib = ctypes.windll.LoadLibrary(dll_name)
                    state = _XInputState()
                    for idx in range(4):
                        if lib.XInputGetState(idx, ctypes.byref(state)) == 0:
                            self._xinput = lib
                            self._xinput_idx = idx
                            self.mode = f"xinput:pad{idx}"
                            break
                    if self._xinput is not None:
                        break
                except Exception:
                    continue

        # 2. pygame fallback (DirectInput / 汎用 HID 街機板)
        if self._xinput is None:
            try:
                import pygame
                pygame.init()
                pygame.joystick.init()
                if pygame.joystick.get_count() > 0:
                    self._js = pygame.joystick.Joystick(0)
                    self._js.init()
                    self._pg = pygame
                    self.mode = f"pygame:{self._js.get_name()}"
            except Exception:
                pass

    def read(self) -> Tuple[float, float, bool, bool, bool]:
        """回傳 (ax, ay, btn_grab, btn_estop, btn_reset)."""
        if self._xinput is not None:
            state = _XInputState()
            if self._xinput.XInputGetState(self._xinput_idx, ctypes.byref(state)) == 0:
                gp = state.Gamepad
                btns = gp.wButtons
                ax = gp.sThumbLX / 32767.0
                ay = gp.sThumbLY / 32767.0
                if abs(ax) < 0.16:
                    ax = 0.0
                if abs(ay) < 0.16:
                    ay = 0.0
                # D-pad (街機搖桿常映射為十字鍵!)
                if btns & 0x0004:
                    ax = -1.0
                elif btns & 0x0008:
                    ax = 1.0
                if btns & 0x0001:
                    ay = 1.0
                elif btns & 0x0002:
                    ay = -1.0
                grab = bool(btns & 0x1000)   # A 鍵
                estop = bool(btns & 0x2000)  # B 鍵
                reset = bool(btns & 0x4000)  # X 鍵
                return ax, ay, grab, estop, reset
            return 0.0, 0.0, False, False, False

        if self._js is not None:
            import pygame
            pygame.event.pump()
            ax = self._js.get_axis(0) if self._js.get_numaxes() > 0 else 0.0
            ay = -self._js.get_axis(1) if self._js.get_numaxes() > 1 else 0.0
            if abs(ax) < 0.12:
                ax = 0.0
            if abs(ay) < 0.12:
                ay = 0.0
            if self._js.get_numhats() > 0:
                hx, hy = self._js.get_hat(0)
                if hx:
                    ax = float(hx)
                if hy:
                    ay = float(hy)
            grab = bool(self._js.get_button(0)) if self._js.get_numbuttons() > 0 else False
            estop = bool(self._js.get_button(1)) if self._js.get_numbuttons() > 1 else False
            reset = bool(self._js.get_button(2)) if self._js.get_numbuttons() > 2 else False
            return ax, ay, grab, estop, reset

        return 0.0, 0.0, False, False, False

    def __repr__(self) -> str:
        return f"Stick(mode={self.mode})"


def _foreground_pid() -> int | None:
    if os.name != "nt":
        return None
    try:
        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return None
        pid = ctypes.c_ulong(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        return int(pid.value)
    except Exception:
        return None


def poll_keyboard(require_own_focus: bool = True, allowed_pids: Set[int] | None = None) -> Dict[str, bool]:
    """讀取鍵盤狀態。預設僅在本程式視窗 (3D 視窗或調台面板) 為前景焦點時響應，避免在其他軟體打字誤觸."""
    if os.name != "nt":
        return {}
    if require_own_focus:
        fg_pid = _foreground_pid()
        valid = allowed_pids or {os.getpid()}
        if fg_pid is not None and fg_pid not in valid:
            return {}
    try:
        get = ctypes.windll.user32.GetAsyncKeyState
    except Exception:
        return {}

    def down(vk: int) -> bool:
        try:
            return bool(get(vk) & 0x8000)
        except Exception:
            return False

    q = down(0x51)  # Q: 左上 (左+深)
    e = down(0x45)  # E: 右上 (右+深)
    z = down(0x5A)  # Z: 左下 (左+近)
    c = down(0x43)  # C: 右下 (右+近)

    return {
        "left": down(0x25) or down(0x41) or q or z,      # Left / A / Q / Z
        "right": down(0x27) or down(0x44) or e or c,     # Right / D / E / C
        "up": down(0x26) or down(0x57) or q or e,        # Up / W / Q / E (+Y 深處)
        "down": down(0x28) or down(0x53) or z or c,      # Down / S / Z / C (-Y 近處)
        "space": down(0x20),                             # 下爪 / 二收
        "estop": down(0x58) or down(0x10),               # X / Shift: 急停甩爪
        "r": down(0x52),                                 # 重置機台擺位
        "l": down(0x4C),                                 # 切換瞄準輔助線
        "v": down(0x56),                                 # 切換單視角 / 三視角同屏
        "quit": down(0x1B),                              # Esc: 離開
        "cam0": down(0x30),                              # 重置全部三視角鏡頭
        "cam1": down(0x31),                              # 正面視角
        "cam2": down(0x32),                              # 側面視角
        "cam3": down(0x33),                              # 俯視視角
        "cam4": down(0x34),                              # 洞口特寫
    }
