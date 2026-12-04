"""USB 實體搖桿: pygame(若有) -> inputs -> 鍵盤 fallback. 输出 [-1,1] 雙軸 + 按鈕."""
import os

class Stick:
    def __init__(self):
        self.mode = "keyboard"
        self._pg = None
        self._js = None
        try:
            import pygame
            pygame.init()
            pygame.joystick.init()
            if pygame.joystick.get_count() > 0:
                self._js = pygame.joystick.Joystick(0)
                self._js.init()
                self._pg = pygame
                self.mode = "pygame:%s" % self._js.get_name()
        except Exception:
            pass
        if self._js is None:
            try:
                import inputs
                ds = inputs.devices.gamepads
                if ds:
                    self.mode = "inputs:%s" % ds[0]
            except Exception:
                pass

    def read(self):
        """回傳 (ax, ay, btn_grab, btn_estop). 鍵盤: WASD/方向鍵 + Space=下爪 + E=急停."""
        if self._js is not None:
            import pygame
            pygame.event.pump()
            ax = self._js.get_axis(0) if self._js.get_numaxes() > 0 else 0.0
            ay = -self._js.get_axis(1) if self._js.get_numaxes() > 1 else 0.0
            grab = bool(self._js.get_button(0)) if self._js.get_numbuttons() > 0 else False
            estop = bool(self._js.get_button(1)) if self._js.get_numbuttons() > 1 else False
            return ax, ay, grab, estop
        # keyboard fallback (main.py 用 mujoco viewer key callback 餵入, 此處回零)
        return 0.0, 0.0, False, False

    def __repr__(self):
        return "Stick(mode=%s)" % self.mode
