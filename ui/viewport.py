"""專用 GLFW + MuJoCo 3D 遊戲視窗 (支援 正面 + 左45° + 右45° 三視角同屏!).

設計重點：
- 單執行緒同步渲染，杜絕 launch_passive 多執行緒讀寫 data/user_scn 造成的閃色與半透明破圖
- 完全接管 WASD/方向鍵/Space/E/R/L/V/0-4，絕不觸發 MuJoCo 內建 Wireframe/Additive/Segment 除錯快捷鍵
- 預設開啟「三視角同屏」：左側大畫面=正面主視角，右上=往左45°視角，右下=往右45°視角，三格同步顯示 3D 瞄準雷射
- 滑鼠可在任一視角格內獨立左鍵拖曳旋轉、右鍵/中鍵平移、滾輪縮放；按 V 隨時切換單視角／三視角同屏
- 內建穩定即時 HUD 疊字 (mjr_overlay) + 免關窗秒切機台 (rebind)
"""
from __future__ import annotations

from typing import Dict, Tuple

import glfw
import mujoco
import numpy as np

from sim.engine import CAMERA_PRESETS
from sim.fsm import State


# 側 45° 副鏡頭預設 (避開機台 42° 鋁柱死角，讓爪子與商品 100% 無遮擋清晰可見!)
SUB_CAMERA_LEFT45 = (52.0, -20.0, 1.48, (0.0, 0.0, 0.42))
SUB_CAMERA_RIGHT45 = (128.0, -20.0, 1.48, (0.0, 0.0, 0.42))


class ClawViewport:
    def __init__(
        self,
        model: mujoco.MjModel,
        title: str = "catch_catch — 高擬真 3D 夾娃娃機模擬器 (正面 + 左45° + 右45°)",
        width: int = 1140,
        height: int = 780,
        pos: Tuple[int, int] = (458, 24),
        cam_preset: str = "front",
        multi_view: bool = True,
    ):
        if not glfw.init():
            raise RuntimeError("GLFW initialization failed")

        glfw.window_hint(glfw.SAMPLES, 4)
        glfw.window_hint(glfw.VISIBLE, glfw.TRUE)
        self.window = glfw.create_window(width, height, title, None, None)
        if not self.window:
            glfw.terminate()
            raise RuntimeError("Failed to create GLFW 3D window")

        try:
            glfw.set_window_pos(self.window, pos[0], pos[1])
        except Exception:
            pass

        glfw.make_context_current(self.window)
        glfw.swap_interval(1)  # VSync 穩定畫面，防撕裂閃爍

        self.model = model
        self.multi_view = multi_view

        # 三顆獨立鏡頭: 主視角 (正面) + 左45° + 右45°
        self.cam = mujoco.MjvCamera()
        self.cam_left45 = mujoco.MjvCamera()
        self.cam_right45 = mujoco.MjvCamera()
        for c in (self.cam, self.cam_left45, self.cam_right45):
            mujoco.mjv_defaultCamera(c)

        self.opt = mujoco.MjvOption()
        mujoco.mjv_defaultOption(self.opt)
        self._lock_clean_visual_flags()

        self.scn = mujoco.MjvScene(model, maxgeom=2000)
        self._lock_clean_scene_flags()
        self.con = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)

        # 滑鼠鏡頭拖曳狀態 (支援在三視角任一格內獨立操作該格鏡頭)
        self._btn_left = False
        self._btn_right = False
        self._btn_middle = False
        self._active_cam: mujoco.MjvCamera = self.cam
        self._last_x = 0.0
        self._last_y = 0.0

        glfw.set_mouse_button_callback(self.window, self._on_mouse_button)
        glfw.set_cursor_pos_callback(self.window, self._on_cursor_pos)
        glfw.set_scroll_callback(self.window, self._on_scroll)

        self.set_camera(cam_preset)
        self.reset_sub_cameras()
        self._closed = False

    def _lock_clean_visual_flags(self) -> None:
        """鎖定乾淨寫實的渲染旗標，永不誤開線框/全透明/隨機分色."""
        self.opt.flags[:] = 0
        self.opt.flags[mujoco.mjtVisFlag.mjVIS_TEXTURE] = 1
        self.opt.flags[mujoco.mjtVisFlag.mjVIS_STATIC] = 1
        self.opt.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = 1
        self.opt.flags[mujoco.mjtVisFlag.mjVIS_SKIN] = 1
        self.opt.geomgroup[:] = 1

    def _lock_clean_scene_flags(self) -> None:
        self.scn.flags[:] = 0
        self.scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1
        self.scn.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 1
        self.scn.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 1
        self.scn.flags[mujoco.mjtRndFlag.mjRND_CULL_FACE] = 1

    def rebind(self, model: mujoco.MjModel, cam_preset: str | None = None) -> None:
        """在同一視窗內秒切不同機台模型，免關閉重開視窗."""
        glfw.make_context_current(self.window)
        if self.con is not None:
            self.con.free()
        self.model = model
        self.scn = mujoco.MjvScene(model, maxgeom=2000)
        self._lock_clean_scene_flags()
        self.con = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
        if cam_preset:
            self.set_camera(cam_preset)
        self.reset_sub_cameras()

    @staticmethod
    def _apply_cam_tuple(cam: mujoco.MjvCamera, spec: Tuple[float, float, float, Tuple[float, float, float]]) -> None:
        az, el, dist, look = spec
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.azimuth = az
        cam.elevation = el
        cam.distance = dist
        cam.lookat[:] = look

    def set_camera(self, preset_name: str) -> None:
        self._apply_cam_tuple(self.cam, CAMERA_PRESETS.get(preset_name, CAMERA_PRESETS["front"]))

    def reset_sub_cameras(self) -> None:
        self._apply_cam_tuple(self.cam_left45, SUB_CAMERA_LEFT45)
        self._apply_cam_tuple(self.cam_right45, SUB_CAMERA_RIGHT45)

    def reset_all_cameras(self, main_preset: str = "front") -> None:
        self.set_camera(main_preset)
        self.reset_sub_cameras()

    def toggle_multi_view(self) -> bool:
        self.multi_view = not self.multi_view
        return self.multi_view

    def is_running(self) -> bool:
        return (not self._closed) and (not glfw.window_should_close(self.window))

    def is_focused(self) -> bool:
        try:
            return bool(glfw.get_window_attrib(self.window, glfw.FOCUSED))
        except Exception:
            return False

    def poll_keys(self) -> Dict[str, bool]:
        """直接從 GLFW 讀取按鍵狀態 (完全無系統除錯熱鍵衝突)."""
        w = self.window

        def down(key: int) -> bool:
            return glfw.get_key(w, key) == glfw.PRESS

        q = down(glfw.KEY_Q)
        e = down(glfw.KEY_E)
        z = down(glfw.KEY_Z)
        c = down(glfw.KEY_C)
        return {
            "left": down(glfw.KEY_LEFT) or down(glfw.KEY_A) or q or z,
            "right": down(glfw.KEY_RIGHT) or down(glfw.KEY_D) or e or c,
            "up": down(glfw.KEY_UP) or down(glfw.KEY_W) or q or e,
            "down": down(glfw.KEY_DOWN) or down(glfw.KEY_S) or z or c,
            "space": down(glfw.KEY_SPACE),
            "estop": down(glfw.KEY_X) or down(glfw.KEY_LEFT_SHIFT) or down(glfw.KEY_RIGHT_SHIFT),
            "r": down(glfw.KEY_R),
            "l": down(glfw.KEY_L),
            "v": down(glfw.KEY_V),
            "quit": down(glfw.KEY_ESCAPE),
            "cam0": down(glfw.KEY_0),
            "cam1": down(glfw.KEY_1),
            "cam2": down(glfw.KEY_2),
            "cam3": down(glfw.KEY_3),
            "cam4": down(glfw.KEY_4),
        }

    # --- 滑鼠視角選取與拖曳回呼 ---
    def _pick_camera_at(self, window, xpos: float, ypos: float) -> mujoco.MjvCamera:
        if not self.multi_view:
            return self.cam
        w, h = glfw.get_window_size(window)
        if w <= 0 or h <= 0:
            return self.cam
        if xpos < w * 0.62:
            return self.cam
        # GLFW y=0 在頂部: 上半格=左45°, 下半格=右45°
        return self.cam_left45 if ypos < h * 0.5 else self.cam_right45

    def _move_camera(self, cam: mujoco.MjvCamera, action: int, reldx: float, reldy: float) -> None:
        """相容 MuJoCo 4.x (5參數) 與 MuJoCo 3.x (6參數) 之 mjv_moveCamera."""
        try:
            mujoco.mjv_moveCamera(self.model, action, reldx, reldy, cam)
        except TypeError:
            mujoco.mjv_moveCamera(self.model, action, reldx, reldy, self.scn, cam)

    def _on_mouse_button(self, window, button, action, mods) -> None:
        pressed = action == glfw.PRESS
        x, y = glfw.get_cursor_pos(window)
        if pressed:
            self._active_cam = self._pick_camera_at(window, x, y)
        if button == glfw.MOUSE_BUTTON_LEFT:
            self._btn_left = pressed
        elif button == glfw.MOUSE_BUTTON_RIGHT:
            self._btn_right = pressed
        elif button == glfw.MOUSE_BUTTON_MIDDLE:
            self._btn_middle = pressed
        self._last_x, self._last_y = x, y

    def _on_cursor_pos(self, window, xpos, ypos) -> None:
        dx = xpos - self._last_x
        dy = ypos - self._last_y
        self._last_x, self._last_y = xpos, ypos
        if not (self._btn_left or self._btn_right or self._btn_middle):
            return
        w, h = glfw.get_window_size(window)
        if h <= 0:
            return
        shift = (
            glfw.get_key(window, glfw.KEY_LEFT_SHIFT) == glfw.PRESS
            or glfw.get_key(window, glfw.KEY_RIGHT_SHIFT) == glfw.PRESS
        )
        if self._btn_right or self._btn_middle or (self._btn_left and shift):
            act = mujoco.mjtMouse.mjMOUSE_MOVE_H if shift else mujoco.mjtMouse.mjMOUSE_MOVE_V
        else:
            act = mujoco.mjtMouse.mjMOUSE_ROTATE_H
        scale_h = h * 0.5 if (self.multi_view and self._active_cam is not self.cam) else h
        self._move_camera(self._active_cam, act, dx / max(1.0, scale_h), dy / max(1.0, scale_h))

    def _on_scroll(self, window, xoffset, yoffset) -> None:
        x, y = glfw.get_cursor_pos(window)
        target_cam = self._pick_camera_at(window, x, y)
        self._move_camera(target_cam, mujoco.mjtMouse.mjMOUSE_ZOOM, 0.0, -0.06 * yoffset)

    def _append_aim_overlay(self, sim) -> None:
        """直接在主執行緒 scn 加入瞄準輔助雷射 (零多執行緒競爭，三視角同步呈現)."""
        if not sim.params.aim_assist or self.scn.ngeom + 2 >= self.scn.maxgeom:
            return
        tip = sim.claw_tip_world_pos()
        deck_z = 0.245 if sim.spec.mode == "chute" else (0.29 if sim.machine == "bridge" else 0.315)
        bottom_z = min(float(tip[2]) - 0.01, deck_z)
        if bottom_z >= float(tip[2]) - 0.005:
            return

        pity_ready = sim.params.pity_enabled and (
            sim.fsm.pity_active or sim.metrics.consec_miss >= sim.params.pity_after
        )
        if pity_ready:
            rgba_beam = np.array([1.0, 0.35, 0.15, 0.55], dtype=np.float32)
            rgba_ring = np.array([1.0, 0.65, 0.10, 0.78], dtype=np.float32)
        elif sim.fsm.s == State.DESCEND:
            rgba_beam = np.array([1.0, 0.88, 0.20, 0.50], dtype=np.float32)
            rgba_ring = np.array([1.0, 0.88, 0.20, 0.72], dtype=np.float32)
        else:
            rgba_beam = np.array([0.20, 0.90, 1.0, 0.38], dtype=np.float32)
            rgba_ring = np.array([0.20, 0.95, 1.0, 0.65], dtype=np.float32)

        g0 = self.scn.geoms[self.scn.ngeom]
        mujoco.mjv_initGeom(
            g0, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).flatten(), rgba_beam
        )
        mujoco.mjv_connector(
            g0,
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            0.0018,
            np.array([tip[0], tip[1], tip[2]], dtype=np.float64),
            np.array([tip[0], tip[1], bottom_z], dtype=np.float64),
        )
        self.scn.ngeom += 1

        g1 = self.scn.geoms[self.scn.ngeom]
        mujoco.mjv_initGeom(
            g1,
            mujoco.mjtGeom.mjGEOM_CYLINDER,
            np.array([0.042, 0.0015, 0.0], dtype=np.float64),
            np.array([tip[0], tip[1], bottom_z + 0.002], dtype=np.float64),
            np.eye(3).flatten(),
            rgba_ring,
        )
        self.scn.ngeom += 1

    def _render_camera_rect(self, sim, cam: mujoco.MjvCamera, rect: mujoco.MjrRect) -> None:
        mujoco.mjv_updateScene(
            sim.model, sim.data, self.opt, None, cam, mujoco.mjtCatBit.mjCAT_ALL, self.scn
        )
        self._append_aim_overlay(sim)
        mujoco.mjr_render(rect, self.scn, self.con)

    def render(self, sim) -> None:
        """渲染一幀 3D 畫面 (單視角或正面+左45°+右45°三視角同屏) + HUD."""
        glfw.make_context_current(self.window)
        fb_w, fb_h = glfw.get_framebuffer_size(self.window)
        if fb_w <= 0 or fb_h <= 0:
            glfw.poll_events()
            return

        if self.multi_view:
            gap = 3
            main_w = max(120, int(fb_w * 0.62))
            side_x = main_w + gap
            side_w = max(80, fb_w - side_x)
            half_h = fb_h // 2

            vp_main = mujoco.MjrRect(0, 0, main_w, fb_h)
            vp_top_r = mujoco.MjrRect(side_x, half_h + gap, side_w, max(60, fb_h - half_h - gap))
            vp_bot_r = mujoco.MjrRect(side_x, 0, side_w, max(60, half_h))

            # 深灰分隔底框
            full_vp = mujoco.MjrRect(0, 0, fb_w, fb_h)
            mujoco.mjr_rectangle(full_vp, 0.16, 0.20, 0.28, 1.0)

            # 1. 主畫面 (正面)
            self._render_camera_rect(sim, self.cam, vp_main)
            # 2. 右上 (往左 45°)
            self._render_camera_rect(sim, self.cam_left45, vp_top_r)
            mujoco.mjr_overlay(
                mujoco.mjtFont.mjFONT_NORMAL,
                mujoco.mjtGridPos.mjGRID_TOPLEFT,
                vp_top_r,
                "LEFT 45 deg",
                f"az={self.cam_left45.azimuth:.0f}",
                self.con,
            )
            # 3. 右下 (往右 45°)
            self._render_camera_rect(sim, self.cam_right45, vp_bot_r)
            mujoco.mjr_overlay(
                mujoco.mjtFont.mjFONT_NORMAL,
                mujoco.mjtGridPos.mjGRID_TOPLEFT,
                vp_bot_r,
                "RIGHT 45 deg",
                f"az={self.cam_right45.azimuth:.0f}",
                self.con,
            )
            hud_vp = vp_main
        else:
            hud_vp = mujoco.MjrRect(0, 0, fb_w, fb_h)
            self._render_camera_rect(sim, self.cam, hud_vp)

        # 主畫面 HUD 疊字 (ASCII)
        tele = sim.snapshot_telemetry()
        pity_str = (
            f"ACTIVE ({tele['consec_miss']}/{tele['pity_after']})"
            if tele["pity_ready"]
            else (f"{tele['consec_miss']}/{tele['pity_after']}" if tele["pity_enabled"] else "OFF")
        )
        stage_tag = "REPLAY" if tele["replaying"] else sim.fsm.s.name
        if sim.fsm.stage2_active and sim.fsm.s in (State.LIFT, State.HOLD, State.CARRY):
            stage_tag += " [STG2 WEAK]"
        elif sim.fsm.pity_active and sim.fsm.s != State.IDLE:
            stage_tag += " [PITY]"

        tl_l = "View\nMachine\nState\nWins\nPity"
        tl_r = (
            f"{'FRONT + L45 + R45' if self.multi_view else 'SINGLE VIEW'} (V)\n"
            f"{sim.machine.upper()} ({sim.spec.claw_type})\n"
            f"{stage_tag}\n"
            f"{tele['wins']}/{tele['tries']} ({tele['win_rate']:.0f}%)  ${tele['spent']}\n"
            f"{pity_str}"
        )
        mujoco.mjr_overlay(
            mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT, hud_vp, tl_l, tl_r, self.con
        )

        tr_l = "Grip\nSwing\nCable\nAntiSw\nClawYaw"
        cord_tag = " +CORD" if tele.get("chute_cord") else ""
        tr_r = (
            f"{tele['grip_n']:.2f} N\n"
            f"{tele['swing_mag']:.1f} deg\n"
            f"{tele['cable_cm']:.1f} cm\n"
            f"{tele['anti_swing_pct']}%{cord_tag}\n"
            f"{tele['yaw_deg']:.0f} deg"
        )
        if tele.get("timer_enabled"):
            tr_l += "\nTimer"
            tr_r += f"\n{float(tele['timer_left']):.1f} s"
        mujoco.mjr_overlay(
            mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPRIGHT, hud_vp, tr_l, tr_r, self.con
        )

        # 中央大橫幅提示 (出貨慶祝 / 保夾啟動 / 清台補貨 / 倒數時間到)
        banner = str(tele.get("banner_text") or "")
        if banner:
            bkind = str(tele.get("banner_kind") or "info")
            bar_h = max(36, int(hud_vp.height * 0.085))
            bar_y = int(hud_vp.height * 0.46)
            bar_rect = mujoco.MjrRect(hud_vp.left, bar_y, hud_vp.width, bar_h)
            bg_map = {
                "win": (0.08, 0.56, 0.28, 0.88),
                "clear": (0.14, 0.42, 0.82, 0.90),
                "pity": (0.82, 0.24, 0.08, 0.88),
                "info": (0.15, 0.20, 0.30, 0.82),
            }
            r, g, b, a = bg_map.get(bkind, bg_map["info"])
            mujoco.mjr_rectangle(bar_rect, r, g, b, a)
            mujoco.mjr_overlay(
                mujoco.mjtFont.mjFONT_BIG,
                mujoco.mjtGridPos.mjGRID_TOP,
                bar_rect,
                banner,
                "",
                self.con,
            )

        hint = "WASD/QEZC:8-Way | Space:Drop/MidGrab | X/Shift:EStop | V:3-View | 0:ResetCams | L:Aim | R:Reset | Esc:Quit"
        mujoco.mjr_overlay(
            mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, hud_vp, hint, "", self.con
        )

        glfw.swap_buffers(self.window)
        glfw.poll_events()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            glfw.make_context_current(self.window)
            if self.con is not None:
                self.con.free()
                self.con = None
            glfw.destroy_window(self.window)
        except Exception:
            pass
        try:
            glfw.terminate()
        except Exception:
            pass
