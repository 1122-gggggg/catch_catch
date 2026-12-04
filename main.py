"""catch_catch — 高擬真台灣 / 日本夾娃娃機模擬器 (一般玩家版 + 台主進階調台).

操作說明：
  滑鼠點左側「虛擬街機搖桿 + 紅色大下爪鍵」即可直接遊玩！
  亦完整支援鍵盤與 USB 實體街機搖桿：
  WASD / 方向鍵 / USB 搖桿 : 四向移動天車 (快速反推可甩爪!)
  Q / E / Z / C           : 四個斜向單鍵移動 (Q=左後 E=右後 Z=左前 C=右前)
  Space / 搖桿 A          : 下爪 (下降中再按一次 = 二收 / 空中收爪)
  X / Shift / 搖桿 B      : 急停煞車 (激發大甩爪)
  V                       : 切換三視角同屏 (正面+左45°+右45°) / 單視角
  0 / 1 / 2 / 3 / 4       : 0=重置三鏡頭 | 1正面 / 2側面 / 3俯視 / 4洞口特寫
  L                       : 開關地面瞄準輔助雷射
  R / 搖桿 X              : 重置商品擺位
  Esc                     : 離開
  滑鼠左鍵拖曳 / 滾輪 / 右鍵 : 任一視角格內獨立旋轉 / 縮放 / 平移
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from typing import Optional

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)

import numpy as np

from audio.sfx import SoundEngine
from input.stick import Stick, poll_keyboard
from model.builder import MACHINES
from sim.engine import CAMERA_PRESETS, ClawSim
from sim.params import PRESETS, apply_preset, randomize_params
from train.profile import PlayerProfile, prize_display_name


DEFAULT_REC_PATH = os.path.join(tempfile.gettempdir(), "catch_catch_last.npz")
PROFILE_PATH = os.path.join(ROOT_DIR, "save", "profile.json")


def run(
    headless: bool = False,
    randomize_on_reset: bool = False,
    machine: Optional[str] = None,
    preset: Optional[str] = None,
    auto: bool = False,
    cam: Optional[str] = None,
    record: Optional[str] = None,
    replay: Optional[str] = None,
    no_panel: bool = False,
    single_view: bool = False,
    no_sound: bool = False,
    seed: Optional[int] = None,
) -> int:
    profile = PlayerProfile.load(PROFILE_PATH) if not headless else PlayerProfile()

    # 若未透過命令列指定機台/難度，互動模式自動延續玩家上次選擇
    if replay:
        rep_meta = np.load(replay, allow_pickle=True)
        chosen_machine = str(rep_meta["machine"])
        chosen_preset = None
        auto = False
    else:
        chosen_machine = machine or (profile.last_machine if (not headless and profile.last_machine in MACHINES) else "ufo")
        chosen_preset = preset or (profile.last_preset if (not headless and profile.last_preset in PRESETS and chosen_machine == profile.last_machine) else None)

    sim = ClawSim(
        machine=chosen_machine,
        preset=chosen_preset,
        randomize=randomize_on_reset,
        seed=seed,
    )
    sim.auto_active = auto
    if not headless:
        sim.set_timer_enabled(profile.timer_enabled)

    if replay:
        n_rep = sim.load_replay(replay)
        print(f"replay: {replay} machine={sim.machine} steps={n_rep}")
    elif record:
        sim.start_recording()

    stick = Stick()
    print(f"machine: {sim.machine} ({sim.spec.label}) | claw={sim.spec.claw_type} | stick={stick}")
    print(
        f"params: grab={sim.params.grip_grab:.2f}N hold={sim.params.grip_hold:.2f}N "
        f"mu={sim.params.claw_friction:.2f} swing_d={sim.params.swing_damping:.4f} "
        f"baffle={sim.params.baffle_height*100:.1f}cm anti_swing={int(sim.params.anti_swing*100)}%"
    )

    if headless:
        max_steps = len(sim.replay_data["ctrl"]) if sim.replay_data is not None else 12000
        while sim.steps < max_steps:
            res = sim.step()
            if res is not None:
                print(
                    f"play: {'WIN' if res['win'] else 'miss'} won={res['won_bodies']} "
                    f"swing={res['max_swing_deg']:.1f}deg | {res['report']}"
                )
                if auto:
                    break
        if sim.replay_data is not None:
            err = float(np.abs(sim.data.qpos - sim.replay_data["qpos1"]).max())
            print(f"replay check: max_qpos_err={err:.2e} {'MATCH' if err < 1e-6 else 'MISMATCH'}")
        if record:
            saved = sim.stop_and_save_recording(record)
            print(f"record: {record} steps={saved}")
        print(sim.metrics.report() if sim.metrics.tries else f"done (headless {sim.steps} steps)")
        return 0

    # --- 互動模式：音效引擎 + 專用 GLFW 三視角 3D 視窗 + 玩家友善大廳面板 ---
    sfx = SoundEngine(enabled=(not no_sound) and profile.sound_enabled)
    sfx.play("coin")

    from ui.viewport import ClawViewport

    cam_name = cam or sim.spec.default_cam
    viewport = ClawViewport(
        sim.model,
        cam_preset=cam_name,
        pos=(458, 24) if not no_panel else (80, 32),
        multi_view=(not single_view),
    )

    pending_actions: list[tuple[str, Optional[str]]] = []
    panel = None
    if not no_panel:
        try:
            from ui.panel import ControlPanel
            panel = ControlPanel(
                params=sim.params,
                machine=sim.machine,
                profile=profile,
                on_param_change=lambda: sim.apply_live_params(),
                on_action=lambda act, arg: pending_actions.append((act, arg)),
            )
        except Exception as e:
            print(f"panel unavailable (continuing with 3D viewport only): {e}")

    print(
        "keys: WASD/方向鍵 移動 | QEZC 四斜向 | Space 下爪/二收 | X/Shift 急停 | V 三視角 | 0 重置鏡頭 | L 瞄準線 | R 重置 | Esc 離開"
    )

    render_dt = 1.0 / 60.0
    substeps_per_frame = max(1, int(round(render_dt / sim.dt)))
    prev_keys = {
        "r": False, "l": False, "v": False,
        "cam0": False, "cam1": False, "cam2": False, "cam3": False, "cam4": False,
    }
    prev_stick_reset = False
    rec_out_path = record or DEFAULT_REC_PATH
    last_saved_rec: Optional[str] = replay if replay else None
    hud_counter = 0

    try:
        while viewport.is_running():
            frame_t0 = time.perf_counter()

            # 1. 處理面板互動動作
            while pending_actions:
                act, arg = pending_actions.pop(0)
                if act == "switch_machine" and arg in MACHINES:
                    sim = ClawSim(machine=arg, seed=seed)
                    sim.auto_active = False
                    sim.set_timer_enabled(profile.timer_enabled)
                    cam_name = sim.spec.default_cam
                    viewport.rebind(sim.model, cam_preset=cam_name)
                    profile.last_machine = sim.machine
                    profile.last_preset = sim.spec.default_preset
                    profile.save(PROFILE_PATH)
                    if panel:
                        panel.bind_params(sim.params, sim.machine)
                    sfx.play("coin")
                    print(f"switched machine -> {sim.machine} ({sim.spec.label})")
                elif act == "preset" and arg in PRESETS:
                    apply_preset(sim.params, arg)
                    sim.apply_live_params()
                    profile.last_preset = arg
                    profile.save(PROFILE_PATH)
                    sim.set_banner(f"PRESET: {arg.upper()}", kind="info", duration=1.8)
                    if panel:
                        panel.sync_from_params()
                    print(f"preset -> {arg} ({PRESETS[arg][0]})")
                elif act == "randomize":
                    randomize_params(sim.params, sim.rng)
                    sim.apply_live_params()
                    sim.set_banner("RANDOM MACHINE LOADED!", kind="info", duration=1.8)
                    if panel:
                        panel.sync_from_params()
                elif act == "cam" and arg in CAMERA_PRESETS:
                    cam_name = arg
                    viewport.set_camera(cam_name)
                elif act == "reset_cams":
                    cam_name = "front"
                    viewport.reset_all_cameras("front")
                elif act == "toggle_multiview":
                    mv = viewport.toggle_multi_view()
                    print(f"view mode -> {'三視角同屏 (正面+左45°+右45°)' if mv else '單一主視角'}")
                elif act == "toggle_sound":
                    on = arg == "1"
                    profile.sound_enabled = on
                    sfx.enabled = on
                    profile.save(PROFILE_PATH)
                    if on:
                        sfx.play("coin")
                elif act == "toggle_timer":
                    on = arg == "1"
                    profile.timer_enabled = on
                    sim.set_timer_enabled(on)
                    profile.save(PROFILE_PATH)
                elif act == "add_coins":
                    profile.add_free_coins(500)
                    profile.save(PROFILE_PATH)
                    sfx.play("coin")
                    sim.set_banner("+500 FREE COINS!", kind="info", duration=1.8)
                elif act == "clear_stats":
                    profile.clear_stats()
                    profile.save(PROFILE_PATH)
                    sim.metrics.reset()
                    if panel:
                        panel.refresh_profile_views()
                elif act == "reset":
                    sim.cancel_replay_takeover()
                    sim.auto_active = False
                    sim.reset_scene(keep_metrics=True)
                    sim.set_banner("TABLE RESET", kind="info", duration=1.4)
                elif act == "auto":
                    sim.cancel_replay_takeover()
                    sim.auto_active = True
                    sim.auto_fired = False
                    sim.auto_target = sim.spec.auto_pick_xy
                elif act == "toggle_record":
                    if sim.ctrl_log is None:
                        sim.start_recording()
                        sim.set_banner("RECORDING STARTED", kind="info", duration=1.5)
                        print("recording started...")
                    else:
                        n = sim.stop_and_save_recording(rec_out_path)
                        last_saved_rec = rec_out_path
                        sim.set_banner("REPLAY SAVED!", kind="info", duration=1.8)
                        print(f"record saved: {rec_out_path} ({n} steps)")
                elif act == "play_last_rec":
                    target_rec = last_saved_rec or (rec_out_path if os.path.exists(rec_out_path) else None)
                    if target_rec and os.path.exists(target_rec):
                        rep_m = str(np.load(target_rec, allow_pickle=True)["machine"])
                        if rep_m != sim.machine:
                            sim = ClawSim(machine=rep_m, seed=seed)
                        n = sim.load_replay(target_rec)
                        viewport.rebind(sim.model, cam_preset=sim.spec.default_cam)
                        if panel:
                            panel.bind_params(sim.params, sim.machine)
                        print(f"replaying {target_rec} ({n} steps)")
                    else:
                        sim.set_banner("NO REPLAY FILE YET", kind="info", duration=1.8)

            # 2. 合併輸入：USB 搖桿 + 3D 視窗按鍵 + 面板焦點按鍵 + 滑鼠虛擬搖桿
            sx, sy, s_grab, s_estop, s_reset = stick.read()
            kb_gl = viewport.poll_keys()
            kb_os = poll_keyboard(require_own_focus=True)
            kb = {k: bool(kb_gl.get(k) or kb_os.get(k)) for k in kb_gl}
            vix, viy, vgrab, vestop = panel.virtual_input() if panel is not None else (0.0, 0.0, False, False)

            if kb.get("quit"):
                break

            if (kb.get("r") and not prev_keys["r"]) or (s_reset and not prev_stick_reset):
                sim.cancel_replay_takeover()
                sim.auto_active = False
                sim.reset_scene(keep_metrics=True)
                sim.set_banner("TABLE RESET", kind="info", duration=1.4)
            if kb.get("l") and not prev_keys["l"]:
                sim.params.aim_assist = not sim.params.aim_assist
                if panel:
                    panel.sync_from_params()
            if kb.get("v") and not prev_keys["v"]:
                mv = viewport.toggle_multi_view()
                print(f"view mode -> {'三視角同屏 (正面+左45°+右45°)' if mv else '單一主視角'}")
            if kb.get("cam0") and not prev_keys["cam0"]:
                cam_name = "front"
                viewport.reset_all_cameras("front")
            for idx_k, cname in (("cam1", "front"), ("cam2", "side"), ("cam3", "top"), ("cam4", "chute")):
                if kb.get(idx_k) and not prev_keys[idx_k]:
                    cam_name = cname
                    viewport.set_camera(cname)
            for k in prev_keys:
                prev_keys[k] = bool(kb.get(k))
            prev_stick_reset = s_reset

            ix = sx + vix + (1.0 if kb.get("right") else 0.0) - (1.0 if kb.get("left") else 0.0)
            iy = sy + viy + (1.0 if kb.get("up") else 0.0) - (1.0 if kb.get("down") else 0.0)
            ix = max(-1.0, min(1.0, ix))
            iy = max(-1.0, min(1.0, iy))
            grab = s_grab or vgrab or bool(kb.get("space"))
            estop = s_estop or vestop or bool(kb.get("estop"))

            if sim.auto_active and (abs(ix) > 0.05 or abs(iy) > 0.05 or grab):
                sim.auto_active = False

            # 3. 物理子步 + 音效與存檔事件處理
            for _ in range(substeps_per_frame):
                res = sim.step(ix=ix, iy=iy, grab=grab, estop=estop)
                for ev in sim.pop_events():
                    sfx.play(ev)
                    if ev in ("drop", "pity"):
                        profile.spend_coin(10)
                if res is not None:
                    won_labels = [prize_display_name(b) for b in res["won_bodies"]]
                    profile.record_result(
                        machine=sim.machine,
                        win=bool(res["win"]),
                        won_bodies=list(res["won_bodies"]),
                        swing_deg=float(res["max_swing_deg"]),
                        note=str(res["note"]),
                    )
                    profile.save(PROFILE_PATH)
                    if panel:
                        panel.refresh_profile_views()
                    print(
                        f"play: {'🎉 出貨!' if res['win'] else '未出貨'} "
                        f"won={won_labels} swing={res['max_swing_deg']:.1f}° | {res['report']}"
                    )
                    if sim.auto_active:
                        sim.auto_active = False

            # 4. 單執行緒同步渲染 3D 三視角畫面 + HUD + 慶祝橫幅
            viewport.render(sim)

            # 5. 每 2 幀 (~30Hz) 刷新大廳面板
            hud_counter += 1
            if panel is not None and hud_counter % 2 == 0:
                panel.update_hud(sim.snapshot_telemetry())
                if not panel.poll():
                    panel = None

            elapsed = time.perf_counter() - frame_t0
            remain = render_dt - elapsed
            if remain > 0.001:
                time.sleep(remain)
    finally:
        profile.save(PROFILE_PATH)
        if sim.ctrl_log:
            n = sim.stop_and_save_recording(rec_out_path)
            print(f"record saved: {rec_out_path} steps={n}")
        viewport.close()
        if panel is not None:
            panel.destroy()

    print(sim.metrics.report() if sim.metrics.tries else "session closed")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="catch_catch — 高擬真台灣 / 日本夾娃娃機模擬器")
    ap.add_argument("--headless", action="store_true", help="無介面驗證模式 (預設自動試玩)")
    ap.add_argument("--randomize", action="store_true", help="隨機抽取台主物理參數")
    ap.add_argument("--machine", choices=list(MACHINES), default=None, help="選擇機台類型")
    ap.add_argument("--preset", choices=list(PRESETS), default=None, help="套用台主難度預設檔")
    ap.add_argument("--auto", action="store_true", help="自動瞄準並試玩一局")
    ap.add_argument("--cam", choices=list(CAMERA_PRESETS), default=None, help="初始鏡頭預設")
    ap.add_argument("--record", metavar="NPZ", default=None, help="錄製本局操作至 NPZ")
    ap.add_argument("--replay", metavar="NPZ", default=None, help="循環重播錄製檔 (按操作鍵可接管)")
    ap.add_argument("--no-panel", action="store_true", help="僅開啟 3D 視窗，不開啟控制面板")
    ap.add_argument("--single-view", action="store_true", help="啟動時採單視角 (預設開啟三視角同屏)")
    ap.add_argument("--no-sound", action="store_true", help="靜音啟動")
    ap.add_argument("--seed", type=int, default=None, help="亂數種子 (方便重現實驗)")
    a = ap.parse_args()

    if a.replay:
        a.auto = False
    elif a.headless and not a.auto:
        a.auto = True

    return run(
        headless=a.headless,
        randomize_on_reset=a.randomize,
        machine=a.machine,
        preset=a.preset,
        auto=a.auto,
        cam=a.cam,
        record=a.record,
        replay=a.replay,
        no_panel=a.no_panel,
        single_view=a.single_view,
        no_sound=a.no_sound,
        seed=a.seed,
    )


if __name__ == "__main__":
    raise SystemExit(main())
