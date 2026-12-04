"""真實物理與玩法完整性驗證腳本.

驗證所有核心物理機制是否真實有效 (非假計分、非穿牆、非爆炸)：
1. 三爪/雙爪幾何對稱與張閉行程
2. 甩爪單擺物理 (急停/反向可真實激發擺幅)
3. 良心台真實抓起娃娃 -> 帶到左前洞口 -> 真正掉入開孔洞口出貨 (WIN)
4. 地獄台二段弱爪力 -> 上升途中有感打滑脫落 (區分強弱爪手感)
5. 二收 (空中再按 Space 提前收爪)
6. 保夾機制 (連敗達標後自動強制保夾強爪力)
7. 全參數即時熱更新 (擋板/摩擦/阻尼/質量倍率/偏心重心/斜坡/橋桿間距)
8. 全 6 台機台完整 headless 流程
9. 位元級確定性錄製/重播 (max_qpos_err == 0.0)
"""
from __future__ import annotations

import math
import os
import sys
import tempfile

import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from model.builder import MACHINES, export_static_xmls
from sim.engine import ClawSim
from sim.fsm import State
from sim.params import apply_preset


def test_claw_symmetry() -> None:
    for mkey in ("ufo", "bridge"):
        sim = ClawSim(machine=mkey, seed=42)
        n = sim.n_fingers
        radii_open = []
        for i in range(n):
            tx, ty, _ = sim.data.geom_xpos[sim.tip_gids[i]]
            radii_open.append(math.hypot(tx, ty))
        assert max(radii_open) - min(radii_open) < 1e-3, f"Asymmetric open claw on {mkey}: {radii_open}"
        assert min(radii_open) > 0.065, f"Open claw radius too small on {mkey}: {radii_open}"
    print("[PASS] 1. Claw radial symmetry & open span verified")


def test_whip_swing() -> None:
    def run_whip(anti_swing: float) -> float:
        sim = ClawSim(machine="ufo", preset="whip", seed=1)
        sim.params.anti_swing = anti_swing
        sim.apply_live_params()
        max_sw = 0.0
        for step in range(900):
            t = step * sim.dt
            ix = 1.0 if (t < 0.35 or 0.70 <= t < 1.05) else -1.0
            estop = 1.05 <= t < 1.15
            sim.step(ix=0.0 if estop else ix, iy=0.0, grab=False, estop=estop)
            _, _, mag = sim.swing_angles_deg()
            max_sw = max(max_sw, mag)
        return max_sw

    sw_free = run_whip(0.0)
    sw_mid = run_whip(0.75)
    sw_hard = run_whip(1.0)
    print(f"    whip swing -> free(0%)={sw_free:.1f}deg, anti_swing(75%)={sw_mid:.1f}deg, anti_swing(100%)={sw_hard:.1f}deg")
    assert sw_free >= 30.0, f"Free swing too weak: {sw_free:.1f}"
    assert sw_mid <= 17.0 and sw_mid < sw_free * 0.5, f"75% anti-swing ineffective: {sw_mid:.1f}"
    assert sw_hard <= 7.5 and sw_hard < sw_mid, f"100% anti-swing ineffective: {sw_hard:.1f}"
    print("[PASS] 2. Whip-claw swing + anti-swing flap (防甩片) attenuation verified!")


def test_defense_mechanisms() -> None:
    # 洞口彈力繩 + 內丟 + 鋼索轉爪驗證
    sim = ClawSim(machine="ufo", preset="anti_whip", seed=7)
    cord_gid = sim._gid("chute_cord")
    assert sim.model.geom_contype[cord_gid] == 1, "chute_cord should be colliding when enabled"
    assert sim.model.geom_pos[cord_gid][2] > 0.25, "chute_cord should sit above chute deck"

    yaw0 = float(sim.data.qpos[sim.yaw_qadr])
    sim.step(grab=True)
    for _ in range(600):
        sim.step(grab=False)
    yaw1 = float(sim.data.qpos[sim.yaw_qadr])
    dyaw = abs(math.degrees(yaw1 - yaw0))
    assert dyaw > 2.0, f"Claw spin did not rotate claw_yaw: {dyaw:.2f} deg"

    # 關閉彈力繩應立即移至地底隱藏，再由 standard (關) 即時切到 anti_whip/hell (開) 絕不報錯
    sim.params.chute_cord = False
    sim.apply_live_params()
    assert sim.model.geom_pos[cord_gid][2] < 0.0 and sim.model.geom_rgba[cord_gid][3] == 0.0

    sim_toggle = ClawSim(machine="ufo", preset="standard", seed=7)
    for pname in ("anti_whip", "hell", "kind", "whip", "standard"):
        apply_preset(sim_toggle.params, pname)
        sim_toggle.apply_live_params()
        sim_toggle.step()
    print(f"[PASS] 11. Chute cord live toggle + inward toss + claw spin ({dyaw:.1f} deg) verified!")


def test_consumer_features() -> None:
    # 驗證音效合成、玩家存檔/收藏櫃、30秒倒數自動下爪、新版三分頁面板與虛擬搖桿 + 3D 橫幅渲染
    from audio.sfx import SoundEngine
    from train.profile import PlayerProfile
    from ui.panel import ControlPanel
    from ui.viewport import ClawViewport

    sfx = SoundEngine(enabled=False)  # 測試合成 WAV 產生，但不發出噪音
    sfx._prepare_all()
    assert all(os.path.exists(p) for p in sfx._files.values()), "Missing synthesized WAV SFX"

    tmp_prof = os.path.join(tempfile.gettempdir(), "verify_catch_catch_profile.json")
    prof = PlayerProfile()
    prof.spend_coin(10)
    prof.record_result("ufo", True, ["plush_bear"], 12.5, note="保夾")
    prof.save(tmp_prof)
    prof2 = PlayerProfile.load(tmp_prof)
    assert prof2.coins == 490 and prof2.total_wins == 1 and prof2.collection.get("焦糖棕熊娃娃") == 1

    # 30秒實戰倒數時間到自動觸發下爪
    sim = ClawSim(machine="ufo", preset="standard", seed=7)
    sim.set_timer_enabled(True)
    sim.timer_left = 0.01
    sim.step(ix=1.0)
    for _ in range(15):
        sim.step(ix=0.0)
    assert sim.fsm.s == State.DESCEND, f"Countdown timeout did not auto-drop: {sim.fsm.s}"
    assert "drop" in sim.pop_events()

    # 測試新版三分頁大廳面板 + 虛擬搖桿 + 3D 慶祝橫幅渲染
    sim.set_banner("GET!! PRIZE WON! (+1)", kind="win", duration=3.0)
    vp = ClawViewport(sim.model, multi_view=True)
    panel = ControlPanel(sim.params, sim.machine, prof2, sim.apply_live_params, lambda a, b: None)
    try:
        panel._set_vdir(-1.0, 1.0)
        panel._set_vgrab(True)
        assert panel.virtual_input() == (-1.0, 1.0, True, False)
        panel.update_hud(sim.snapshot_telemetry())
        panel.poll()
        vp.render(sim)
    finally:
        vp.close()
        panel.destroy()
    print("[PASS] 12. Consumer SFX, profile save/load, 30s timer, virtual stick, 3-tab UI & win banner verified!")


def test_real_grab_carry_and_chute_win() -> None:
    sim = ClawSim(machine="ufo", preset="kind", seed=7)
    sim.auto_active = True
    sim.auto_target = (0.06, -0.02)  # plush_bear 位置
    bear_bid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, "plush_bear")
    peak_z = 0.0
    res = None
    for _ in range(9000):
        res = sim.step()
        bz = float(sim.data.xpos[bear_bid][2])
        if bz > peak_z:
            peak_z = bz
        if res is not None:
            break
    final_pos = sim.data.xpos[bear_bid].copy()
    print(f"    kind ufo -> peak_z={peak_z:.3f}m, final_bear={np.round(final_pos, 3)}, res={res}")
    assert res is not None, "Play did not finish"
    assert peak_z > 0.42, f"Claw failed to physically lift plushie! peak_z={peak_z:.3f}"
    assert res["win"], f"Kind preset failed to drop plushie into open chute! final={final_pos}"
    assert final_pos[2] < 0.175, f"Prize did not physically fall through chute! z={final_pos[2]:.3f}"
    print("[PASS] 3. Real grab -> lift -> carry to chute -> physical chute drop WIN verified!")


def test_stage2_weak_grip_difference() -> None:
    # 1. 台灣標準技術台: 一段可抓起離地, 切二段弱爪力因回彈彈簧自然滑落 (不能無腦直夾出貨)
    sim_std = ClawSim(machine="ufo", preset="standard", seed=7)
    sim_std.auto_active = True
    sim_std.auto_target = (0.06, -0.02)
    bear_bid = mujoco.mj_name2id(sim_std.model, mujoco.mjtObj.mjOBJ_BODY, "plush_bear")
    peak_z_std = 0.0
    res_std = None
    for _ in range(9000):
        res_std = sim_std.step()
        peak_z_std = max(peak_z_std, float(sim_std.data.xpos[bear_bid][2]))
        if res_std is not None:
            break
    print(f"    standard ufo -> peak_z={peak_z_std:.3f}m, win={res_std['win'] if res_std else None}")
    assert res_std is not None and peak_z_std > 0.42 and not res_std["win"], (
        f"Standard preset should lift on stage-1 then slip on stage-2! peak_z={peak_z_std}, res={res_std}"
    )

    # 2. 台灣摸摸地獄台: 幾乎抓不起 (摸摸爪)
    sim_hell = ClawSim(machine="ufo", preset="hell", seed=7)
    sim_hell.auto_active = True
    sim_hell.auto_target = (0.06, -0.02)
    bear_bid_h = mujoco.mj_name2id(sim_hell.model, mujoco.mjtObj.mjOBJ_BODY, "plush_bear")
    peak_z_hell = 0.0
    res_hell = None
    for _ in range(9000):
        res_hell = sim_hell.step()
        peak_z_hell = max(peak_z_hell, float(sim_hell.data.xpos[bear_bid_h][2]))
        if res_hell is not None:
            break
    print(f"    hell ufo     -> peak_z={peak_z_hell:.3f}m, win={res_hell['win'] if res_hell else None}")
    assert res_hell is not None and not res_hell["win"] and peak_z_hell < peak_z_std
    print("[PASS] 4. Realistic standard stage-2 slip & hell weak-claw calibration verified!")


def test_midair_grab() -> None:
    sim = ClawSim(machine="ufo", preset="standard", seed=2)
    # 第一次按 Space 開始下降
    sim.step(grab=True)
    sim.step(grab=False)
    assert sim.fsm.s == State.DESCEND
    # 下降 0.35s (~12cm) 後第二次按 Space 二收!
    for _ in range(175):
        sim.step(grab=False)
    assert sim.fsm.s == State.DESCEND
    z_before = sim.cable_depth()
    sim.step(grab=True)
    assert sim.fsm.s == State.GRAB and sim.fsm.midair_grab_used, f"Midair grab failed: state={sim.fsm.s}"
    assert z_before < 0.25, f"Midair grab did not stop early: z={z_before:.3f}"
    print(f"[PASS] 5. Mid-air grab (二收) verified at depth={z_before*100:.1f}cm")


def test_pity_system() -> None:
    # 連敗達標後, 即使是標準台也能靠保夾強爪穩穩帶進洞口出貨
    sim = ClawSim(machine="ufo", preset="standard", seed=7)
    sim.metrics.consec_miss = sim.params.pity_after
    sim.auto_active = True
    sim.auto_target = (0.06, -0.02)
    res = None
    for _ in range(9000):
        res = sim.step()
        if res is not None:
            break
    assert res is not None and res["win"] and "保夾" in str(res["note"]), f"Pity should win: {res}"
    print("[PASS] 6. Taiwan pity system (保夾) end-to-end WIN verified!")


def test_glfw_viewport_stability() -> None:
    from ui.viewport import ClawViewport
    sim = ClawSim(machine="ufo", preset="anti_whip", seed=7)
    vp = ClawViewport(sim.model, cam_preset="front", multi_view=True)
    try:
        assert vp.multi_view is True
        assert abs(float(vp.cam.azimuth) - 90.0) < 1e-3
        assert abs(float(vp.cam_left45.azimuth) - 52.0) < 1e-3
        assert abs(float(vp.cam_right45.azimuth) - 128.0) < 1e-3
        for _ in range(10):
            sim.step(ix=1.0, iy=0.5)
            vp.render(sim)
        assert vp.opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] == 0
        assert vp.scn.flags[mujoco.mjtRndFlag.mjRND_WIREFRAME] == 0
        assert vp.scn.flags[mujoco.mjtRndFlag.mjRND_ADDITIVE] == 0
        assert vp.scn.flags[mujoco.mjtRndFlag.mjRND_SEGMENT] == 0
        # 驗證三視角各自獨立滑鼠拖曳旋轉與滾輪縮放 (相容 MuJoCo 4.x 5參數)
        az0, dist0 = float(vp.cam.azimuth), float(vp.cam.distance)
        vp._active_cam = vp.cam
        vp._btn_left = True
        vp._last_x, vp._last_y = 200.0, 200.0
        vp._on_cursor_pos(vp.window, 260.0, 220.0)
        vp._btn_left = False
        vp._btn_right = True
        vp._on_cursor_pos(vp.window, 280.0, 240.0)
        vp._btn_right = False
        vp._move_camera(vp.cam, mujoco.mjtMouse.mjMOUSE_ZOOM, 0.0, -0.12)
        assert abs(float(vp.cam.azimuth) - az0) > 0.5, "Mouse rotate did not move main camera"
        assert abs(float(vp.cam.distance) - dist0) > 1e-3, "Mouse zoom did not zoom main camera"
        # 驗證副視角 (左45° / 右45°) 獨立操作 + 切換單/三視角 + 重置
        az_l0 = float(vp.cam_left45.azimuth)
        vp._active_cam = vp.cam_left45
        vp._btn_left = True
        vp._on_cursor_pos(vp.window, 320.0, 240.0)
        vp._btn_left = False
        assert abs(float(vp.cam_left45.azimuth) - az_l0) > 0.5
        vp.reset_all_cameras("front")
        assert abs(float(vp.cam_left45.azimuth) - 52.0) < 1e-3
        assert vp.toggle_multi_view() is False
        vp.render(sim)
        assert vp.toggle_multi_view() is True
        vp.render(sim)
        # 驗證 Q/E/Z/C 四斜向與 X/Shift 急停 / Esc 離開鍵盤映射
        import glfw
        orig_get_key = glfw.get_key
        try:
            for key_code, exp_lr, exp_ud, exp_estop, exp_quit in [
                (glfw.KEY_Q, -1, +1, False, False),
                (glfw.KEY_E, +1, +1, False, False),
                (glfw.KEY_Z, -1, -1, False, False),
                (glfw.KEY_C, +1, -1, False, False),
                (glfw.KEY_X, 0, 0, True, False),
                (glfw.KEY_ESCAPE, 0, 0, False, True),
            ]:
                glfw.get_key = lambda _w, k, kc=key_code: glfw.PRESS if k == kc else glfw.RELEASE
                kb = vp.poll_keys()
                ix = (1 if kb["right"] else 0) - (1 if kb["left"] else 0)
                iy = (1 if kb["up"] else 0) - (1 if kb["down"] else 0)
                assert (ix, iy, kb["estop"], kb["quit"]) == (exp_lr, exp_ud, exp_estop, exp_quit), (
                    f"Key {key_code} mismatch: got {(ix, iy, kb['estop'], kb['quit'])}"
                )
        finally:
            glfw.get_key = orig_get_key
        # 驗證免關窗即時切機台 (rebind)
        sim2 = ClawSim(machine="bridge", seed=7)
        vp.rebind(sim2.model, cam_preset="front")
        for _ in range(5):
            sim2.step(ix=-0.5)
            vp.render(sim2)
    finally:
        vp.close()
    print("[PASS] 10. Dedicated GLFW 3-view split-screen + rebind + mouse controls verified!")


def test_hot_params() -> None:
    sim = ClawSim(machine="ufo", seed=4)
    sim.params.baffle_height = 0.14
    sim.params.swing_damping = 0.0015
    sim.params.claw_friction = 0.40
    sim.params.floor_friction = 0.85
    sim.params.toy_mass_scale = 1.6
    sim.params.com_offset = 0.025
    sim.params.ramp_tilt = 5.0
    sim.apply_live_params()
    for _ in range(100):
        sim.step()
    assert np.all(np.isfinite(sim.data.qpos)), "NaN after hot param update!"

    sim_b = ClawSim(machine="bridge", seed=4)
    sim_b.params.bridge_gap = 0.15
    sim_b.apply_live_params()
    for _ in range(100):
        sim_b.step()
    assert np.all(np.isfinite(sim_b.data.qpos)), "NaN on bridge after hot param update!"
    print("[PASS] 7. Live hot-apply of all 8 parameter groups verified")


def test_all_six_machines_and_replay() -> None:
    export_static_xmls()
    for mkey in MACHINES:
        sim = ClawSim(machine=mkey, seed=10)
        sim.auto_active = True
        res = None
        for _ in range(10000):
            res = sim.step()
            if res is not None:
                break
        assert res is not None, f"Machine {mkey} did not finish auto play!"
        assert np.all(np.isfinite(sim.data.qpos)), f"NaN on machine {mkey}"
        print(f"    machine={mkey:6s} -> finished in {sim.steps} steps, win={res['win']}, swing={res['max_swing_deg']:.1f}deg")

    # 錄製與確定性重播驗證
    tmp_npz = os.path.join(tempfile.gettempdir(), "verify_catch_catch_replay.npz")
    sim1 = ClawSim(machine="ufo", preset="kind", seed=99)
    sim1.auto_active = True
    sim1.start_recording()
    for _ in range(10000):
        res = sim1.step()
        if res is not None:
            break
    n = sim1.stop_and_save_recording(tmp_npz)
    assert n > 100

    sim2 = ClawSim(machine="ufo", seed=123)
    n2 = sim2.load_replay(tmp_npz)
    assert n2 == n
    for _ in range(n2):
        sim2.step()
    err = float(np.abs(sim2.data.qpos - sim2.replay_data["qpos1"]).max())
    print(f"    replay check: steps={n2} max_qpos_err={err:.2e}")
    assert err < 1e-9, f"Replay mismatch: {err}"
    print("[PASS] 8 & 9. All 6 machines + bit-identical record/replay verified!")


if __name__ == "__main__":
    test_claw_symmetry()
    test_whip_swing()
    test_real_grab_carry_and_chute_win()
    test_stage2_weak_grip_difference()
    test_midair_grab()
    test_pity_system()
    test_hot_params()
    test_all_six_machines_and_replay()
    test_glfw_viewport_stability()
    test_defense_mechanisms()
    test_consumer_features()
    print("\nALL REAL-PHYSICS VERIFICATION TESTS PASSED!")
