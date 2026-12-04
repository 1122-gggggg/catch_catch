"""娃娃機訓練模擬器主程式.
鍵盤: 方向鍵/WASD 移動天車, Space=下爪, E=急停, R=重置, Q=離開.
pip install -r requirements.txt ; python main.py [--viewer|--headless]
"""
import argparse, math, os, sys, time
sys.path.insert(0, os.path.dirname(__file__))

from sim.params import ClawParams, RANDOMIZE
from sim.fsm import ClawFSM, State
from train.metrics import Metrics
import random

MACHINES = {
    # (xml, 目標xy, 取物xy, 本體, 勝利判定): xy=落點半徑內, drop=掉下桿面
    "ufo": ("model/claw_machine.xml", (0.28, 0.19), (-0.10, -0.05), "toy0", "xy"),
    "bridge": ("model/bridge.xml", (0.0, 0.0), (0.0, 0.0), "box0", "drop"),
    "mae": ("model/maetoshi.xml", (0.0, -0.18), (0.0, -0.01), "box0", "xy"),
    "hook": ("model/hook.xml", (-0.125, 0.0), (0.08, 0.0), "ring", "xy"),
    "yama": ("model/yama.xml", (0.28, 0.19), (0.0, 0.0), "yabox5", "xy"),
}


def trapezoid(cur, target, vel, vmax, accel, dt):
    err = target - cur
    if abs(err) < 1e-4:
        return target, 0.0
    v_des = max(-vmax, min(vmax, err * 4.0))
    dv = max(-accel * dt, min(accel * dt, v_des - vel))
    vel += dv
    cur += vel * dt
    if (err > 0 and cur > target) or (err < 0 and cur < target):
        cur, vel = target, 0.0
    return cur, vel

def apply_params(model, p: ClawParams):
    """把 8 組參數寫進編譯後 model (numpy arrays, 跨 MuJoCo 3/4 穩定)."""
    import mujoco
    def aid(n):
        return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
    def gid(n):
        return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n)
    def jid(n):
        return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
    # 爪力: actuator forcerange
    for an in ("ac0", "ac1", "ac2"):
        model.actuator_forcerange[aid(an)] = [-p.grip_strong, p.grip_strong]
    # 爪套摩擦
    for gn in ("tip0", "tip1", "tip2"):
        model.geom_friction[gid(gn)] = [p.claw_friction, 0.05, 0.05]
    # 擺錘阻尼 (甩爪幅度): joint -> dof
    for jn in ("swing_x", "swing_y"):
        dof = model.jnt_dofadr[jid(jn)]
        model.dof_damping[dof] = p.swing_damping
    # 擋板 / 洞口高度 (只在有該零件的機器上生效)
    if gid("baffle") >= 0:
        model.geom_size[gid("baffle")] = [0.005, 0.20, p.baffle_height / 2]
        model.geom_pos[gid("baffle")] = [p.baffle_x, 0, p.floor_z + p.baffle_height / 2]
    if gid("prize_floor") >= 0:
        model.geom_pos[gid("prize_floor")] = [0, 0, p.floor_z]

def randomize(p: ClawParams):
    for k, (lo, hi) in RANDOMIZE.items():
        setattr(p, k, random.uniform(lo, hi))
    return p
def poll_keyboard():
    """Windows 全域熱鍵狀態 (按住有效, 不需視窗焦點). 非 Windows 回傳 {}."""
    if os.name != "nt":
        return {}
    try:
        import ctypes
        get = ctypes.windll.user32.GetAsyncKeyState
    except Exception:
        return {}
    VK = {"left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28,
          "space": 0x20, "e": 0x45, "r": 0x52, "q": 0x51}
    out = {}
    for k, v in VK.items():
        try:
            out[k] = bool(get(v) & 0x8000)
        except Exception:
            out[k] = False
    try:
        if get(0x41) & 0x8000: out["left"] = True
        if get(0x44) & 0x8000: out["right"] = True
        if get(0x57) & 0x8000: out["up"] = True
        if get(0x53) & 0x8000: out["down"] = True
    except Exception:
        pass
    return out if any(out.values()) else {}

def run(headless=False, randomize_on_reset=False, machine="ufo", auto=False, record=None, replay=None):
    import mujoco
    import numpy as np
    rep = None
    if replay:
        rep = dict(np.load(replay, allow_pickle=True))
        machine = str(rep["machine"])  # 重播用錄製時的機台
    p = ClawParams()
    if randomize_on_reset:
        randomize(p)
    xml, hole, pick_xy, pick_body, win_mode = MACHINES[machine]
    model = mujoco.MjModel.from_xml_path(os.path.join(os.path.dirname(__file__), xml))
    apply_params(model, p)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)  # 首步碰撞需正確 xpos, 否則錄製/重播從第 0 步分叉
    if rep is not None:
        data.qpos[:] = rep["qpos0"]
        data.qvel[:] = rep["qvel0"]
        mujoco.mj_forward(model, data)
        print("replay: %s steps=%d" % (replay, len(rep["ctrl"])))
    qpos0, qvel0 = data.qpos.copy(), data.qvel.copy()
    ctrl_log = [] if record else None
    fr_log = [] if record else None

    fsm = ClawFSM(p)
    met = Metrics(hole_xy=hole)
    keys = {"grab": False, "estop": False}
    vx = vy = 0.0
    rx = ry = 0.0   # 伺服參考點 (持久, 非每步重抓 qpos, 否則權威只剩 ~0.1N)
    tx, ty = pick_xy if auto else (0.0, 0.0)   # auto 模式直接瞄準取物點
    auto_fired = False
    cable_prev, cable_stall = 0.0, 0.0
    pity_on = False
    cam_preset = os.getenv("CRANE_CAM", "front")

    # viewer (鍵盤走下方 poll_keyboard 全域熱鍵, 不需視窗焦點)
    viewer = None
    if not headless:
        try:
            import mujoco.viewer as viewer_mod
            viewer = viewer_mod.launch_passive(model, data)
            cam = getattr(viewer, "cam", None)
            if cam is not None:
                preset = {"front": (-90, -20, 1.4), "side": (0, -15, 1.2), "top": (-90, -80, 1.6)}.get(cam_preset, (-90, -20, 1.4))
                try:
                    cam.azimuth, cam.elevation, cam.distance = preset
                    cam.lookat = [0, 0, 0.3]
                except Exception:
                    pass
        except Exception as e:
            print("viewer unavailable, headless:", e)
            headless = True

    # USB 搖桿 (有接就用, 否則鍵盤/自動演示)
    try:
        from input.stick import Stick
        stick = Stick()
        print("stick:", stick)
    except Exception:
        stick = None

    dt = model.opt.timestep
    jx = model.joint("jx"); jy = model.joint("jy"); jz = model.joint("jz")
    qx = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "jx")
    qy = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "jy")
    qz = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "jz")

    print("params: weak=%.1fN strong=%.1fN mu=%.2f swing_d=%.3f" % (
        p.grip_weak, p.grip_strong, p.claw_friction, p.swing_damping))
    print("keys: 方向鍵/WASD 移動 Space 下爪 E 急停 R 重置 Q 離開 | 滑鼠左鍵旋轉/滾輪縮放/右鍵平移 | 重播中按操作鍵接管")
    steps = 0
    while True:
        otx, oty = tx, ty  # 重播接管判定用快照
        if stick:
            ax, ay, grab, estop = stick.read()
            if abs(ax) > 0.05 or abs(ay) > 0.05:
                tx = max(-0.32, min(0.32, tx + ax * p.gantry_vel * dt * 2))
                ty = max(-0.22, min(0.22, ty + ay * p.gantry_vel * dt * 2))
            if grab: keys["grab"] = True
            if estop: keys["estop"] = True
        # 鍵盤全域熱鍵 (Windows): 按住移動, 不需視窗焦點
        kb = poll_keyboard()
        if kb:
            st = p.gantry_vel * dt * 2
            if kb.get("left"): tx -= st
            if kb.get("right"): tx += st
            if kb.get("up"): ty += st
            if kb.get("down"): ty -= st
            tx = max(-0.32, min(0.32, tx))
            ty = max(-0.22, min(0.22, ty))
            if kb.get("space"): keys["grab"] = True
            if kb.get("e"): keys["estop"] = True
            if kb.get("q"): break
            if kb.get("r"):
                mujoco.mj_resetData(model, data)
                fsm.reset()
                tx, ty = 0.0, 0.0
                rx, ry = 0.0, 0.0
                vx = vy = 0.0
        # 重播中接手: 動到搖桿/按鍵(含R重置)即轉手動, 從當前狀態繼續玩
        if rep is not None and (tx != otx or ty != oty or keys["grab"] or keys["estop"] or (kb and kb.get("r"))):
            rep = None
            fsm.reset()
            print("takeover: 手動接管, 重播結束")
        # 急停: 瞬間把目標拉回 + 高減速 (激發甩爪)
        accel = p.estop_decel if keys["estop"] else p.gantry_accel
        if keys["estop"]:
            tx = rx = data.qpos[model.jnt_qposadr[qx]]
            ty = ry = data.qpos[model.jnt_qposadr[qy]]
            vx = vy = 0.0
            keys["estop"] = False

        rx, vx = trapezoid(rx, tx, vx, p.gantry_vel, accel, dt)
        ry, vy = trapezoid(ry, ty, vy, p.gantry_vel, accel, dt)
        data.ctrl[0] = rx
        data.ctrl[1] = ry

        # 鋼索 + 爪 FSM
        grip, close_deg = fsm.grip_target()
        # 保夾: 連敗達標後, 上升段強制最大爪力
        pity_now = p.pity_enabled and met.consec_miss >= p.pity_after and fsm.s in (State.LIFT, State.HOLD, State.CARRY)
        if pity_now:
            grip = p.pity_grip
            if not pity_on:
                print("保夾中! grip=%.1fN (連敗%d)" % (grip, met.consec_miss))
        pity_on = pity_now
        # 動態切爪力
        for an in ("ac0", "ac1", "ac2"):
            model.actuator(an).forcerange[:] = [-max(grip, 0.05), max(grip, 0.05)]
        close_rad = math.radians(close_deg)
        data.ctrl[3] = data.ctrl[4] = data.ctrl[5] = close_rad

        cable_z = data.qpos[model.jnt_qposadr[qz]]
        at_top = cable_z < 0.02
        # 簡化: DESCEND 時下放, 其他時收回
        if fsm.s == State.DESCEND:
            data.ctrl[2] = min(p.cable_max, cable_z + p.cable_speed * dt * 10)
            # 頂到娃娃下不去 = 已接觸: 卡住 0.5s 或超時 5s 直接抓取
            if cable_z > 0.03 and abs(cable_z - cable_prev) < 5e-5:
                cable_stall += dt
            else:
                cable_stall = 0.0
            if cable_stall > 0.5 or fsm.t > 5.0:
                fsm.to_grab()
                cable_stall = 0.0
        elif fsm.s in (State.LIFT, State.HOLD, State.CARRY):
            data.ctrl[2] = max(0.0, cable_z - p.cable_speed * dt * 10)
            if fsm.s == State.LIFT and fsm.t > 4.0:
                fsm.to_hold()  # 卡住 (盒子楔在桿上) 就接受半吊繼續流程

        # 自動試玩: 到達取物點後自動下爪
        if auto and not auto_fired and fsm.s == State.IDLE:
            if abs(data.qpos[model.jnt_qposadr[qx]] - tx) < 0.035 and abs(data.qpos[model.jnt_qposadr[qy]] - ty) < 0.035:
                keys["grab"] = True
                auto_fired = True
        released = fsm.step(dt, cable_z, at_top=at_top,
                            at_target=True, btn_grab=keys["grab"])
        keys["grab"] = False
        cable_prev = cable_z

        if os.getenv("CRANE_DEBUG") and steps % 500 == 0:
            print("dbg steps=%d fsm=%s cable=%.3f q=(%.3f,%.3f) t=(%.3f,%.3f) fired=%s" % (
                steps, fsm.s.name, cable_z, data.qpos[model.jnt_qposadr[qx]], data.qpos[model.jnt_qposadr[qy]], tx, ty, auto_fired))
        if rep is not None:
            k = steps % len(rep["ctrl"])
            data.ctrl[:] = rep["ctrl"][k]  # 播完自動循環
            model.actuator_forcerange[:] = rep["fr"][k]  # 爪力限制也是物理狀態
        if rep is not None and os.getenv("CRANE_DEBUG") and steps % 500 == 0:
            print("rep dbg steps=%d ctrl0=%.4f qx=%.4f" % (steps, float(data.ctrl[0]), float(data.qpos[model.jnt_qposadr[qx]])))
        mujoco.mj_step(model, data)
        steps += 1
        if ctrl_log is not None:
            ctrl_log.append(data.ctrl.copy())
            fr_log.append(model.actuator_forcerange.copy())
        if fsm.s == State.DONE and rep is None:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, pick_body)
            bx, by, bz = data.xpos[bid][:3]
            win = bz < 0.15 if win_mode == "drop" else math.dist((bx, by), hole) < 0.12
            met.score_try((bx, by), win)
            print("play: body=(%.3f, %.3f, %.3f) target=%s %s | %s" % (bx, by, bz, hole, "WIN" if win else "miss", met.report()))
            if auto:
                break
            fsm.reset()  # 互動模式: 計分後回到 IDLE 再玩一次
        if viewer:
            viewer.sync()
            if not viewer.is_running():
                break
        elif steps > 8000 or (rep is not None and headless and steps >= len(rep["ctrl"])):
            break
        time.sleep(0) if headless else None
    if rep is not None and headless:
        err = float(np.abs(data.qpos - rep["qpos1"]).max())
        print("replay check: max_qpos_err=%.2e %s" % (err, "MATCH" if err < 1e-6 else "MISMATCH"))
    if ctrl_log:
        np.savez(record, qpos0=qpos0, qvel0=qvel0, qpos1=data.qpos.copy(), ctrl=np.array(ctrl_log), fr=np.array(fr_log), machine=np.array(machine))
        print("record: %s steps=%d" % (record, len(ctrl_log)))
    print(met.report() if met.tries else "demo done (headless %d steps)" % steps)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--randomize", action="store_true")
    ap.add_argument("--machine", choices=list(MACHINES), default="ufo")
    ap.add_argument("--auto", action="store_true", help="自動試玩一次並計分")
    ap.add_argument("--cam", choices=["front", "side", "top"], default="front", help="視角預設 (側面練甩爪)")
    ap.add_argument("--record", metavar="NPZ", default=None, help="錄製本局操作")
    ap.add_argument("--replay", metavar="NPZ", default=None, help="重播錄製檔 (循環)")
    a = ap.parse_args()
    if a.replay:
        a.auto = False
    elif a.headless and not a.auto:
        a.auto = True  # headless 預設就是驗證用自動試玩
    os.environ["CRANE_CAM"] = a.cam
    run(headless=a.headless, randomize_on_reset=a.randomize, machine=a.machine, auto=a.auto, record=a.record, replay=a.replay)
