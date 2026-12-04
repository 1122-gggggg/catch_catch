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
    "ufo": ("model/claw_machine.xml", (0.28, 0.19)),   # 三爪洞口台
    "bridge": ("model/bridge.xml", (0.0, 0.0)),         # 橋渡し
    "mae": ("model/maetoshi.xml", (0.0, -0.18)),        # 前落とし
    "hook": ("model/hook.xml", (-0.125, 0.0)),          # フック掛銷位置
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

def run(headless=False, randomize_on_reset=False, machine="ufo"):
    import mujoco
    p = ClawParams()
    if randomize_on_reset:
        randomize(p)
    xml, hole = MACHINES[machine]
    model = mujoco.MjModel.from_xml_path(os.path.join(os.path.dirname(__file__), xml))
    apply_params(model, p)
    data = mujoco.MjData(model)

    fsm = ClawFSM(p)
    met = Metrics(hole_xy=hole)
    keys = {"ax": 0.0, "ay": 0.0, "grab": False, "estop": False}
    vx = vy = 0.0
    tx, ty = 0.0, 0.0   # 目標位置
    estop_vx = estop_vy = 0.0

    # viewer / keyboard
    viewer = None
    if not headless:
        try:
            import mujoco.viewer as viewer_mod
            viewer = viewer_mod.launch_passive(model, data)
            def on_key(key, scancode, act):
                import glfw
                if act not in (glfw.PRESS, glfw.REPEAT):
                    return
                if key == glfw.KEY_SPACE: keys["grab"] = True
                if key == glfw.KEY_E:
                    keys["estop"] = True
                if key == glfw.KEY_R:
                    mujoco.mj_resetData(model, data)
                    fsm.reset()
            # 簡易鍵盤輪詢另外用 stick fallback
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
    sim_t = 0.0
    # 自動演示目標: 來回移動天車
    demo_t = 0.0
    jx = model.joint("jx"); jy = model.joint("jy"); jz = model.joint("jz")
    qx = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "jx")
    qy = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "jy")
    qz = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "jz")

    print("params: weak=%.1fN strong=%.1fN mu=%.2f swing_d=%.3f" % (
        p.grip_weak, p.grip_strong, p.claw_friction, p.swing_damping))
    print("keys: Space=下爪 E=急停 (viewer)")
    steps = 0
    while True:
        if stick:
            ax, ay, grab, estop = stick.read()
            if abs(ax) > 0.05 or abs(ay) > 0.05:
                tx = max(-0.32, min(0.32, tx + ax * p.gantry_vel * dt * 4))
                ty = max(-0.22, min(0.22, ty + ay * p.gantry_vel * dt * 4))
            if grab: keys["grab"] = True
            if estop: keys["estop"] = True
        # 急停: 瞬間把目標拉回 + 高減速 (激發甩爪)
        accel = p.estop_decel if keys["estop"] else p.gantry_accel
        if keys["estop"]:
            tx, ty = data.qpos[model.jnt_qposadr[qx]], data.qpos[model.jnt_qposadr[qy]]
            vx = vy = 0.0
            keys["estop"] = False

        cx, vx = trapezoid(data.qpos[model.jnt_qposadr[qx]], tx, vx, p.gantry_vel, accel, dt)
        cy, vy = trapezoid(data.qpos[model.jnt_qposadr[qy]], ty, vy, p.gantry_vel, accel, dt)
        data.ctrl[model.actuator("ax").id].clip(0, 0) if False else None
        data.ctrl[0] = cx
        data.ctrl[1] = cy

        # 鋼索 + 爪 FSM
        grip, close_deg = fsm.grip_target()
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
        elif fsm.s in (State.LIFT, State.HOLD, State.CARRY):
            data.ctrl[2] = max(0.0, cable_z - p.cable_speed * dt * 10)

        released = fsm.step(dt, cable_z, at_top=at_top,
                            at_target=True, btn_grab=keys["grab"])
        keys["grab"] = False

        mujoco.mj_step(model, data)
        sim_t += dt
        steps += 1
        if viewer:
            viewer.sync()
            if not viewer.is_running():
                break
        elif steps > 2000:
            break
        time.sleep(0) if headless else None
    print(met.report() if met.tries else "demo done (headless %d steps)" % steps)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--randomize", action="store_true")
    ap.add_argument("--machine", choices=list(MACHINES), default="ufo")
    a = ap.parse_args()
    run(headless=a.headless, randomize_on_reset=a.randomize, machine=a.machine)
