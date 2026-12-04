"""真實夾娃娃機核心物理引擎與控制器 (MuJoCo 4.x).

整合：
- 真實天車速度/加減速/急停甩爪控制 (500Hz 物理步進 + 60Hz 即時同步)
- 全 8 大類參數即時熱更新 (含質量倍率、重心偏移、擋板高度、斜坡傾角、橋桿間距、摩擦與阻尼)
- 爪力力臂換算 + 平滑開合角速度 + 觸底/撞物微動開關感應 + 二收空中收爪 + 觸頂微震
- 真實紅外線洞口光眼出貨偵測 (多商品獨立追蹤，不重複計分，支援多爪攻略)
- 3D 瞄準輔助雷射十字線 (viewer.user_scn, 可一鍵開關)
- 位元級一致 (bit-identical) 錄製/重播與隨時手動接管
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Set, Tuple

import mujoco
import numpy as np

from model.builder import CLAW_LEVER_ARM, MACHINES, MachineSpec, build_machine_xml
from sim.fsm import ClawFSM, State
from sim.params import ClawParams, apply_preset, randomize_params
from train.metrics import Metrics


# 經實測驗證之 MuJoCo 鏡頭參數 (az=90° 位於機台正前方 -Y 看向 +Y: A=左 D=右 W=深 S=近)
CAMERA_PRESETS: Dict[str, Tuple[float, float, float, Tuple[float, float, float]]] = {
    "front": (90.0, -17.0, 1.46, (0.0, 0.0, 0.44)),
    "side": (180.0, -13.0, 1.38, (0.0, 0.0, 0.44)),
    "top": (90.0, -82.0, 1.54, (0.0, 0.0, 0.35)),
    "chute": (62.0, -23.0, 0.78, (-0.19, -0.17, 0.30)),
}


def apply_camera_preset(viewer, preset_name: str) -> None:
    cam = getattr(viewer, "cam", None)
    if cam is None:
        return
    az, el, dist, look = CAMERA_PRESETS.get(preset_name, CAMERA_PRESETS["front"])
    try:
        cam.azimuth = az
        cam.elevation = el
        cam.distance = dist
        cam.lookat[:] = look
    except Exception:
        pass


def _euler_deg_to_quat(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    """XYZ Euler (deg) -> MuJoCo quaternion [w, x, y, z]."""
    rx, ry, rz = math.radians(rx_deg) / 2.0, math.radians(ry_deg) / 2.0, math.radians(rz_deg) / 2.0
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    w = cx * cy * cz + sx * sy * sz
    x = sx * cy * cz - cx * sy * sz
    y = cx * sy * cz + sx * cy * sz
    z = cx * cy * sz - sx * sy * cz
    return np.array([w, x, y, z], dtype=np.float64)


class ClawSim:
    def __init__(
        self,
        machine: str = "ufo",
        params: ClawParams | None = None,
        preset: str | None = None,
        randomize: bool = False,
        seed: int | None = None,
    ):
        if machine not in MACHINES:
            raise KeyError(f"Unknown machine '{machine}'")
        self.machine = machine
        self.spec: MachineSpec = MACHINES[machine]
        self.rng = random.Random(seed)
        self.params = params.copy() if params is not None else ClawParams()
        if params is None:
            apply_preset(self.params, preset or self.spec.default_preset)
        if randomize:
            randomize_params(self.params, self.rng)

        # 建置物理模型 (初始以標準質量=1.0, com=0.015 記錄基準，便於後續即時縮放)
        self.xml = build_machine_xml(machine, self.params)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)

        self.n_fingers = 3 if self.spec.claw_type == "3prong" else 2
        self.dt = float(self.model.opt.timestep)

        # 索引快取
        self.jx_id = self._jid("jx")
        self.jy_id = self._jid("jy")
        self.jz_id = self._jid("jz")
        self.swx_id = self._jid("swing_x")
        self.swy_id = self._jid("swing_y")
        self.yaw_id = self._jid("claw_yaw")
        self.qx_adr = int(self.model.jnt_qposadr[self.jx_id])
        self.qy_adr = int(self.model.jnt_qposadr[self.jy_id])
        self.qz_adr = int(self.model.jnt_qposadr[self.jz_id])
        self.swx_qadr = int(self.model.jnt_qposadr[self.swx_id])
        self.swy_qadr = int(self.model.jnt_qposadr[self.swy_id])
        self.yaw_qadr = int(self.model.jnt_qposadr[self.yaw_id])
        self.swx_dadr = int(self.model.jnt_dofadr[self.swx_id])
        self.swy_dadr = int(self.model.jnt_dofadr[self.swy_id])
        self.jz_dadr = int(self.model.jnt_dofadr[self.jz_id])
        self.yaw_dadr = int(self.model.jnt_dofadr[self.yaw_id])

        self.claw_jids = [self._jid(f"claw{i}") for i in range(self.n_fingers)]
        self.claw_qadrs = [int(self.model.jnt_qposadr[j]) for j in self.claw_jids]
        self.claw_aids = [self._aid(f"ac{i}") for i in range(self.n_fingers)]
        self.tip_gids = [self._gid(f"tip{i}") for i in range(self.n_fingers)]
        self.tip_ref_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "claw_tip_ref")

        self.prize_bids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, b)
            for b in self.spec.prize_bodies
        ]

        # 保存基準質量與重心 (以當前 params 反推 scale=1.0 基準值，確保熱調不飄移)
        base_scale = max(0.3, self.params.toy_mass_scale)
        self._base_mass: Dict[int, float] = {}
        self._base_inertia: Dict[int, np.ndarray] = {}
        self._base_ipos: Dict[int, np.ndarray] = {}
        self._com_axis_sign: Dict[int, Tuple[int, float]] = {}
        for idx, bid in enumerate(self.prize_bids):
            self._base_mass[bid] = float(self.model.body_mass[bid]) / base_scale
            self._base_inertia[bid] = self.model.body_inertia[bid].copy() / base_scale
            ipos = self.model.body_ipos[bid].copy()
            # 紀錄偏心軸向 (供即時調整 com_offset)
            axis = 0 if idx % 2 == 0 else 1
            sign = 1.0 if idx % 2 == 0 else -1.0
            self._base_ipos[bid] = ipos
            self._com_axis_sign[bid] = (axis, sign)

        self.fsm = ClawFSM(self.params, rng=self.rng)
        self.metrics = Metrics(hole_xy=self.spec.carry_xy)
        self.won_bodies: Set[str] = set()

        # 控制狀態
        self.rx = 0.0
        self.ry = 0.0
        self.vx = 0.0
        self.vy = 0.0
        self.cable_cmd = 0.0
        self.claw_cmd_deg = self.params.claw_open_deg
        self.cable_prev = 0.0
        self.cable_stall = 0.0
        self.play_max_swing_deg = 0.0
        self._prev_grab_btn = False
        self._prev_estop_btn = False

        # 錄製 / 重播
        self.ctrl_log: Optional[List[np.ndarray]] = None
        self.fr_log: Optional[List[np.ndarray]] = None
        self.jolt_log: Optional[List[Tuple[int, float, float, float]]] = None
        self.qpos0: Optional[np.ndarray] = None
        self.qvel0: Optional[np.ndarray] = None
        self.qacc_ws0: Optional[np.ndarray] = None
        self.replay_data: Optional[dict] = None
        self.replay_jolts: Dict[int, Tuple[float, float, float]] = {}
        self.replay_step = 0
        self.steps = 0

        # 自動試玩狀態
        self.auto_active = False
        self.auto_fired = False
        self.auto_target = self.spec.auto_pick_xy

        # 遊戲體驗強化: 音效/UI 事件佇列、30秒實戰倒數計時、3D 提示橫幅、清台自動補貨
        self.events: List[str] = []
        self.timer_enabled = False
        self.timer_limit = 30.0
        self.timer_left = self.timer_limit
        self.timer_running = False
        self.banner_text = ""
        self.banner_kind = "info"  # "info" | "win" | "pity" | "clear"
        self.banner_timer = 0.0
        self._pending_refill_timer = 0.0
        self._prev_state = State.IDLE
        self._prev_stage2 = False

        # 初始化模型參數與姿勢 (讓爪子一開始就張開在頂部並穩定商品)
        self.apply_live_params()
        self.reset_scene(keep_metrics=True)

    # --- MuJoCo ID helpers ---
    def _jid(self, name: str) -> int:
        return int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name))

    def _aid(self, name: str) -> int:
        return int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name))

    def _gid(self, name: str) -> int:
        return int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name))

    def apply_live_params(self) -> None:
        """將 ClawParams 全 8 大類參數即時寫入已編譯的 MjModel，無需重開視窗."""
        p = self.params
        # 1. 爪套摩擦係數
        for gid in self.tip_gids:
            if gid >= 0:
                self.model.geom_friction[gid] = [max(0.1, p.claw_friction), 0.05, 0.02]

        # 2. 擺錘阻尼 + 防甩片 (動態縮限擺角 range + 加重防甩橡膠阻尼 + 顯示 3D 防甩片)
        anti = max(0.0, min(1.0, float(p.anti_swing)))
        max_sw_deg = 42.0 - 36.5 * anti   # 0.0 -> ±42°, 0.75 -> ±14.6°, 1.0 -> ±5.5°
        max_sw_rad = math.radians(max_sw_deg)
        self.model.jnt_range[self.swx_id] = [-max_sw_rad, max_sw_rad]
        self.model.jnt_range[self.swy_id] = [-max_sw_rad, max_sw_rad]
        eff_sd = max(0.0005, p.swing_damping) + 0.055 * (anti * anti)
        self.model.dof_damping[self.swx_dadr] = eff_sd
        self.model.dof_damping[self.swy_dadr] = eff_sd

        # 3D 防甩片視覺更新 (四片紅橘防甩膠條隨強度夾緊鋼索)
        fl, fr = self._gid("anti_swing_l"), self._gid("anti_swing_r")
        ff_id, fb = self._gid("anti_swing_f"), self._gid("anti_swing_b")
        if fl >= 0 and fr >= 0 and ff_id >= 0 and fb >= 0:
            if anti < 0.03:
                for g in (fl, fr, ff_id, fb):
                    self.model.geom_rgba[g][3] = 0.0
            else:
                gap = 0.044 - 0.030 * anti
                half_h = 0.025 + 0.032 * anti
                zc = -0.028 - half_h
                alpha = 0.45 + 0.35 * anti
                self.model.geom_pos[fl] = [-gap, 0.0, zc]
                self.model.geom_pos[fr] = [gap, 0.0, zc]
                self.model.geom_pos[ff_id] = [0.0, -gap, zc]
                self.model.geom_pos[fb] = [0.0, gap, zc]
                for g in (fl, fr):
                    self.model.geom_size[g] = [0.003, gap, half_h]
                    self.model.geom_rgba[g][3] = alpha
                for g in (ff_id, fb):
                    self.model.geom_size[g] = [gap, 0.003, half_h]
                    self.model.geom_rgba[g][3] = alpha

        # 2b. 鋼索自然轉爪阻尼 (claw_spin=0 時鎖穩不轉, >0 時隨鋼索捲動自然旋轉)
        self.model.dof_damping[self.yaw_dadr] = 0.85 if p.claw_spin <= 0.01 else 0.010

        # 2c. 洞口彈力繩 / 門檻橫桿 (跨過洞口中段, 撞到會彈回!)
        cord_gid = self._gid("chute_cord")
        if cord_gid >= 0:
            if p.chute_cord:
                ch = max(0.01, min(0.15, float(p.chute_cord_height)))
                self.model.geom_pos[cord_gid][2] = 0.24 + ch
                self.model.geom_contype[cord_gid] = 1
                self.model.geom_conaffinity[cord_gid] = 3
                self.model.geom_rgba[cord_gid][3] = 0.96
            else:
                self.model.geom_pos[cord_gid][2] = -0.50
                self.model.geom_contype[cord_gid] = 0
                self.model.geom_conaffinity[cord_gid] = 0
                self.model.geom_rgba[cord_gid][3] = 0.0

        # 3. 台面 / 桿面摩擦
        ff = max(0.12, p.floor_friction)
        for gn in ("floor_right", "floor_back_left", "bar0", "bar1", "shelf"):
            gid = self._gid(gn)
            if gid >= 0:
                self.model.geom_friction[gid] = [ff, 0.04, 0.02]

        # 4. 透明 L 型擋板高度 + 警示膠條
        bh = max(0.0, min(0.20, p.baffle_height))
        bh_half = max(0.002, bh / 2.0)
        bx, by = self._gid("baffle_x"), self._gid("baffle_y")
        tx, ty = self._gid("baffle_trim_x"), self._gid("baffle_trim_y")
        if bx >= 0 and by >= 0:
            if bh < 0.004:
                # 高度近乎 0 時縮入板下並隱藏碰撞效果
                self.model.geom_size[bx][2] = 0.001
                self.model.geom_pos[bx][2] = 0.22
                self.model.geom_size[by][2] = 0.001
                self.model.geom_pos[by][2] = 0.22
                if tx >= 0:
                    self.model.geom_rgba[tx][3] = 0.0
                if ty >= 0:
                    self.model.geom_rgba[ty][3] = 0.0
            else:
                self.model.geom_size[bx][2] = bh_half
                self.model.geom_pos[bx][2] = 0.24 + bh_half
                self.model.geom_size[by][2] = bh_half
                self.model.geom_pos[by][2] = 0.24 + bh_half
                if tx >= 0:
                    self.model.geom_pos[tx][2] = 0.24 + bh
                    self.model.geom_rgba[tx][3] = 0.95
                if ty >= 0:
                    self.model.geom_pos[ty][2] = 0.24 + bh
                    self.model.geom_rgba[ty][3] = 0.95

        # 5. 場地斜坡傾角 (floor_right 繞 Y 軸傾斜往洞口, mae 層板繞 X 軸前傾)
        fr_gid = self._gid("floor_right")
        if fr_gid >= 0:
            self.model.geom_quat[fr_gid] = _euler_deg_to_quat(0.0, -float(p.ramp_tilt), 0.0)
        sh_gid = self._gid("shelf")
        if sh_gid >= 0:
            self.model.geom_quat[sh_gid] = _euler_deg_to_quat(-float(p.ramp_tilt), 0.0, 0.0)

        # 6. 日系橋渡し雙桿間距
        b0, b1 = self._gid("bar0"), self._gid("bar1")
        if b0 >= 0 and b1 >= 0:
            bar_r = 0.011
            by_pos = max(0.055, min(0.12, p.bridge_gap / 2.0 + bar_r))
            self.model.geom_pos[b0][1] = by_pos
            self.model.geom_pos[b1][1] = -by_pos

        # 7. 商品重量倍率與偏心重心 (不更動當前姿勢, 透過 mj_setConst 更新慣性矩陣)
        ms = max(0.3, min(3.0, p.toy_mass_scale))
        for bid in self.prize_bids:
            self.model.body_mass[bid] = self._base_mass[bid] * ms
            self.model.body_inertia[bid] = self._base_inertia[bid] * ms
            if self.spec.key in ("ufo", "box", "yama", "bridge", "mae"):
                bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
                if "box" in bname:
                    axis, sign = self._com_axis_sign[bid]
                    new_ipos = self._base_ipos[bid].copy()
                    new_ipos[axis] = sign * p.com_offset
                    self.model.body_ipos[bid] = new_ipos
                    if hasattr(self.model, "body_sameframe"):
                        self.model.body_sameframe[bid] = 0
        # 儲存目前 qpos/qvel 後呼叫 mj_setConst 以確保不影響物理狀態
        saved_qpos = self.data.qpos.copy()
        saved_qvel = self.data.qvel.copy()
        mujoco.mj_setConst(self.model, self.data)
        self.data.qpos[:] = saved_qpos
        self.data.qvel[:] = saved_qvel
        mujoco.mj_forward(self.model, self.data)

    def reset_scene(self, keep_metrics: bool = True, randomize: bool = False) -> None:
        """重置機台所有商品與天車至初始待機姿勢 (爪子張開於頂部)."""
        if randomize:
            randomize_params(self.params, self.rng)
            self.apply_live_params()

        mujoco.mj_resetData(self.model, self.data)
        self.fsm.reset()
        self.won_bodies.clear()

        self.rx = 0.0
        self.ry = 0.0
        self.vx = 0.0
        self.vy = 0.0
        self.cable_cmd = 0.0
        self.claw_cmd_deg = self.params.claw_open_deg
        self.cable_prev = 0.0
        self.cable_stall = 0.0
        self.play_max_swing_deg = 0.0
        self._prev_grab_btn = False
        self._prev_estop_btn = False
        self.auto_fired = False
        self.timer_left = self.timer_limit
        self.timer_running = False
        self._pending_refill_timer = 0.0
        self._prev_state = State.IDLE
        self._prev_stage2 = False

        # 初始即令爪指張開 (無初始彈跳)
        open_rad = math.radians(self.params.claw_open_deg)
        for qadr in self.claw_qadrs:
            self.data.qpos[qadr] = open_rad
        self.data.ctrl[0] = 0.0
        self.data.ctrl[1] = 0.0
        self.data.ctrl[2] = 0.0
        for i in range(self.n_fingers):
            self.data.ctrl[3 + i] = open_rad

        mujoco.mj_forward(self.model, self.data)
        # 預跑 0.25s 讓商品完全自然落穩於檯面/桿上
        for _ in range(125):
            mujoco.mj_step(self.model, self.data)
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self.qpos0 = self.data.qpos.copy()
        self.qvel0 = self.data.qvel.copy()
        self.steps = 0
        if not keep_metrics:
            self.metrics.reset()

    # --- 錄製 / 重播 ---
    def start_recording(self) -> None:
        self.qpos0 = self.data.qpos.copy()
        self.qvel0 = self.data.qvel.copy()
        self.qacc_ws0 = self.data.qacc_warmstart.copy()
        self.ctrl_log = []
        self.fr_log = []
        self.jolt_log = []

    def stop_and_save_recording(self, path: str) -> int:
        if not self.ctrl_log:
            return 0
        jolts = np.array(self.jolt_log, dtype=np.float64) if self.jolt_log else np.zeros((0, 4), dtype=np.float64)
        np.savez(
            path,
            qpos0=self.qpos0,
            qvel0=self.qvel0,
            qacc_ws0=self.qacc_ws0 if self.qacc_ws0 is not None else np.zeros_like(self.data.qacc_warmstart),
            qpos1=self.data.qpos.copy(),
            ctrl=np.array(self.ctrl_log),
            fr=np.array(self.fr_log),
            jolts=jolts,
            machine=np.array(self.machine),
            params_json=np.array(self.params.to_json()),
        )
        n = len(self.ctrl_log)
        self.ctrl_log = None
        self.fr_log = None
        self.jolt_log = None
        return n

    def load_replay(self, path: str) -> int:
        rep = dict(np.load(path, allow_pickle=True))
        if "params_json" in rep:
            self.params = ClawParams.from_json(str(rep["params_json"]))
            self.fsm.p = self.params
            # 以錄製當時完全一致的參數重編模型，確保 geom/inertial 位元級相同
            self.xml = build_machine_xml(self.machine, self.params)
            self.model = mujoco.MjModel.from_xml_string(self.xml)
            self.data = mujoco.MjData(self.model)
            self.apply_live_params()
        self.replay_data = rep
        self.replay_jolts = {}
        if "jolts" in rep and len(rep["jolts"]) > 0:
            for row in rep["jolts"]:
                self.replay_jolts[int(row[0])] = (float(row[1]), float(row[2]), float(row[3]))
        self.replay_step = 0
        self.data.qpos[:] = rep["qpos0"]
        self.data.qvel[:] = rep["qvel0"]
        if "qacc_ws0" in rep:
            self.data.qacc_warmstart[:] = rep["qacc_ws0"]
        mujoco.mj_forward(self.model, self.data)
        return len(rep["ctrl"])

    def cancel_replay_takeover(self) -> None:
        """重播中玩家一碰操作即平順接管為手動模式."""
        if self.replay_data is None:
            return
        self.replay_data = None
        self.rx = float(self.data.qpos[self.qx_adr])
        self.ry = float(self.data.qpos[self.qy_adr])
        self.vx = 0.0
        self.vy = 0.0
        self.cable_cmd = float(self.data.qpos[self.qz_adr])
        self.claw_cmd_deg = math.degrees(float(self.data.qpos[self.claw_qadrs[0]]))
        self.fsm.reset()

    # --- 狀態讀取 ---
    def swing_angles_deg(self) -> Tuple[float, float, float]:
        sx = math.degrees(float(self.data.qpos[self.swx_qadr]))
        sy = math.degrees(float(self.data.qpos[self.swy_qadr]))
        return sx, sy, math.hypot(sx, sy)

    def cable_depth(self) -> float:
        return float(self.data.qpos[self.qz_adr])

    def claw_tip_world_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.tip_ref_sid].copy()

    def check_new_wins(self) -> List[str]:
        """真實出貨光眼判定：檢查本局是否有任何尚未得分的獎品實際落入洞口/掉落區."""
        newly_won: List[str] = []
        bounds = self.spec.chute_bounds
        z_thr = self.spec.win_z_threshold
        for bname, bid in zip(self.spec.prize_bodies, self.prize_bids):
            if bname in self.won_bodies:
                continue
            bx, by, bz = self.data.xpos[bid][:3]
            if bz < z_thr:
                if bounds is None:
                    newly_won.append(bname)
                else:
                    xmin, xmax, ymin, ymax = bounds
                    if xmin <= bx <= xmax and ymin <= by <= ymax:
                        newly_won.append(bname)
        return newly_won

    def closest_prize_xy(self) -> Tuple[float, float]:
        best_xy = (0.0, 0.0)
        best_d = 1e9
        for bname, bid in zip(self.spec.prize_bodies, self.prize_bids):
            if bname in self.won_bodies:
                continue
            bx, by = float(self.data.xpos[bid][0]), float(self.data.xpos[bid][1])
            d = math.dist((bx, by), self.spec.carry_xy)
            if d < best_d:
                best_d = d
                best_xy = (bx, by)
        return best_xy

    def _update_gantry_axis(
        self, pos: float, vel: float, inp: float, estop: bool, lo: float, hi: float
    ) -> Tuple[float, float]:
        p = self.params
        dt = self.dt
        if estop:
            v_des = 0.0
            acc = p.estop_decel
        elif abs(inp) > 0.05:
            v_des = max(-1.0, min(1.0, inp)) * p.gantry_vel
            # 反向急推時以急停加速度煞停反衝，真實還原左右搖晃甩爪!
            reversing = (vel * v_des) < -1e-4
            acc = p.estop_decel if reversing else p.gantry_accel
        else:
            v_des = 0.0
            acc = p.gantry_decel

        dv = max(-acc * dt, min(acc * dt, v_des - vel))
        vel += dv
        pos += vel * dt
        if pos <= lo:
            pos, vel = lo, max(0.0, vel)
        elif pos >= hi:
            pos, vel = hi, min(0.0, vel)
        return pos, vel

    def _drive_towards(
        self, pos: float, vel: float, target: float, vmax: float, accel: float, lo: float, hi: float
    ) -> Tuple[float, float]:
        dt = self.dt
        err = target - pos
        if abs(err) < 5e-4 and abs(vel) < 0.01:
            return target, 0.0
        # 梯形速度煞車距離估算
        stop_v = math.sqrt(2.0 * accel * abs(err))
        v_des = math.copysign(min(vmax, stop_v), err)
        dv = max(-accel * dt, min(accel * dt, v_des - vel))
        vel += dv
        pos += vel * dt
        if (err > 0 and pos > target) or (err < 0 and pos < target):
            pos, vel = target, 0.0
        return max(lo, min(hi, pos)), vel

    def pop_events(self) -> List[str]:
        """取出本幀產生的音效與提示事件並清空佇列."""
        ev = list(self.events)
        self.events.clear()
        return ev

    def set_banner(self, text: str, kind: str = "info", duration: float = 3.0) -> None:
        self.banner_text = text
        self.banner_kind = kind
        self.banner_timer = duration

    def set_timer_enabled(self, enabled: bool) -> None:
        self.timer_enabled = bool(enabled)
        self.timer_left = self.timer_limit
        self.timer_running = False

    def step(
        self,
        ix: float = 0.0,
        iy: float = 0.0,
        grab: bool = False,
        estop: bool = False,
    ) -> Optional[Dict[str, object]]:
        """執行單一物理步 (dt=0.002s)。若本局剛結束則回傳結算字典，否則回傳 None."""
        p = self.params
        dt = self.dt

        if self.banner_timer > 0.0:
            self.banner_timer = max(0.0, self.banner_timer - dt)
            if self.banner_timer == 0.0:
                self.banner_text = ""

        # 清台延遲自動補貨 (讓玩家看完慶祝後自動補滿商品)
        if self._pending_refill_timer > 0.0:
            self._pending_refill_timer -= dt
            if self._pending_refill_timer <= 0.0 and self.fsm.s == State.IDLE:
                self.reset_scene(keep_metrics=True)
                self.set_banner("TABLE REFILLED! READY TO PLAY", kind="info", duration=2.5)

        # 邊緣觸發 (避免按住 Space 造成下爪瞬間馬上二收)
        grab_edge = grab and not self._prev_grab_btn
        estop_edge = estop and not self._prev_estop_btn
        self._prev_grab_btn = grab
        self._prev_estop_btn = estop

        # 實戰 30 秒倒數計時 (開始操作搖桿後啟動，時間到自動下爪!)
        if self.replay_data is None and not self.auto_active and self.timer_enabled and self.fsm.s == State.IDLE:
            if abs(ix) > 0.05 or abs(iy) > 0.05:
                self.timer_running = True
            if self.timer_running:
                self.timer_left = max(0.0, self.timer_left - dt)
                if self.timer_left <= 0.0:
                    grab_edge = True
                    self.timer_running = False
                    self.set_banner("TIME UP! AUTO DROP", kind="info", duration=1.8)
        elif self.fsm.s != State.IDLE:
            self.timer_running = False
            self.timer_left = self.timer_limit

        # 重播接管檢查
        if self.replay_data is not None:
            if abs(ix) > 0.05 or abs(iy) > 0.05 or grab_edge or estop_edge:
                self.cancel_replay_takeover()
                print("takeover: 玩家手動接管，結束重播")

        # --- 重播分支 ---
        if self.replay_data is not None:
            ctrl_arr = self.replay_data["ctrl"]
            fr_arr = self.replay_data["fr"]
            k = self.replay_step % len(ctrl_arr)
            if self.replay_step > 0 and k == 0:
                self.data.qpos[:] = self.replay_data["qpos0"]
                self.data.qvel[:] = self.replay_data["qvel0"]
                if "qacc_ws0" in self.replay_data:
                    self.data.qacc_warmstart[:] = self.replay_data["qacc_ws0"]
                mujoco.mj_forward(self.model, self.data)
            self.data.ctrl[:] = ctrl_arr[k]
            self.model.actuator_forcerange[:] = fr_arr[k]
            if k in self.replay_jolts:
                djz, dswx, dswy = self.replay_jolts[k]
                self.data.qvel[self.jz_dadr] += djz
                self.data.qvel[self.swx_dadr] += dswx
                self.data.qvel[self.swy_dadr] += dswy
            if self.params.claw_spin > 0.01:
                self.data.qfrc_applied[self.yaw_dadr] = 0.022 * self.params.claw_spin * float(self.data.qvel[self.jz_dadr])
            else:
                self.data.qfrc_applied[self.yaw_dadr] = 0.0
            mujoco.mj_step(self.model, self.data)
            self.replay_step += 1
            self.steps += 1
            return None

        # --- 自動試玩分支 (用於 --auto / --headless 驗證) ---
        if self.auto_active and self.fsm.s == State.IDLE and not self.auto_fired:
            tx, ty = self.auto_target
            self.rx, self.vx = self._drive_towards(self.rx, self.vx, tx, p.gantry_vel, p.gantry_accel, -0.30, 0.30)
            self.ry, self.vy = self._drive_towards(self.ry, self.vy, ty, p.gantry_vel, p.gantry_accel, -0.26, 0.26)
            qx_now = float(self.data.qpos[self.qx_adr])
            qy_now = float(self.data.qpos[self.qy_adr])
            if abs(qx_now - tx) < 0.015 and abs(qy_now - ty) < 0.015 and abs(self.vx) < 0.02 and abs(self.vy) < 0.02:
                grab_edge = True
                self.auto_fired = True
        elif self.fsm.is_player_movable():
            # 玩家手動操作天車 (真實加減速 + 反向/急停甩爪)
            self.rx, self.vx = self._update_gantry_axis(self.rx, self.vx, ix, estop or estop_edge, -0.30, 0.30)
            self.ry, self.vy = self._update_gantry_axis(self.ry, self.vy, iy, estop or estop_edge, -0.26, 0.26)
        elif self.fsm.s == State.CARRY:
            cx, cy = self.spec.carry_xy
            self.rx, self.vx = self._drive_towards(self.rx, self.vx, cx, p.gantry_vel * 0.9, p.gantry_accel, -0.30, 0.30)
            self.ry, self.vy = self._drive_towards(self.ry, self.vy, cy, p.gantry_vel * 0.9, p.gantry_accel, -0.26, 0.26)
        else:
            # DESCEND / GRAB / LIFT / HOLD / DROP 期間天車平穩停住
            self.rx, self.vx = self._update_gantry_axis(self.rx, self.vx, 0.0, False, -0.30, 0.30)
            self.ry, self.vy = self._update_gantry_axis(self.ry, self.vy, 0.0, False, -0.26, 0.26)

        self.data.ctrl[0] = self.rx
        self.data.ctrl[1] = self.ry

        # --- 鋼索伸縮與觸底/撞物微動開關感應 ---
        cable_z = self.cable_depth()
        at_top = self.cable_cmd <= 0.002 and cable_z < 0.026
        if self.fsm.s == State.DESCEND:
            self.cable_cmd = min(p.cable_max, self.cable_cmd + p.cable_speed * dt)
            lag = self.cable_cmd - cable_z
            if cable_z > 0.04 and (lag > 0.022 or abs(cable_z - self.cable_prev) < 4e-5):
                self.cable_stall += dt
            else:
                self.cable_stall = 0.0
            if self.cable_stall >= 0.16:
                self.cable_cmd = cable_z
                self.fsm.begin_grab(cable_z, midair=False)
                self.cable_stall = 0.0
        elif self.fsm.s == State.GRAB:
            # 收爪期間維持在接觸深度 (避免把商品壓進地面或過早拉起)
            pass
        elif self.fsm.s == State.LIFT:
            self.cable_cmd = max(0.0, self.cable_cmd - p.cable_lift_speed * dt)
        else:
            self.cable_cmd = max(0.0, self.cable_cmd - p.cable_lift_speed * dt)
            self.cable_stall = 0.0

        self.data.ctrl[2] = self.cable_cmd

        # --- 爪力力矩轉換 + 平滑閉合速度 ---
        grip_force_n, target_deg = self.fsm.grip_target()
        # 角度斜率限制 (模擬真實馬達/電磁鐵閉合速度)
        rate = p.claw_close_speed if target_deg > self.claw_cmd_deg else max(125.0, p.claw_close_speed * 1.35)
        max_ddeg = rate * dt
        diff = target_deg - self.claw_cmd_deg
        if abs(diff) <= max_ddeg:
            self.claw_cmd_deg = target_deg
        else:
            self.claw_cmd_deg += math.copysign(max_ddeg, diff)

        cmd_rad = math.radians(self.claw_cmd_deg)
        tau_base = max(0.005, grip_force_n * CLAW_LEVER_ARM)
        bias = max(-0.45, min(0.45, p.claw_bias))
        for i, aid in enumerate(self.claw_aids):
            if self.n_fingers == 2:
                mult = (1.0 + bias) if i == 0 else (1.0 - bias)
            else:
                mult = (1.0 + bias) if i == 0 else (1.0 - 0.5 * bias)
            tau_i = max(0.004, tau_base * mult)
            self.model.actuator_forcerange[aid] = [-tau_i, tau_i]
            self.data.ctrl[3 + i] = cmd_rad

        # 檢查爪子是否大致收緊 (或是已緊咬商品停止移動)
        actual_claw_deg = sum(math.degrees(float(self.data.qpos[q])) for q in self.claw_qadrs) / self.n_fingers
        claw_closed_enough = abs(self.claw_cmd_deg - p.claw_close_deg) < 1.0 and (
            abs(actual_claw_deg - p.claw_close_deg) < 3.0 or self.fsm.t > 0.65
        )

        # 抵達回洞目標判斷
        cx, cy = self.spec.carry_xy
        qx_now = float(self.data.qpos[self.qx_adr])
        qy_now = float(self.data.qpos[self.qy_adr])
        at_carry = math.hypot(qx_now - cx, qy_now - cy) < 0.025 and math.hypot(self.rx - cx, self.ry - cy) < 0.012

        pity_ready = p.pity_enabled and (self.metrics.consec_miss >= p.pity_after)
        # 日系橋式/前落/掛環台抬起後原地開爪(或短回位)，台灣檯必帶回洞口
        carry_enabled = self.spec.mode == "chute"

        self.fsm.step(
            dt=dt,
            cable_z=cable_z,
            at_top=at_top,
            at_carry_target=at_carry,
            btn_grab_edge=grab_edge,
            pity_ready=pity_ready,
            claw_closed_enough=claw_closed_enough,
            carry_enabled=carry_enabled,
        )

        # 狀態切換事件派發 (音效 + 3D 橫幅提示)
        if self.fsm.s != self._prev_state:
            if self.fsm.s == State.DESCEND:
                self.events.append("pity" if self.fsm.pity_active else "drop")
                if self.fsm.pity_active:
                    self.set_banner("PITY MODE ACTIVE! MAX GRIP!", kind="pity", duration=3.0)
            elif self.fsm.s == State.GRAB:
                self.events.append("midair" if self.fsm.midair_grab_used else "grab")
            self._prev_state = self.fsm.s
        if self.fsm.stage2_active and not self._prev_stage2:
            self.events.append("stage2")
        self._prev_stage2 = self.fsm.stage2_active

        # 觸頂微震 + 內丟脈衝 (皆一併寫入 jolt_log 確保位元級確定性重播!)
        djz = dswx = dswy = 0.0
        if self.fsm.inward_toss_pending:
            self.fsm.inward_toss_pending = False
            if self.spec.mode == "chute" and p.inward_toss > 0.01:
                # 右手定則: swx > 0 往 +Y (內), swy < 0 往 +X (內), 遠離左前洞口 (-X,-Y)
                kick = p.inward_toss * 1.45
                dswx += kick * 0.75
                dswy -= kick
        if self.fsm.top_jolt_pending:
            self.fsm.top_jolt_pending = False
            jolt = p.top_jolt
            djz += jolt * 0.45
            dswx += self.rng.uniform(-1.0, 1.0) * jolt * 1.6
            dswy += self.rng.uniform(-1.0, 1.0) * jolt * 1.6
            if self.spec.mode == "chute" and p.inward_toss > 0.01:
                dswx += p.inward_toss * 0.65
                dswy -= p.inward_toss * 0.85

        if djz != 0.0 or dswx != 0.0 or dswy != 0.0:
            self.data.qvel[self.jz_dadr] += djz
            self.data.qvel[self.swx_dadr] += dswx
            self.data.qvel[self.swy_dadr] += dswy
            if self.jolt_log is not None and self.ctrl_log is not None:
                self.jolt_log.append((len(self.ctrl_log), djz, dswx, dswy))

        # 鋼索自然轉爪扭力 (下放/回捲時依速度輕柔旋轉 Z 軸, 模擬編織鋼索扭轉)
        if p.claw_spin > 0.01:
            self.data.qfrc_applied[self.yaw_dadr] = 0.022 * p.claw_spin * float(self.data.qvel[self.jz_dadr])
        else:
            self.data.qfrc_applied[self.yaw_dadr] = 0.0

        self.cable_prev = cable_z

        # 追蹤本局最大甩幅
        _, _, sw_mag = self.swing_angles_deg()
        if sw_mag > self.play_max_swing_deg:
            self.play_max_swing_deg = sw_mag

        # --- 執行 MuJoCo 物理步進 ---
        mujoco.mj_step(self.model, self.data)
        self.steps += 1

        if self.ctrl_log is not None and self.fr_log is not None:
            self.ctrl_log.append(self.data.ctrl.copy())
            self.fr_log.append(self.model.actuator_forcerange.copy())

        # --- 結算檢查 ---
        if self.fsm.s == State.DONE:
            newly_won = self.check_new_wins()
            win = len(newly_won) > 0
            for bname in newly_won:
                self.won_bodies.add(bname)
            note_parts = []
            if self.fsm.pity_active:
                note_parts.append("保夾")
            if self.fsm.midair_grab_used:
                note_parts.append("二收")
            if self.fsm.midair_released:
                note_parts.append("放槍")
            note = "+".join(note_parts)
            err = self.metrics.score_try(
                self.closest_prize_xy(),
                win=win,
                max_swing_deg=self.play_max_swing_deg,
                won_names=newly_won,
                note=note,
            )
            cleared = len(self.won_bodies) >= len(self.spec.prize_bodies)
            if win:
                self.events.append("win")
                if cleared:
                    self.set_banner("ALL CLEAR! REFILLING TABLE...", kind="clear", duration=2.2)
                    self._pending_refill_timer = 1.6
                else:
                    self.set_banner(f"GET!! PRIZE WON! (+{len(newly_won)})", kind="win", duration=3.2)
            else:
                self.events.append("miss")
            result = {
                "win": win,
                "won_bodies": newly_won,
                "cleared": cleared,
                "err": err,
                "max_swing_deg": self.play_max_swing_deg,
                "note": note,
                "report": self.metrics.report(),
            }
            self.play_max_swing_deg = 0.0
            self.fsm.reset()
            self._prev_state = State.IDLE
            self._prev_stage2 = False
            self.timer_left = self.timer_limit
            self.timer_running = False
            return result

        return None

    # --- 3D 瞄準輔助線 (viewer.user_scn) ---
    def render_overlay(self, viewer) -> None:
        """在 3D 視窗中繪製爪尖垂直落點輔助雷射與地面光圈 (無碰撞，可開關)."""
        scn = getattr(viewer, "user_scn", None)
        if scn is None:
            return
        if not self.params.aim_assist:
            scn.ngeom = 0
            return

        tip = self.claw_tip_world_pos()
        # 依機台決定投影目標平面高度
        deck_z = 0.245 if self.spec.mode == "chute" else (0.29 if self.machine == "bridge" else 0.315)
        bottom_z = min(tip[2] - 0.01, deck_z)
        if bottom_z >= tip[2] - 0.005:
            scn.ngeom = 0
            return

        # 顏色反映機台狀態 (青=待機, 黃=下爪, 金紅=保夾中)
        pity_ready = self.params.pity_enabled and (
            self.fsm.pity_active or self.metrics.consec_miss >= self.params.pity_after
        )
        if pity_ready:
            rgba_beam = np.array([1.0, 0.35, 0.15, 0.55], dtype=np.float32)
            rgba_ring = np.array([1.0, 0.65, 0.10, 0.78], dtype=np.float32)
        elif self.fsm.s == State.DESCEND:
            rgba_beam = np.array([1.0, 0.88, 0.20, 0.50], dtype=np.float32)
            rgba_ring = np.array([1.0, 0.88, 0.20, 0.72], dtype=np.float32)
        else:
            rgba_beam = np.array([0.20, 0.90, 1.0, 0.38], dtype=np.float32)
            rgba_ring = np.array([0.20, 0.95, 1.0, 0.65], dtype=np.float32)

        idx = 0
        # 1. 垂直瞄準光束
        g0 = scn.geoms[idx]
        mujoco.mjv_initGeom(
            g0,
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            np.zeros(3),
            np.zeros(3),
            np.eye(3).flatten(),
            rgba_beam,
        )
        mujoco.mjv_connector(
            g0,
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            0.0018,
            np.array([tip[0], tip[1], tip[2]], dtype=np.float64),
            np.array([tip[0], tip[1], bottom_z], dtype=np.float64),
        )
        idx += 1

        # 2. 地面落點準心光盤
        g1 = scn.geoms[idx]
        mujoco.mjv_initGeom(
            g1,
            mujoco.mjtGeom.mjGEOM_CYLINDER,
            np.array([0.042, 0.0015, 0.0], dtype=np.float64),
            np.array([tip[0], tip[1], bottom_z + 0.002], dtype=np.float64),
            np.eye(3).flatten(),
            rgba_ring,
        )
        idx += 1
        scn.ngeom = idx

    def snapshot_telemetry(self) -> Dict[str, object]:
        sx, sy, sm = self.swing_angles_deg()
        yaw_deg = float(int(round(math.degrees(float(self.data.qpos[self.yaw_qadr])))) % 360)
        p = self.params
        return {
            "machine": self.machine,
            "machine_label": self.spec.label,
            "state": self.fsm.status_text(),
            "grip_n": self.fsm.active_grip_force(),
            "cable_cm": self.cable_depth() * 100.0,
            "swing_x": sx,
            "swing_y": sy,
            "swing_mag": sm,
            "yaw_deg": yaw_deg,
            "anti_swing_pct": int(round(p.anti_swing * 100)),
            "chute_cord": p.chute_cord,
            "tries": self.metrics.tries,
            "wins": self.metrics.wins,
            "win_rate": 100.0 * self.metrics.win_rate,
            "spent": self.metrics.total_spent,
            "consec_miss": self.metrics.consec_miss,
            "pity_after": p.pity_after,
            "pity_enabled": p.pity_enabled,
            "pity_ready": p.pity_enabled and (self.metrics.consec_miss >= p.pity_after or self.fsm.pity_active),
            "last_event": self.metrics.last_event,
            "replaying": self.replay_data is not None,
            "recording": self.ctrl_log is not None,
            "timer_enabled": self.timer_enabled,
            "timer_left": self.timer_left,
            "timer_running": self.timer_running,
            "banner_text": self.banner_text,
            "banner_kind": self.banner_kind,
            "remaining_prizes": len(self.spec.prize_bodies) - len(self.won_bodies),
            "total_prizes": len(self.spec.prize_bodies),
        }
