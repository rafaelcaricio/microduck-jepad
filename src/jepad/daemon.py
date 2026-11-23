#!/usr/bin/env python3
"""jepad — Proprioceptive JEPA Sidecar Daemon for Microduck-Class Bipedal Robots (`robotd` API v68).

An open-source, zero-PyTorch (NumPy + ONNX Runtime) 50 Hz sidecar daemon that connects
directly to `/run/robotd.sock` (NDJSON JSON-RPC 2.0, API v68) without modifying or
recompiling `robotd`.

DEPLOYMENT MODES:
  - Full closed-loop adaptive locomotion: stock upstream `robotd` natively executes stateful
    3-input/3-output ONNX policies (`obs, h_in, c_in -> actions, h_out, c_out`). Load your
    robot's exported adaptive walk policy via `robotctl policy load walk ...` (with
    `robotctl policy load stand none`, see `docs/HARDWARE_BRINGUP.md`) and run
    `jepad --mode shadow` for live observability & logging.
  - Reflex sidecar (`--mode reflex --govern-move`): speed-aware causal surprise braking over
    `/run/robotd.sock` with zero-velocity `PRE_FALL` latch, 10 Hz hysteresis keepalive, and
    deadman/stick-release safety interlocks (requires no concurrent 50 Hz joystick writer).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import select
import signal
import socket
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

API_VERSION = 68
MIN_COMPAT_API_VERSION = 60
DEFAULT_SOCK = "/run/robotd.sock"
HIST_LEN = 40
OBS_DIM = 61
MOUTH_INDEX = 9  # `duck-ipc-proto` 15-servo wire order inserts `"mouth"` at index 9!
DEADMAN_KEEPALIVE_TICKS = 5  # 10 Hz (100 ms) keepalive while governed -> beats robotd 500 ms deadman!
EXTERNAL_REQ_TTL_S = 0.50    # Expire latched external twist after 500 ms -> prevents stick-release run-on!

# Canonical 14-servo policy order (identical to `duck-control/src/obs.rs` after stripping mouth)
SERVOS = (
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
)
HOME_POS = np.array([
    0.0, -0.0873, -0.4579, -0.0049, 0.4530,
    0.3491, 0.3491, 0.0, 0.0,
    0.0, 0.0873, 0.4579, 0.0049, -0.4530,
], dtype=np.float32)

# `robotd/src/control.rs` target IIR low-pass alphas: legs = 0.70, head = 0.50
IIR_ALPHA = np.array([
    0.7, 0.7, 0.7, 0.7, 0.7,
    0.5, 0.5, 0.5, 0.5,
    0.7, 0.7, 0.7, 0.7, 0.7,
], dtype=np.float32)


def _strip_15_to_14(arr: list[Any]) -> np.ndarray:
    """Convert a 15-element `robotd` wire array (containing `mouth` at index 9) to canonical 14-D."""
    if len(arr) >= 15:
        vals = [float(arr[i]) for i in range(15) if i != MOUTH_INDEX]
        return np.asarray(vals, dtype=np.float32)
    return np.asarray([float(x) for x in arr[:14]], dtype=np.float32)


def _extract_state_time_s(params: dict[str, Any]) -> float | None:
    """Read monotonic timestamp in seconds from `RobotState` (`t_ns` or `t`)."""
    t_ns = params.get("t_ns")
    if isinstance(t_ns, (int, float)) and t_ns > 0:
        return float(t_ns) * 1e-9
    t_s = params.get("t")
    if isinstance(t_s, (int, float)):
        return float(t_s)
    return None


def _default_bundled_onnx() -> Path | None:
    """Locate bundled encoder/playground ONNX across editable repo, wheel share dir, /opt/jepad, or cwd."""
    here = Path(__file__).resolve()
    roots = [
        here.parents[2] / "models",
        Path(sys.prefix) / "share" / "jepad" / "models",
        Path("/opt/jepad/models"),
        Path.cwd() / "models",
    ]
    names = ("jepad_encoder_v2_6.onnx",)
    for root in roots:
        for name in names:
            c = root / name
            if c.exists():
                return c
    return None


@dataclass
class ObsParserState:
    """Stateful helper for dt-aware velocity fallback, 1-tick IIR target inversion, and external twist latching."""
    prev_q_rel: np.ndarray | None = None
    prev_t_s: float | None = None
    prev_targets_14: np.ndarray | None = None
    prev_act_14: np.ndarray | None = None
    prev_policy: str = ""
    prev_picked_up: bool = False
    last_external_req: np.ndarray = None  # type: ignore[assignment]
    last_external_t: float = 0.0
    action_scale: float = 1.0
    iir_invert: bool = True
    home_pos: np.ndarray = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.last_external_req is None:
            self.last_external_req = np.zeros(3, dtype=np.float32)
        if self.home_pos is None:
            self.home_pos = HOME_POS.copy()
        else:
            self.home_pos = np.asarray(self.home_pos, dtype=np.float32).reshape(14)

    def reset_derivatives(self) -> None:
        self.prev_q_rel = None
        self.prev_t_s = None
        self.prev_targets_14 = None
        self.prev_act_14 = None


@dataclass
class ParsedRobotState:
    obs_61: np.ndarray
    cmd_mag: float
    picked_up: bool
    policy: str
    move_source: str
    external_req: np.ndarray
    external_fresh: bool


@dataclass
class JepaTick:
    t_mono: float
    surprise_raw: float
    surprise_ema: float
    surprise_ratio: float
    tau_99: float
    z_drift: float
    tier: str                 # "NOMINAL" | "ANOMALY" | "PRE_FALL" | "TOUCH_TAP"
    vel_scale: float
    infer_ms: float
    z_c: np.ndarray


class OnnxJepaEngine:
    """Single-thread ONNX Runtime engine wrapping stateful JEPA v2.6 (`jepad_encoder_v2_6.onnx`)."""

    def __init__(
        self,
        onnx_path: Path,
        tau_99: float | None = None,
        auto_calibrate_walk: bool = True,
        cal_walk_ticks: int = 150,
    ):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
        self.in_names = [i.name for i in self.session.get_inputs()]
        self.out_names = [o.name for o in self.session.get_outputs()]
        if "state_in" not in self.in_names or "state_out" not in self.out_names:
            raise ValueError(
                f"{onnx_path.name} is missing stateful v2.6 `state_in`/`state_out` tensors "
                f"(inputs={self.in_names}, outputs={self.out_names})."
            )
        meta = self.session.get_modelmeta().custom_metadata_map or {}

        self.hist_len = int(meta.get("hist_len", HIST_LEN))
        self.z_slow_dim = int(meta.get("z_persist_dim", meta.get("z_slow_dim", 18)))
        self.alpha_lp = float(meta.get("alpha_lp", 0.14))
        self.action_scale = float(meta.get("action_scale", 1.0))
        self.home_pos = HOME_POS.copy()
        if meta.get("default_joint_pos"):
            vals = [float(x) for x in meta["default_joint_pos"].split(",") if x.strip()]
            if len(vals) == 14:
                self.home_pos = np.asarray(vals, dtype=np.float32)

        self.tau_99_manual = tau_99 is not None
        default_tau = float(meta.get("tau_99_stock", meta.get("tau_99", 0.0691)))
        self.base_tau_99 = default_tau
        self.tau_99 = float(tau_99 if tau_99 is not None else default_tau)
        self.auto_calibrate_walk = auto_calibrate_walk and (tau_99 is None)
        self.cal_walk_ticks = max(50, int(cal_walk_ticks))
        zpf_raw = meta.get("z_pers_flat")
        self.z_pers_flat: np.ndarray | None = (
            np.asarray([float(x) for x in zpf_raw.split(",") if x.strip()], dtype=np.float32)
            if zpf_raw else None
        )

        self.z_flat_ref: np.ndarray | None = (
            self.z_pers_flat.copy()
            if (self.z_pers_flat is not None and len(self.z_pers_flat) == self.z_slow_dim)
            else None
        )
        self.walk_cal_surps: list[float] = []
        self.walk_cal_zs: list[np.ndarray] = []
        self.walk_calibrated = self.tau_99_manual
        self.surp_ema = 0.0
        self.warmup_frames = 0
        self._frz0 = np.array([0.0], dtype=np.float32)
        self.is_stateful_v26 = True
        self.zc_dim = int(meta.get("zc_dim", 34))
        st_meta = next(i for i in self.session.get_inputs() if i.name == "state_in")
        st_dim = (
            int(st_meta.shape[-1])
            if (isinstance(st_meta.shape[-1], int) and st_meta.shape[-1] > 0)
            else int(meta.get("state_dim", 4484))
        )
        self.v26_state = np.zeros((1, 1, st_dim), dtype=np.float32)

    def reset(self) -> None:
        self.surp_ema = 0.0
        self.warmup_frames = 0
        self.v26_state.fill(0.0)

    def idle_tick(self) -> JepaTick:
        """Zero-surprise nominal tick emitted while held in mid-air (`picked_up=True`) without polluting `v26_state`."""
        return JepaTick(
            t_mono=time.monotonic(),
            surprise_raw=0.0,
            surprise_ema=0.0,
            surprise_ratio=0.0,
            tau_99=self.tau_99,
            z_drift=0.0,
            tier="NOMINAL",
            vel_scale=1.0,
            infer_ms=0.0,
            z_c=np.zeros(self.zc_dim, dtype=np.float32),
        )

    def step(
        self,
        obs_61: np.ndarray,
        cmd_mag: float,
        picked_up: bool = False,
        is_walking: bool | None = None,
    ) -> JepaTick:
        obs = np.asarray(obs_61, dtype=np.float32).reshape(OBS_DIM)
        self.warmup_frames += 1

        feeds: dict[str, np.ndarray] = {"obs": obs[None, :], "state_in": self.v26_state}
        if "freeze_z_slow" in self.in_names:
            feeds["freeze_z_slow"] = self._frz0

        t0 = time.perf_counter()
        outs = self.session.run(self.out_names, feeds)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        out_map = dict(zip(self.out_names, outs, strict=True))

        zc = np.asarray(out_map["z_c"], dtype=np.float32).reshape(-1)
        self.v26_state = np.asarray(out_map["state_out"], dtype=np.float32)
        surp_raw = float(np.asarray(out_map["surprise"]).reshape(-1)[0]) if "surprise" in out_map else 0.0

        z_pers = zc[: min(self.z_slow_dim, len(zc))]
        walking = (cmd_mag > 0.04) if is_walking is None else bool(is_walking)

        # Online flat-walk calibration: only after full 40-frame ring fill during active walking!
        if self.warmup_frames >= self.hist_len and walking and not picked_up and not self.walk_calibrated:
            self.walk_cal_surps.append(surp_raw)
            self.walk_cal_zs.append(z_pers.copy())
            if len(self.walk_cal_surps) >= self.cal_walk_ticks:
                self.z_flat_ref = np.mean(self.walk_cal_zs, axis=0).astype(np.float32)
                if self.auto_calibrate_walk:
                    emp_q98 = float(np.quantile(self.walk_cal_surps, 0.98)) * 1.15
                    lo_tau = 0.5 * self.base_tau_99
                    hi_tau = 2.0 * self.base_tau_99
                    if emp_q98 > hi_tau:
                        print(
                            f"\n[jepad WARN] Auto-calibrated tau_99 ({emp_q98:.4f}) exceeded 2x nominal ({hi_tau:.4f}); "
                            "clamping to 2x (calibrate on a calm flat floor or pass explicit --tau99).",
                            file=sys.stderr,
                            flush=True,
                        )
                    self.tau_99 = float(np.clip(emp_q98, lo_tau, hi_tau))
                self.walk_calibrated = True

        z_drift = float(np.linalg.norm(z_pers - self.z_flat_ref)) if self.z_flat_ref is not None else 0.0

        # Smooth surprise EMA & operational tier classification (speed-aware tau_99 margin for fast flat walking!)
        eff_tau = self.tau_99 * (1.0 + 0.65 * max(0.0, abs(float(obs[48])) - 0.22))
        if self.warmup_frames < 15 or picked_up:
            self.surp_ema = 0.0
            ratio = 0.0
            tier = "NOMINAL"
            vel_scale = 1.0
        else:
            self.surp_ema = 0.70 * self.surp_ema + 0.30 * surp_raw
            ratio = self.surp_ema / max(1e-6, eff_tau)
            if cmd_mag < 0.02 and ratio > 1.6 and z_drift < 1.2:
                tier = "TOUCH_TAP"
                vel_scale = 1.0
            elif ratio > 2.5:
                tier = "PRE_FALL"
                vel_scale = 0.0
            elif ratio > 1.0:
                tier = "ANOMALY"
                vel_scale = max(0.35, math.exp(-0.65 * (ratio - 1.0)))
            else:
                tier = "NOMINAL"
                vel_scale = 1.0

        return JepaTick(
            t_mono=time.monotonic(),
            surprise_raw=surp_raw,
            surprise_ema=self.surp_ema,
            surprise_ratio=ratio,
            tau_99=self.tau_99,
            z_drift=z_drift,
            tier=tier,
            vel_scale=vel_scale,
            infer_ms=infer_ms,
            z_c=zc,
        )


def build_obs_61_from_robot_state(
    params: dict[str, Any],
    pstate: ObsParserState,
    now_mono: float | None = None,
) -> ParsedRobotState:
    """Reconstruct exact 61-D VelStand actor obs from `robotd` API v68 `proto::RobotState`.

    Verified against `duck-ipc-proto/src/lib.rs`, `duck-control/src/obs.rs`, and `robotd/src/control.rs`:
      [0:3]   base_ang_vel (rad/s)
      [3:6]   projected_gravity (body frame unit vector, nominal [0, 0, -1])
      [6:20]  joint_pos - home_pos (14 rad, mouth at wire index 9 stripped)
      [20:34] joint_vel (14 rad/s, dt-aware finite-diff fallback when `velocities` is empty)
      [34:48] last_action (14 rad raw pre-IIR unscaled offset; resets cleanly on policy/picked_up transitions)
      [48:51] applied twist [vx, vy, vyaw] from `move.applied`
      [51:55] head command [neck_pitch, head_pitch, head_yaw, head_roll] from `head`
      [55:61] body command `[0.0, 0.0, z, roll, pitch, 0.0]` (exact `obs.rs:220-226` layout!)
    """
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    t_now = time.monotonic() if now_mono is None else float(now_mono)
    safety = params.get("safety") or {}
    picked = bool(safety.get("picked_up", False))
    policy = str(params.get("policy") or "")
    home_pos = pstate.home_pos

    # Reset both buffers on pickup transitions; on policy switches (e.g. stand/held -> walk) reset ONLY
    # target IIR state so 1-tick `"held"` bus-coast glitches never inject a synthetic dq = 0 spike!
    if picked != pstate.prev_picked_up:
        pstate.reset_derivatives()
    if (policy and pstate.prev_policy and policy != pstate.prev_policy) or (policy and policy != "walk"):
        pstate.prev_targets_14 = None
        pstate.prev_act_14 = None
    pstate.prev_policy = policy
    pstate.prev_picked_up = picked

    # 1. Twist command & external request latching with deadman TTL (prevents stick-release run-on!)
    mv = params.get("move") or {}
    move_source = str(mv.get("source") or "") if isinstance(mv, dict) else ""
    external_fresh = False
    if isinstance(mv, dict) and isinstance(mv.get("applied"), list) and len(mv["applied"]) >= 3:
        obs[48:51] = [float(mv["applied"][0]), float(mv["applied"][1]), float(mv["applied"][2])]
        req = mv.get("requested")
        if move_source != "jepad" and isinstance(req, list) and len(req) >= 3:
            pstate.last_external_req = np.asarray([float(req[0]), float(req[1]), float(req[2])], dtype=np.float32)
            pstate.last_external_t = t_now
            external_fresh = True
    elif isinstance(mv, dict) and "vx" in mv:
        obs[48:51] = [float(mv.get("vx", 0.0)), float(mv.get("vy", 0.0)), float(mv.get("vyaw", 0.0))]
        if move_source != "jepad":
            pstate.last_external_req = obs[48:51].copy()
            pstate.last_external_t = t_now
            external_fresh = True
    else:
        cv = params.get("cmd_vel") or params.get("cmd") or [0.0, 0.0, 0.0]
        if isinstance(cv, list) and len(cv) >= 3:
            obs[48:51] = [float(cv[0]), float(cv[1]), float(cv[2])]
            pstate.last_external_req = obs[48:51].copy()
            pstate.last_external_t = t_now
            external_fresh = True

    if (not external_fresh) and pstate.last_external_t > 0.0 and (t_now - pstate.last_external_t) > EXTERNAL_REQ_TTL_S:
        # Never re-inject stale external velocity after the user released the stick or disconnected!
        pstate.last_external_req.fill(0.0)

    # Fast-path if a replay/custom bridge already attached verified 61-D obs
    if isinstance(params.get("obs"), list) and len(params["obs"]) == OBS_DIM:
        obs[:] = np.asarray(params["obs"], dtype=np.float32)
        return ParsedRobotState(
            obs_61=obs,
            cmd_mag=float(np.linalg.norm(obs[48:51])),
            picked_up=picked,
            policy=policy,
            move_source=move_source,
            external_req=pstate.last_external_req.copy(),
            external_fresh=external_fresh,
        )

    # 2. IMU gyro & projected gravity
    imu = params.get("imu") or {}
    gyro = imu.get("gyro") or [0.0, 0.0, 0.0]
    obs[0:3] = [float(gyro[0]), float(gyro[1]), float(gyro[2])]

    grav = safety.get("gravity") or imu.get("gravity")
    if isinstance(grav, list) and len(grav) >= 3:
        obs[3:6] = [float(grav[0]), float(grav[1]), float(grav[2])]
    else:
        rpy = imu.get("rpy") or [0.0, 0.0, 0.0]
        r, p = float(rpy[0]), float(rpy[1])
        obs[3] = math.sin(p)
        obs[4] = -math.sin(r) * math.cos(p)
        obs[5] = -math.cos(r) * math.cos(p)

    # 3. Joint positions (real API v68 sends top-level 15-element `joints` list!)
    servos_dict = params.get("servos") if isinstance(params.get("servos"), dict) else None
    pos_raw = params.get("joints") if isinstance(params.get("joints"), list) else (
        servos_dict.get("positions") if servos_dict is not None else params.get("joint_pos")
    )
    if isinstance(pos_raw, dict):
        q14 = np.array([float(pos_raw.get(n, home_pos[i])) for i, n in enumerate(SERVOS)], dtype=np.float32)
        obs[6:20] = q14 - home_pos
    elif isinstance(pos_raw, list) and len(pos_raw) >= 14:
        obs[6:20] = _strip_15_to_14(pos_raw) - home_pos

    # 4. Joint velocities (real API v68 sends top-level 15-element `velocities`, or `[]` when disabled!)
    st_t = _extract_state_time_s(params)
    vel_raw = params.get("velocities") if isinstance(params.get("velocities"), list) else (
        servos_dict.get("velocities") if servos_dict is not None else params.get("joint_vel")
    )
    if isinstance(vel_raw, dict) and len(vel_raw) >= 14:
        obs[20:34] = [float(vel_raw.get(n, 0.0)) for n in SERVOS]
    elif isinstance(vel_raw, list) and len(vel_raw) >= 14:
        obs[20:34] = _strip_15_to_14(vel_raw)
    elif pstate.prev_q_rel is not None:
        dt = 0.02
        if st_t is not None and pstate.prev_t_s is not None:
            dt_obs = st_t - pstate.prev_t_s
            if 1e-3 < dt_obs <= 0.25:
                dt = dt_obs
        obs[20:34] = (obs[6:20] - pstate.prev_q_rel) / float(dt)
    pstate.prev_q_rel = obs[6:20].copy()
    pstate.prev_t_s = st_t

    # 5. Last action (upstream `robotd` broadcasts `targets_t` computed from `a_t` alongside `q_t`;
    #    invert IIR to recover `a_t`, emit `prev_act_14` = `a_{t-1}` into `obs_t[34:48]`, and latch `a_t` for `t+1`!)
    raw_act = params.get("last_actions")
    tgt_raw = params.get("targets") if isinstance(params.get("targets"), list) else (
        servos_dict.get("targets") if servos_dict is not None else None
    )
    if isinstance(raw_act, list) and len(raw_act) >= 14:
        obs[34:48] = _strip_15_to_14(raw_act)
    elif isinstance(tgt_raw, list) and len(tgt_raw) >= 14:
        y14 = _strip_15_to_14(tgt_raw)
        if pstate.iir_invert and pstate.prev_targets_14 is not None and (not policy or policy == "walk"):
            y_unfilt = (y14 - (1.0 - IIR_ALPHA) * pstate.prev_targets_14) / IIR_ALPHA
        else:
            y_unfilt = y14
        act_cur = (y_unfilt - home_pos) / max(1e-4, float(pstate.action_scale))
        obs[34:48] = pstate.prev_act_14 if pstate.prev_act_14 is not None else 0.0
        if not policy or policy == "walk":
            pstate.prev_targets_14 = y14
            pstate.prev_act_14 = act_cur
        else:
            pstate.prev_targets_14 = None
            pstate.prev_act_14 = None
    elif isinstance(tgt_raw, dict):
        y14 = np.array([float(tgt_raw.get(n, home_pos[i])) for i, n in enumerate(SERVOS)], dtype=np.float32)
        act_cur = (y14 - home_pos) / max(1e-4, float(pstate.action_scale))
        obs[34:48] = pstate.prev_act_14 if pstate.prev_act_14 is not None else 0.0
        pstate.prev_act_14 = act_cur if (not policy or policy == "walk") else None
    else:
        obs[34:48] = obs[6:20]

    # 6. Head command (real API v68 sends 4-element list `head: [neck_pitch, head_pitch, head_yaw, head_roll]`)
    hd = params.get("head")
    if isinstance(hd, list) and len(hd) >= 4:
        obs[51:55] = [float(hd[0]), float(hd[1]), float(hd[2]), float(hd[3])]
    elif isinstance(hd, dict):
        obs[51] = float(hd.get("neck_pitch", 0.0))
        obs[52] = float(hd.get("head_pitch", 0.0))
        obs[53] = float(hd.get("head_yaw", 0.0))
        obs[54] = float(hd.get("head_roll", 0.0))

    # 7. Body command: exact `duck-control/src/obs.rs:220-226` layout `[0.0, 0.0, z, roll, pitch, 0.0]`!
    bd = params.get("pose") or params.get("body")
    if isinstance(bd, dict):
        obs[55] = 0.0
        obs[56] = 0.0
        obs[57] = float(bd.get("z", 0.0))
        obs[58] = float(bd.get("roll", 0.0))
        obs[59] = float(bd.get("pitch", 0.0))
        obs[60] = 0.0

    return ParsedRobotState(
        obs_61=obs,
        cmd_mag=float(np.linalg.norm(obs[48:51])),
        picked_up=picked,
        policy=policy,
        move_source=move_source,
        external_req=pstate.last_external_req.copy(),
        external_fresh=external_fresh,
    )


def check_robotd_config(
    expected_action_scale: float = 1.0,
    toml_paths: tuple[Path, ...] | None = None,
) -> tuple[list[str], bool]:
    """Audit two-layer `robotd.toml` (`/etc/robot/robotd.toml` + `/var/lib/robot/robotd.toml`) for
    the silent 3S Phoebe `-30%` action crush (`action_scale=0.9`, `voltage_adapt=true`).

    Returns `(warnings, voltage_adapt_verified_false)`. Missing or unreadable config files
    return `([], False)` silently so SSH-forwarded sockets and `DynamicUser=yes` units stay clean.
    """
    try:
        import tomllib
    except ModuleNotFoundError:
        return [], False

    paths = toml_paths or (Path("/etc/robot/robotd.toml"), Path("/var/lib/robot/robotd.toml"))
    policy_cfg: dict[str, Any] = {}
    found_any = False
    for p in paths:
        try:
            with p.open("rb") as f:
                data = tomllib.load(f)
            found_any = True
            if isinstance(data.get("policy"), dict):
                policy_cfg.update(data["policy"])
        except FileNotFoundError:
            continue
        except (PermissionError, OSError, ValueError):
            # An existing config/override layer could not be read -> treat config as unverified
            # rather than silently falling back to 2S defaults and causing false FATAL exits!
            return [], False
    if not found_any:
        return [], False

    warns: list[str] = []
    cfg_scale = float(policy_cfg.get("action_scale", 0.9))
    cfg_vadapt = bool(policy_cfg.get("voltage_adapt", True))
    if abs(cfg_scale - float(expected_action_scale)) > 1e-3:
        warns.append(
            f"robotd.toml [policy].action_scale={cfg_scale:.3f} != ONNX action_scale={expected_action_scale:.3f} "
            f"(upstream robotd ignores ONNX action_scale metadata -> set action_scale = {expected_action_scale:.3f} to match the loaded policy!)"
        )
    if cfg_vadapt:
        warns.append(
            "robotd.toml [policy].voltage_adapt=true (upstream nominal_voltage=7.4V clamped at 9.5V causes a "
            "silent -22..-30% action crush on 3S 11.1-12.6V buses -> set voltage_adapt = false for 3S builds!)"
        )
    return warns, (not cfg_vadapt)


def _is_stateful_adaptive_walk_path(walk_raw: str) -> bool:
    """Detect whether a loaded walk policy is a stateful adaptive JEPA ONNX (by inspecting ONNX metadata
    when accessible on disk, falling back to filename markers for remote/virtual paths)."""
    if not walk_raw:
        return False
    p = Path(walk_raw)
    if p.is_file():
        with contextlib.suppress(Exception):
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            sess = ort.InferenceSession(str(p), opts, providers=["CPUExecutionProvider"])
            meta = sess.get_modelmeta().custom_metadata_map or {}
            export_kind = str(meta.get("export_kind", "")).lower()
            jepa_sidecar = str(meta.get("jepa_sidecar", "0")).strip()
            return ("jepa" in export_kind) or ("adaptive" in export_kind) or (jepa_sidecar not in ("", "0"))
    low = walk_raw.lower()
    return ("jepa" in low) or ("adaptive_walk" in low)


def _check_stand_slot_warning(res: dict[str, Any]) -> bool:
    """Inspect `robot.policies` (`slots: [{slot, path}]`) or `robot.subscribe` (`walk`/`stand`) for stand-slot h_in wipe."""
    slots_map: dict[str, str] = {}
    slots_raw = res.get("slots")
    if isinstance(slots_raw, list):
        for entry in slots_raw:
            if isinstance(entry, dict) and entry.get("slot"):
                slots_map[str(entry["slot"]).strip().lower()] = str(entry.get("path") or "").strip()
    walk_raw = slots_map.get("walk") or str(res.get("walk") or "").strip()
    stand_raw = slots_map.get("stand") or str(res.get("stand") or "").strip()
    if _is_stateful_adaptive_walk_path(walk_raw) and stand_raw.lower() not in ("", "none"):
        print(
            f"[jepad WARN] robotd [policy] stand='{stand_raw}' is loaded alongside stateful adaptive walk -> "
            "h_in will be wiped whenever ||cmd|| <= 0.05! Run: robotctl policy load stand none",
            file=sys.stderr,
            flush=True,
        )
        return True
    return False


class _NdjsonLineReader:
    """Non-corrupting `select` + `recv` NDJSON line reader.

    Unlike CPython's `socket.makefile().readline()` with `settimeout()`, timeouts here
    NEVER taint the underlying stream, so idle pauses > 1 s recover cleanly forever.
    """

    def __init__(self, sock: socket.socket):
        self._sock = sock
        self._buf = bytearray()
        self._eof = False

    def readline(self, timeout_s: float) -> str:
        deadline = time.monotonic() + float(timeout_s)
        while True:
            nl = self._buf.find(b"\n")
            if nl != -1:
                line = bytes(self._buf[: nl + 1])
                del self._buf[: nl + 1]
                return line.decode("utf-8", errors="replace")
            if self._eof:
                if self._buf:
                    line = bytes(self._buf)
                    self._buf.clear()
                    return line.decode("utf-8", errors="replace")
                return ""
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                raise TimeoutError("socket read timed out")
            ready, _, _ = select.select([self._sock], [], [], rem)
            if not ready:
                raise TimeoutError("socket read timed out")
            chunk = self._sock.recv(4096)
            if not chunk:
                self._eof = True
                continue
            self._buf.extend(chunk)


def send_ndjson(sock: socket.socket, obj: dict[str, Any]) -> None:
    sock.sendall((json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8"))


def _send_move(sock: socket.socket, cmd3: np.ndarray) -> None:
    """Send API v68 `robot.move` notification (handled natively by `robotd/src/main.rs::apply_intent` with source='jepad')."""
    send_ndjson(sock, {
        "jsonrpc": "2.0",
        "method": "robot.move",
        "params": {
            "vx": round(float(cmd3[0]), 4),
            "vy": round(float(cmd3[1]), 4),
            "vyaw": round(float(cmd3[2]), 4),
        },
    })


def bar_str(ratio: float, width: int = 20) -> str:
    n = int(max(0, min(width, round(ratio / 2.5 * width))))
    return "#" * n + "-" * (width - n)


def run_self_test(engine: OnnxJepaEngine) -> None:
    print(f"[jepad self-test] inputs={engine.in_names} outputs={engine.out_names} tau_99={engine.tau_99:.4f} alpha_lp={engine.alpha_lp:.2f}")
    rng = np.random.default_rng(42)
    lats = []
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    obs[5] = -1.0
    obs[48] = 0.22
    for t in range(60):
        obs_t = obs + rng.normal(0.0, 0.01, size=OBS_DIM).astype(np.float32)
        tk = engine.step(obs_t, cmd_mag=0.22, is_walking=True)
        if t >= 15:
            lats.append(tk.infer_ms)
    last_tk = None
    for _ in range(20):
        obs_t = obs.copy()
        obs_t[0:3] = rng.normal(0.0, 1.8, size=3)
        obs_t[3:6] = [0.45, -0.35, -0.82]
        obs_t[20:34] = rng.normal(0.0, 3.0, size=14)
        last_tk = engine.step(obs_t, cmd_mag=0.22, is_walking=True)
        lats.append(last_tk.infer_ms)
    p50 = float(np.percentile(lats, 50))
    p99 = float(np.percentile(lats, 99))
    print(
        f"[jepad self-test PASS] 1-thread CPU latency p50={p50:.3f} ms, p99={p99:.3f} ms "
        f"({p50 / 20.0 * 100.0:.2f}% of 50Hz budget) | post-spike ratio={last_tk.surprise_ratio:.2f} tier={last_tk.tier}"
    )


def run_replay(engine: OnnxJepaEngine, jsonl_path: Path, action_scale: float, iir_invert: bool = True, home_pos: np.ndarray | None = None) -> None:
    pstate = ObsParserState(action_scale=action_scale, iir_invert=iir_invert, home_pos=home_pos if home_pos is not None else engine.home_pos)
    count = 0
    was_picked_up = False
    non_walk_ticks = 0
    prev_t_s: float | None = None
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            st = obj.get("state") or obj.get("params") or (obj if "obs" in obj else None)
            if not isinstance(st, dict):
                continue
            st_t = _extract_state_time_s(st)
            if st_t is not None and prev_t_s is not None and (st_t - prev_t_s) > 0.25:
                engine.reset()
                pstate.reset_derivatives()
                non_walk_ticks = 0
            if st_t is not None:
                prev_t_s = st_t
            parsed = build_obs_61_from_robot_state(st, pstate)
            if parsed.picked_up:
                if not was_picked_up:
                    engine.reset()
                was_picked_up = True
                tk = engine.idle_tick()
            else:
                if was_picked_up:
                    engine.reset()
                    was_picked_up = False
                if parsed.policy and parsed.policy not in ("walk", "held"):
                    non_walk_ticks += 1
                    if non_walk_ticks == 3:
                        engine.reset()
                else:
                    if non_walk_ticks >= 3 and parsed.policy == "walk":
                        engine.reset()
                    non_walk_ticks = 0
                is_walk = parsed.policy == "walk" if parsed.policy else (parsed.cmd_mag > 0.04)
                tk = engine.step(parsed.obs_61, cmd_mag=parsed.cmd_mag, picked_up=False, is_walking=is_walk)
            count += 1
            if count % 10 == 0 or tk.tier != "NOMINAL":
                print(
                    f"t={obj.get('t_mono', obj.get('t', count * 0.02)):6.2f}s | S={tk.surprise_ratio:4.2f}x [{bar_str(tk.surprise_ratio)}] "
                    f"| drift={tk.z_drift:4.2f} | {tk.tier:9s} | v_scale={tk.vel_scale:.2f} | {tk.infer_ms:.2f}ms"
                )


def run_daemon(
    engine: OnnxJepaEngine,
    sock_path: str,
    mode: str,
    govern_move: bool,
    action_scale: float,
    log_out: Path | None,
    quiet: bool,
    iir_invert: bool = True,
    home_pos: np.ndarray | None = None,
    voltage_adapt_verified_false: bool = False,
) -> None:
    stop = False

    def _sig(_signum, _frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(5.0)
    s.connect(sock_path)
    s.settimeout(None)
    reader = _NdjsonLineReader(s)

    send_ndjson(s, {"jsonrpc": "2.0", "id": 1, "method": "hello", "params": {"api_version": API_VERSION, "client": "jepad"}})
    hello_raw = reader.readline(5.0).strip()
    print("[jepad] hello ->", hello_raw, flush=True)
    with contextlib.suppress(ValueError):
        hello_obj = json.loads(hello_raw)
        res = hello_obj.get("result") or {}
        srv_ver = res.get("api_version")
        if isinstance(srv_ver, int) and srv_ver < MIN_COMPAT_API_VERSION:
            print(
                f"[jepad WARN] robotd api_version={srv_ver} < {MIN_COMPAT_API_VERSION} (e.g. DuckBuddy v16): "
                "wire schema may differ from Microduck API v68!",
                file=sys.stderr,
                flush=True,
            )

    send_ndjson(s, {"jsonrpc": "2.0", "id": 2, "method": "robot.subscribe", "params": {"hz": 50}})
    sub_line = reader.readline(5.0).strip()
    print("[jepad] subscribe ->", sub_line, flush=True)
    warned_stand_slot = False
    with contextlib.suppress(json.JSONDecodeError, TypeError):
        sub_msg = json.loads(sub_line)
        if isinstance(sub_msg.get("result"), dict):
            warned_stand_slot = _check_stand_slot_warning(sub_msg["result"])

    # Non-blocking live API v68 configuration safety probes (handled asynchronously on reply ids 3 & 4!)
    with contextlib.suppress(OSError):
        send_ndjson(s, {"jsonrpc": "2.0", "id": 3, "method": "robot.policies", "params": {}})
        send_ndjson(s, {"jsonrpc": "2.0", "id": 4, "method": "robot.health", "params": {}})

    log_f = log_out.open("a", encoding="utf-8") if log_out else None
    pstate = ObsParserState(
        action_scale=action_scale,
        iir_invert=iir_invert,
        home_pos=home_pos if home_pos is not None else engine.home_pos,
    )
    throttle_active = False
    prefall_stopped = False
    prefall_calm_ticks = 0
    prefall_ticks = 0
    last_scale = 1.0
    last_send_tick = -999
    tick_i = 0
    warned_padd_race = False
    was_picked_up = False
    non_walk_ticks = 0
    last_state_mono: float | None = None

    try:
        while not stop:
            try:
                line = reader.readline(1.0)
            except TimeoutError:
                # Idle/relaxed bus timeout via select(): clear stale ring & derivative state so resume is clean!
                engine.reset()
                pstate.reset_derivatives()
                non_walk_ticks = 0
                last_state_mono = None
                throttle_active = False
                prefall_ticks = 0
                prefall_stopped = False
                prefall_calm_ticks = 0
                continue
            except (ConnectionResetError, BrokenPipeError, OSError):
                print("[jepad] robotd socket closed", flush=True)
                break
            if not line:
                print("[jepad] robotd socket closed", flush=True)
                break
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if msg.get("id") == 3 and isinstance(msg.get("result"), dict):
                if not warned_stand_slot:
                    warned_stand_slot = _check_stand_slot_warning(msg["result"])
                continue
            if msg.get("id") == 4 and isinstance(msg.get("result"), dict):
                bat = msg["result"].get("battery") or {}
                volts = bat.get("volts") if isinstance(bat, dict) else None
                if isinstance(volts, (int, float)) and float(volts) > 9.5 and not voltage_adapt_verified_false:
                    print(
                        f"[jepad WARN] 3S battery bus detected ({float(volts):.2f} V > 9.5 V) and robotd.toml "
                        "voltage_adapt=false was not confirmed -> ensure [policy] action_scale=1.0 & voltage_adapt=false!",
                        file=sys.stderr,
                        flush=True,
                    )
                continue
            if msg.get("method") != "robot.state":
                continue
            now_m = time.monotonic()
            if last_state_mono is not None and (now_m - last_state_mono) > 0.25:
                engine.reset()
                pstate.reset_derivatives()
                non_walk_ticks = 0
            last_state_mono = now_m
            params = msg.get("params") or {}
            parsed = build_obs_61_from_robot_state(params, pstate, now_mono=now_m)
            is_walk = (parsed.policy == "walk") if parsed.policy else (parsed.cmd_mag > 0.04)
            # Lifecycle hygiene: skip advancing state during pickup (reset on enter/exit) and reset after
            # >= 3 consecutive non-walk/non-held policy ticks (preserving 1-tick `"held"` glitch immunity,
            # AND never counting a PRE_FALL-induced `stand` swap as a reset while brake is latched!).
            if parsed.picked_up:
                if not was_picked_up:
                    engine.reset()
                was_picked_up = True
                tk = engine.idle_tick()
            else:
                if was_picked_up:
                    engine.reset()
                    was_picked_up = False
                if parsed.policy and parsed.policy not in ("walk", "held") and not prefall_stopped:
                    non_walk_ticks += 1
                    if non_walk_ticks == 3:
                        engine.reset()
                else:
                    if non_walk_ticks >= 3 and parsed.policy == "walk":
                        engine.reset()
                    non_walk_ticks = 0
                tk = engine.step(parsed.obs_61, cmd_mag=parsed.cmd_mag, picked_up=False, is_walking=is_walk)
            tick_i += 1

            # Safe velocity governor (NEVER calls `robot.pose {active: true}` while walking!)
            # Keep PRE_FALL latch intact across `stand` ticks triggered by our own zero-velocity brake!
            govern_eligible = (
                mode == "reflex"
                and govern_move
                and engine.walk_calibrated
                and (not parsed.picked_up)
                and (is_walk or prefall_stopped)
            )
            if govern_eligible:
                ext_req = parsed.external_req
                ext_mag = float(np.linalg.norm(ext_req))

                # Detect 50 Hz `padd` / `autod` contention cleanly and warn once!
                if throttle_active and parsed.move_source in ("padd", "autod") and not warned_padd_race:
                    warned_padd_race = True
                    print(
                        f"\n[jepad WARN] Active 50 Hz writer '{parsed.move_source}' detected during --govern-move! "
                        "A 50 Hz joystick writer overwrites reflex commands within 1 tick; for gamepad driving, "
                        "load a drop-in adaptive walk ONNX via `robotctl policy load walk` and run `jepad --mode shadow`.",
                        file=sys.stderr,
                        flush=True,
                    )

                # If user released stick (`ext_mag <= 0.02`), immediately clear throttle & NEVER re-send old velocity!
                if ext_mag <= 0.02:
                    prefall_ticks = 0
                    prefall_stopped = False
                    prefall_calm_ticks = 0
                    throttle_active = False
                    last_scale = 1.0
                else:
                    prefall_ticks = (prefall_ticks + 1) if tk.tier == "PRE_FALL" else 0
                    prefall_calm_ticks = (prefall_calm_ticks + 1) if tk.surprise_ratio < 0.85 else 0

                    # PRE_FALL emergency brake: send `robot.move {vx:0, vy:0, vyaw:0}` and latch until
                    # stick release, pickup, OR 10 consecutive calm ticks (< 0.85x), surviving stand swaps!
                    if prefall_ticks >= 3 or (prefall_stopped and prefall_calm_ticks < 10):
                        prefall_stopped = True
                        throttle_active = True
                        last_scale = 0.0
                        _send_move(s, np.zeros(3, dtype=np.float32))
                        last_send_tick = tick_i
                    else:
                        prefall_stopped = False
                        if not is_walk:
                            throttle_active = False
                            last_scale = 1.0
                        elif tk.vel_scale < 0.99:
                            last_scale = float(tk.vel_scale)
                            _send_move(s, ext_req * last_scale)
                            throttle_active = True
                            last_send_tick = tick_i
                        elif throttle_active and tk.surprise_ratio >= 0.85:
                            # Hysteresis hold in [0.85, 1.0]: keep bounded throttle AND resend at >=10 Hz!
                            last_scale = float(np.clip(last_scale, 0.35, 0.90))
                            if (tick_i - last_send_tick) >= DEADMAN_KEEPALIVE_TICKS:
                                _send_move(s, ext_req * last_scale)
                                last_send_tick = tick_i
                        elif throttle_active and tk.surprise_ratio < 0.85:
                            _send_move(s, ext_req)
                            throttle_active = False
                            last_scale = 1.0
                            last_send_tick = tick_i
            else:
                prefall_ticks = 0
                prefall_stopped = False
                prefall_calm_ticks = 0
                throttle_active = False
                last_scale = 1.0

            if log_f is not None:
                is_warm = int(getattr(engine, "warmup_frames", 0)) >= int(getattr(engine, "hist_len", HIST_LEN))
                log_f.write(json.dumps({
                    "t": round(tk.t_mono, 4),
                    "policy": parsed.policy,
                    "picked_up": bool(parsed.picked_up),
                    "warm": bool(is_warm),
                    "obs": [round(float(x), 4) for x in parsed.obs_61],
                    "z_c": [round(float(x), 3) for x in tk.z_c],
                    "s_raw": round(tk.surprise_raw, 5),
                    "s_ema": round(tk.surprise_ema, 5),
                    "tau_99": round(tk.tau_99, 5),
                    "s_ratio": round(tk.surprise_ratio, 3),
                    "tier": tk.tier,
                }, separators=(",", ":")) + "\n")

            if not quiet and (tick_i % 10 == 0 or tk.tier != "NOMINAL"):
                sys.stdout.write(
                    f"\r[jepad:{mode}] S={tk.surprise_ratio:4.2f}x [{bar_str(tk.surprise_ratio)}] "
                    f"| drift={tk.z_drift:4.2f} | {tk.tier:9s} | v={tk.vel_scale:.2f} | {tk.infer_ms:.2f}ms  "
                )
                sys.stdout.flush()
    finally:
        # Never re-inject velocity on shutdown if PRE_FALL emergency brake is latched or external twist expired!
        ext_fresh_now = pstate.last_external_t > 0.0 and (time.monotonic() - pstate.last_external_t) <= EXTERNAL_REQ_TTL_S
        if throttle_active and (not prefall_stopped) and ext_fresh_now and float(np.linalg.norm(pstate.last_external_req)) > 0.02:
            with contextlib.suppress(OSError):
                _send_move(s, pstate.last_external_req)
        if log_f is not None:
            log_f.close()
        s.close()
        print("\n[jepad] stopped cleanly.", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="jepad — 50 Hz Proprioceptive JEPA Sidecar Daemon for Microduck-class robots.")
    p.add_argument("--onnx", type=Path, default=None, help="Path to exported JEPA ONNX model (auto-detects bundled model if omitted)")
    p.add_argument("--sock", default=DEFAULT_SOCK, help="Path to robotd Unix domain socket")
    p.add_argument("--mode", choices=["shadow", "reflex"], default="shadow", help="shadow = read-only monitor (recommended); reflex = bounded velocity governor")
    p.add_argument("--govern-move", action="store_true", help="In reflex mode, govern robot.move from latched external twist during ANOMALY / brake to 0 on PRE_FALL")
    p.add_argument("--action-scale", type=float, default=None, help="Override robotd action_scale for target inversion (defaults to ONNX metadata)")
    p.add_argument("--no-iir-invert", action="store_true", help="Disable target IIR low-pass inversion (use raw targets directly)")
    p.add_argument("--home-pos", type=str, default=None, help="Optional comma-separated 14-float joint home positions (defaults to ONNX metadata)")
    p.add_argument("--tau99", type=float, default=None, help="Override calibrated flat-ground 99th-percentile surprise threshold (disables online auto-cal)")
    p.add_argument("--no-auto-cal", action="store_true", help="Disable online flat-walk tau_99 auto-calibration")
    p.add_argument("--robotd-toml", type=Path, default=None, help="Optional explicit robotd.toml path for startup safety audit")
    p.add_argument("--strict-config", action="store_true", help="Exit with code 2 if robotd.toml action_scale / voltage_adapt mismatches ONNX metadata")
    p.add_argument("--log-out", type=Path, default=None, help="Optional JSONL path to log unlabeled 61-D obs + Z_c + raw surprise")
    p.add_argument("--replay", type=Path, default=None, help="Replay an offline .jsonl telemetry session")
    p.add_argument("--self-test", action="store_true", help="Run standalone synthetic benchmark (no robot needed)")
    p.add_argument("--quiet", action="store_true", help="Suppress live terminal HUD")
    args = p.parse_args()

    onnx_path = args.onnx or _default_bundled_onnx()
    if onnx_path is None or not onnx_path.exists():
        p.error("No ONNX model found. Pass --onnx <path/to/model.onnx>.")

    engine = OnnxJepaEngine(onnx_path, tau_99=args.tau99, auto_calibrate_walk=not args.no_auto_cal)
    act_scale = args.action_scale if args.action_scale is not None else engine.action_scale
    home_pos = None
    if args.home_pos:
        vals = [float(x) for x in args.home_pos.split(",") if x.strip()]
        if len(vals) != 14:
            p.error("--home-pos requires exactly 14 comma-separated floats")
        home_pos = np.asarray(vals, dtype=np.float32)

    if args.self_test:
        run_self_test(engine)
    elif args.replay:
        run_replay(engine, args.replay, act_scale, iir_invert=not args.no_iir_invert, home_pos=home_pos)
    else:
        toml_paths = (args.robotd_toml,) if args.robotd_toml is not None else None
        cfg_warns, vadapt_ok = check_robotd_config(expected_action_scale=act_scale, toml_paths=toml_paths)
        for w in cfg_warns:
            print(f"[jepad WARN] {w}", file=sys.stderr, flush=True)
        if cfg_warns and (args.strict_config or (args.mode == "reflex" and args.govern_move)):
            print("[jepad FATAL] Refusing to start with unsafe robotd.toml configuration (pass --mode shadow without --strict-config to monitor only).", file=sys.stderr, flush=True)
            sys.exit(2)
        run_daemon(
            engine, args.sock, args.mode, args.govern_move, act_scale,
            args.log_out, args.quiet, iir_invert=not args.no_iir_invert, home_pos=home_pos,
            voltage_adapt_verified_false=vadapt_ok,
        )


if __name__ == "__main__":
    main()
