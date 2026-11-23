"""Test suite for `jepad` v0.2.6 — robotd API v68 protocol, hardware safety interlocks, calibrate & ONNX gates."""
from __future__ import annotations

import json
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from jepad import calibrate
from jepad import daemon as jepad


def _ins_mouth(v14: np.ndarray, mouth_val: float) -> list[float]:
    return [float(x) for x in v14[:9]] + [mouth_val] + [float(x) for x in v14[9:]]


def test_v68_robot_state_reconstruction_and_dt_fallback() -> None:
    rng = np.random.default_rng(7)
    action_scale = 0.9
    pstate = jepad.ObsParserState(action_scale=action_scale, iir_invert=True)

    q0_14 = jepad.HOME_POS + rng.uniform(-0.15, 0.15, size=14).astype(np.float32)
    dq0_14 = rng.uniform(-0.8, 0.8, size=14).astype(np.float32)
    a0_raw = rng.uniform(-0.2, 0.2, size=14).astype(np.float32)
    y0_14 = jepad.HOME_POS + a0_raw * action_scale

    pkt0 = {
        "t": 1.00,
        "policy": "walk",
        "imu": {"gyro": [0.12, -0.05, 0.31], "gravity": [0.02, -0.04, -0.999]},
        "safety": {"picked_up": False},
        "joints": _ins_mouth(q0_14, 0.999),
        "velocities": _ins_mouth(dq0_14, -7.77),
        "targets": _ins_mouth(y0_14, 0.888),
        "move": {"requested": [0.22, 0.01, -0.15], "applied": [0.20, 0.00, -0.12], "source": "padd"},
        "head": [0.10, -0.08, 0.25, 0.03],
        "pose": {"z": -0.015, "roll": 0.04, "pitch": -0.06, "active": True},
    }
    res0 = jepad.build_obs_61_from_robot_state(pkt0, pstate, now_mono=10.0)
    obs0 = res0.obs_61

    assert np.allclose(obs0[0:3], [0.12, -0.05, 0.31], atol=1e-5)
    assert np.allclose(obs0[3:6], [0.02, -0.04, -0.999], atol=1e-5)
    assert np.allclose(obs0[6:20], q0_14 - jepad.HOME_POS, atol=1e-5)
    assert np.allclose(obs0[20:34], dq0_14, atol=1e-5)
    # Upstream robotd pairs q_t with targets_t (from a_t), so tick 0 obs[34:48] is zeros (a_{-1}) and a0_raw latches for tick 1!
    assert np.allclose(obs0[34:48], 0.0, atol=1e-6)
    assert np.allclose(obs0[48:51], [0.20, 0.00, -0.12], atol=1e-5)
    assert np.allclose(obs0[51:55], [0.10, -0.08, 0.25, 0.03], atol=1e-5)
    assert np.allclose(obs0[55:61], [0.0, 0.0, -0.015, 0.04, -0.06, 0.0], atol=1e-5)
    assert np.allclose(res0.external_req, [0.22, 0.01, -0.15], atol=1e-5)

    # Lagged frame (dt = 0.04 s = 40 ms) with `velocities: []`: must divide by ACTUAL dt = 0.04, NOT 0.02!
    dt_lag = 0.04
    q1_14 = q0_14 + dq0_14 * dt_lag
    a1_raw = rng.uniform(-0.2, 0.2, size=14).astype(np.float32)
    y1_filt = jepad.IIR_ALPHA * (jepad.HOME_POS + a1_raw * action_scale) + (1.0 - jepad.IIR_ALPHA) * y0_14

    pkt1 = {
        "t": 1.00 + dt_lag,
        "policy": "walk",
        "imu": {"gyro": [0.10, -0.02, 0.28], "gravity": [0.01, -0.03, -0.999]},
        "safety": {"picked_up": False},
        "joints": _ins_mouth(q1_14, -0.555),
        "velocities": [],
        "targets": _ins_mouth(y1_filt, 0.444),
        "move": {"requested": [0.08, 0.0, -0.05], "applied": [0.08, 0.0, -0.05], "source": "jepad"},
        "head": [0.10, -0.08, 0.25, 0.03],
    }
    res1 = jepad.build_obs_61_from_robot_state(pkt1, pstate, now_mono=10.04)
    assert np.allclose(res1.obs_61[20:34], dq0_14, atol=1e-4)
    assert np.allclose(res1.obs_61[34:48], a0_raw, atol=1e-5)
    assert np.allclose(res1.external_req, [0.22, 0.01, -0.15], atol=1e-5)

    # Tick 2 must emit IIR-inverted a1_raw into obs_2[34:48]!
    q2_walk = q1_14 + dq0_14 * 0.02
    a2_raw = rng.uniform(-0.2, 0.2, size=14).astype(np.float32)
    y2_filt = jepad.IIR_ALPHA * (jepad.HOME_POS + a2_raw * action_scale) + (1.0 - jepad.IIR_ALPHA) * y1_filt
    pkt2 = dict(pkt1, t=1.06, joints=_ins_mouth(q2_walk, 0.0), targets=_ins_mouth(y2_filt, 0.0))
    res2 = jepad.build_obs_61_from_robot_state(pkt2, pstate, now_mono=10.06)
    assert np.allclose(res2.obs_61[34:48], a1_raw, atol=1e-5)

    # 1-tick `"held"` bus-coast glitch must reset prev_targets_14 & prev_act_14 WITHOUT zeroing prev_q_rel (no dq=0 spike)!
    q3_14 = q2_walk + dq0_14 * 0.02
    pkt_held = dict(pkt1, t=1.08, policy="held", joints=_ins_mouth(q3_14, 0.0), velocities=[], targets=_ins_mouth(jepad.HOME_POS, 0.0))
    res_held = jepad.build_obs_61_from_robot_state(pkt_held, pstate, now_mono=10.08)
    assert pstate.prev_targets_14 is None and pstate.prev_act_14 is None
    assert pstate.prev_q_rel is not None
    assert np.allclose(res_held.obs_61[20:34], dq0_14, atol=1e-4)

    # External request TTL expiry (> 0.50 s without non-jepad update) must clear stale external_req!
    pkt_stale = dict(pkt1, t=1.70, policy="walk")
    res_stale = jepad.build_obs_61_from_robot_state(pkt_stale, pstate, now_mono=10.70)
    assert np.allclose(res_stale.external_req, [0.0, 0.0, 0.0], atol=1e-6)


def test_calibrate_exact_sraw_roundtrip() -> None:
    rng = np.random.default_rng(12)
    true_raws = (0.20 + 0.15 * rng.random(200)).astype(np.float32)
    expected_tau = float(np.quantile(true_raws[40:], 0.98)) * 1.15
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "flat.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for t in range(200):
                # Deliberately mutate tau_99 mid-run at tick 90 (simulating auto_calibrate_walk!)
                tau_cur = 0.5344 if t < 90 else 0.3910
                obs = rng.normal(0.0, 0.05, size=61).astype(np.float32)
                obs[3:6] = [0.0, 0.0, -1.0]
                obs[48] = 0.22
                obs[55:61] = 0.0
                f.write(json.dumps({
                    "t": t * 0.02,
                    "policy": "walk",
                    "obs": obs.tolist(),
                    "z_c": rng.normal(0.0, 0.5, size=24).tolist(),
                    "s_raw": float(true_raws[t]),
                    "s_ema": float(true_raws[t]),
                    "tau_99": tau_cur,
                    "s_ratio": float(true_raws[t] / tau_cur),
                }) + "\n")
        log = calibrate.load_log(p)
        assert log.obs.shape == (200, 61) and log.s_raw is not None
        warns = calibrate.audit_channels(log.obs, "synthetic_flat")
        assert not warns
        cal = calibrate.compute_calibration(log)
        assert abs(float(cal["rec_tau99"]) - expected_tau) < 1e-4, f"Expected {expected_tau}, got {cal['rec_tau99']}"


class _FakeEngine:
    """Deterministic fake engine to test Unix-socket daemon reflex protocol & safety interlocks."""

    def __init__(self, ratios: list[float]):
        self.ratios = list(ratios)
        self.idx = 0
        self.walk_calibrated = True
        self.action_scale = 1.0
        self.home_pos = jepad.HOME_POS.copy()
        self.zc_dim = 34
        self.reset_count = 0
        self.step_count = 0

    def reset(self) -> None:
        self.reset_count += 1

    def idle_tick(self) -> jepad.JepaTick:
        return jepad.JepaTick(
            t_mono=time.monotonic(), surprise_raw=0.0, surprise_ema=0.0, surprise_ratio=0.0,
            tau_99=0.5, z_drift=0.0, tier="NOMINAL", vel_scale=1.0, infer_ms=0.0,
            z_c=np.zeros(self.zc_dim, dtype=np.float32),
        )

    def step(self, obs_61: np.ndarray, cmd_mag: float, picked_up: bool = False, is_walking: bool | None = None) -> jepad.JepaTick:
        assert obs_61.shape == (61,), f"Expected 61-D obs, got {obs_61.shape}"
        assert cmd_mag >= 0.0 and not picked_up and is_walking in (None, True, False)
        self.step_count += 1
        r = self.ratios[min(self.idx, len(self.ratios) - 1)]
        self.idx += 1
        tier = "PRE_FALL" if r > 2.5 else ("ANOMALY" if r > 1.0 else "NOMINAL")
        vsc = 0.0 if r > 2.5 else (max(0.35, float(np.exp(-0.65 * (r - 1.0)))) if r > 1.0 else 1.0)
        return jepad.JepaTick(
            t_mono=time.monotonic(),
            surprise_raw=r * 0.5,
            surprise_ema=r * 0.5,
            surprise_ratio=r,
            tau_99=0.5,
            z_drift=0.2,
            tier=tier,
            vel_scale=vsc,
            infer_ms=0.1,
            z_c=np.zeros(self.zc_dim, dtype=np.float32),
        )


def test_mock_robotd_socket_prefall_deadman_and_stick_release() -> None:
    """End-to-end Unix socket test verifying:
      1) PRE_FALL sends `robot.move {vx:0, vy:0, vyaw:0}` (NEVER id-less `robot.stop`!).
      2) Hysteresis band `[0.85, 1.0]` sends >=10 Hz keepalive `robot.move` so 500 ms deadman never fires!
      3) User releasing stick (`requested=[0,0,0]`, `source='padd'`) immediately releases throttle with zero run-on!
    """
    # Timeline (31 ticks):
    #   0..2: PRE_FALL (3.0) -> latches zero robot.move at tick 2
    #   3..4: elevated (1.5 -> 0.92) -> stays latched at 0.0!
    #   5..14: 10 consecutive calm ticks (< 0.85 -> 0.50) -> releases cleanly at tick 14!
    #   15..16: ANOMALY (1.40) -> throttles
    #   17..25: stays in [0.85, 1.0] hysteresis band (0.92) for 9 ticks -> must send keepalive!
    #   26..30: user releases stick to [0,0,0] while surprise=1.5 -> must send ZERO move commands!
    ratios = [3.0, 3.0, 3.0, 1.5, 0.92] + [0.50] * 10 + [1.40, 1.40] + [0.92] * 9 + [1.50] * 5
    received: list[dict] = []

    with tempfile.TemporaryDirectory() as td:
        sock_path = os.path.join(td, "robotd.sock")
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(sock_path)
        srv.listen(1)

        def server_fn() -> None:
            conn, _ = srv.accept()
            conn.settimeout(2.0)
            rf = conn.makefile("r", encoding="utf-8", buffering=1)
            # Handshake: hello + subscribe
            h_req = json.loads(rf.readline())
            conn.sendall((json.dumps({"jsonrpc": "2.0", "id": h_req["id"], "result": {"api_version": 68}}) + "\n").encode())
            s_req = json.loads(rf.readline())
            conn.sendall((json.dumps({"jsonrpc": "2.0", "id": s_req["id"], "result": {"ok": True}}) + "\n").encode())

            conn.setblocking(False)
            buf = b""
            # Inject a malformed JSON line to prove daemon does NOT crash on partial/corrupt frames!
            conn.sendall(b"{corrupt_json_line\n")
            for i in range(len(ratios)):
                if i < 26:
                    mv = {"requested": [0.22, 0.0, 0.0], "applied": [0.22, 0.0, 0.0], "source": "client"}
                else:
                    mv = {"requested": [0.0, 0.0, 0.0], "applied": [0.0, 0.0, 0.0], "source": "padd"}
                st = {
                    "jsonrpc": "2.0",
                    "method": "robot.state",
                    "params": {
                        "t": i * 0.02,
                        "policy": "walk",
                        "obs": [0.0] * 5 + [-1.0] + [0.0] * 42 + [mv["applied"][0], 0.0, 0.0] + [0.0] * 10,
                        "safety": {"picked_up": False},
                        "move": mv,
                    },
                }
                conn.sendall((json.dumps(st) + "\n").encode())
                time.sleep(0.008)
                try:
                    chunk = conn.recv(65536)
                    if chunk:
                        buf += chunk
                        while b"\n" in buf:
                            line, buf = buf.split(b"\n", 1)
                            if line:
                                obj = json.loads(line.decode())
                                obj["_tick"] = i
                                received.append(obj)
                except BlockingIOError:
                    pass
            conn.close()
            srv.close()

        th = threading.Thread(target=server_fn, daemon=True)
        th.start()

        eng = _FakeEngine(ratios)
        jepad.run_daemon(
            eng, sock_path, mode="reflex", govern_move=True,
            action_scale=1.0, log_out=None, quiet=True,
        )
        th.join(timeout=3.0)

    methods = [m.get("method") for m in received]
    assert "robot.stop" not in methods, f"Id-less robot.stop must NEVER be sent! got {methods}"
    move_cmds = [m for m in received if m.get("method") == "robot.move"]
    assert any(m["params"]["vx"] == 0.0 for m in move_cmds), f"Expected zero-vx PRE_FALL brake, got {move_cmds}"
    # Verify PRE_FALL stayed latched across calm ticks 5..13 and released at tick 14!
    pre_rel = [m for m in move_cmds if 3 <= m["_tick"] <= 13]
    assert pre_rel and all(m["params"]["vx"] == 0.0 for m in pre_rel), f"PRE_FALL released early: {pre_rel}"
    # Verify keepalive fired during the 9-tick [0.85, 1.0] hysteresis band (ticks 17..25)
    hyst_cmds = [m for m in move_cmds if 17 <= m["_tick"] <= 25]
    assert len(hyst_cmds) >= 1, f"Expected deadman keepalive in [0.85, 1.0] band, got {move_cmds}"
    # Verify ZERO move commands sent after user released stick at tick 26!
    post_release = [m for m in move_cmds if m["_tick"] >= 26]
    assert not post_release, f"Stick-release run-on detected: {post_release}"


def test_jepad_service_config_valid() -> None:
    svc = (Path(__file__).resolve().parents[1] / "jepad.service").read_text(encoding="utf-8")
    assert "jepad_encoder_v2_6.onnx" in svc, "jepad.service must reference jepad_encoder_v2_6.onnx!"
    assert "/opt/jepad/.venv/bin/jepad" in svc
    assert "MemoryMax=256M" in svc
    assert "Restart=always" in svc and "PartOf=robotd.service" in svc


def test_idle_socket_timeout_survives_and_resets() -> None:
    """Regression test for P0 #1: idle bus gap > 1.0 s must NOT raise CPython makefile timed-out OSError!"""
    with tempfile.TemporaryDirectory() as td:
        sock_path = os.path.join(td, "robotd.sock")
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(sock_path)
        srv.listen(1)

        def server_fn() -> None:
            conn, _ = srv.accept()
            rf = conn.makefile("r", encoding="utf-8", buffering=1)
            h_req = json.loads(rf.readline())
            conn.sendall((json.dumps({"jsonrpc": "2.0", "id": h_req["id"], "result": {"api_version": 68}}) + "\n").encode())
            s_req = json.loads(rf.readline())
            conn.sendall((json.dumps({"jsonrpc": "2.0", "id": s_req["id"], "result": {"ok": True}}) + "\n").encode())
            for i in range(4):
                st = {
                    "jsonrpc": "2.0", "method": "robot.state",
                    "params": {
                        "t": i * 0.02, "policy": "walk",
                        "obs": [0.0] * 5 + [-1.0] + [0.0] * 42 + [0.22, 0.0, 0.0] + [0.0] * 10,
                        "safety": {"picked_up": False},
                        "move": {"requested": [0.22, 0.0, 0.0], "applied": [0.22, 0.0, 0.0], "source": "client"},
                    },
                }
                conn.sendall((json.dumps(st) + "\n").encode())
                time.sleep(0.01)
            # Pause > 1.0 s to trigger select() timeout in _NdjsonLineReader!
            time.sleep(1.15)
            for i in range(4, 8):
                st = {
                    "jsonrpc": "2.0", "method": "robot.state",
                    "params": {
                        "t": 1.2 + i * 0.02, "policy": "walk",
                        "obs": [0.0] * 5 + [-1.0] + [0.0] * 42 + [0.22, 0.0, 0.0] + [0.0] * 10,
                        "safety": {"picked_up": False},
                        "move": {"requested": [0.22, 0.0, 0.0], "applied": [0.22, 0.0, 0.0], "source": "client"},
                    },
                }
                conn.sendall((json.dumps(st) + "\n").encode())
                time.sleep(0.01)
            time.sleep(0.03)
            conn.close()
            srv.close()

        th = threading.Thread(target=server_fn, daemon=True)
        th.start()
        eng = _FakeEngine([0.3] * 20)
        jepad.run_daemon(eng, sock_path, mode="shadow", govern_move=False, action_scale=1.0, log_out=None, quiet=True)
        th.join(timeout=5.0)

    assert eng.step_count == 8, f"Expected all 8 ticks processed across 1.15s idle gap, got {eng.step_count}"
    assert eng.reset_count >= 1, f"Expected clean engine.reset() on idle timeout, got {eng.reset_count}"


def test_prefall_latch_survives_stand_slot_swap() -> None:
    """Regression test for P0 #2: PRE_FALL zero-velocity brake must stay latched across `stand` ticks!"""
    # 0..2: PRE_FALL (3.0) -> latches 0.0
    # 3..5: robotd swaps into policy='stand' while surprise stays elevated (1.5) -> MUST keep vx=0 & NOT reset!
    # 6..7: resumes policy='walk' with ratio=1.5 -> MUST stay latched at vx=0.0!
    # 8..17: 10 calm ticks (<0.85) -> releases cleanly at tick 17!
    timeline = [
        ("walk", 3.0), ("walk", 3.0), ("walk", 3.0),
        ("stand", 1.5), ("stand", 1.5), ("stand", 1.5),
        ("walk", 1.5), ("walk", 1.5),
    ] + [("walk", 0.50)] * 10
    received: list[dict] = []

    with tempfile.TemporaryDirectory() as td:
        sock_path = os.path.join(td, "robotd.sock")
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(sock_path)
        srv.listen(1)

        def server_fn() -> None:
            conn, _ = srv.accept()
            rf = conn.makefile("r", encoding="utf-8", buffering=1)
            h_req = json.loads(rf.readline())
            conn.sendall((json.dumps({"jsonrpc": "2.0", "id": h_req["id"], "result": {"api_version": 68}}) + "\n").encode())
            s_req = json.loads(rf.readline())
            conn.sendall((json.dumps({"jsonrpc": "2.0", "id": s_req["id"], "result": {"ok": True}}) + "\n").encode())
            conn.setblocking(False)
            buf = b""
            for i, (pol, _r) in enumerate(timeline):
                st = {
                    "jsonrpc": "2.0", "method": "robot.state",
                    "params": {
                        "t": i * 0.02, "policy": pol,
                        "obs": [0.0] * 5 + [-1.0] + [0.0] * 42 + [0.22, 0.0, 0.0] + [0.0] * 10,
                        "safety": {"picked_up": False},
                        "move": {"requested": [0.22, 0.0, 0.0], "applied": [0.0 if pol == "stand" else 0.22, 0.0, 0.0], "source": "client"},
                    },
                }
                conn.sendall((json.dumps(st) + "\n").encode())
                time.sleep(0.008)
                try:
                    chunk = conn.recv(65536)
                    if chunk:
                        buf += chunk
                        while b"\n" in buf:
                            line, buf = buf.split(b"\n", 1)
                            if line:
                                obj = json.loads(line.decode())
                                obj["_tick"] = i
                                received.append(obj)
                except BlockingIOError:
                    pass
            conn.close()
            srv.close()

        th = threading.Thread(target=server_fn, daemon=True)
        th.start()
        eng = _FakeEngine([r for _, r in timeline])
        jepad.run_daemon(eng, sock_path, mode="reflex", govern_move=True, action_scale=1.0, log_out=None, quiet=True)
        th.join(timeout=3.0)

    move_cmds = [m for m in received if m.get("method") == "robot.move"]
    latched = [m for m in move_cmds if 2 <= m["_tick"] <= 16]
    assert latched and all(m["params"]["vx"] == 0.0 for m in latched), f"PRE_FALL latch leaked across stand swap: {latched}"
    assert eng.reset_count == 0, f"PRE_FALL-induced stand ticks must not reset engine! got reset_count={eng.reset_count}"


def test_unreadable_override_toml_and_warm_mask() -> None:
    """Regression tests for P1 #4 (unreadable override layer) and P2 (calibrate warm/picked_up mask)."""
    with tempfile.TemporaryDirectory() as td:
        base_p = Path(td) / "base.toml"
        over_p = Path(td) / "override.toml"
        base_p.write_text("[policy]\naction_scale = 0.9\nvoltage_adapt = true\n", encoding="utf-8")
        over_p.write_text("[policy]\naction_scale = 1.0\nvoltage_adapt = false\n", encoding="utf-8")
        os.chmod(over_p, 0o000)
        try:
            if os.geteuid() != 0:
                warns, v_ok = jepad.check_robotd_config(expected_action_scale=1.0, toml_paths=(base_p, over_p))
                assert not warns and not v_ok, f"Unreadable override must return unverified ([], False), got {(warns, v_ok)}"
        finally:
            os.chmod(over_p, 0o600)

        # Warmup & picked_up spikes must be masked out by calibrate.compute_calibration()!
        log_p = Path(td) / "warm_mask.jsonl"
        with log_p.open("w", encoding="utf-8") as f:
            for t in range(120):
                warm = t >= 40
                picked = 60 <= t < 70
                s_val = 0.50 if (not warm or picked) else 0.05
                obs = np.zeros(61, dtype=np.float32)
                obs[5] = -1.0
                obs[48] = 0.22
                f.write(json.dumps({
                    "t": t * 0.02, "policy": "walk", "warm": warm, "picked_up": picked,
                    "obs": obs.tolist(), "z_c": [0.0] * 34, "s_raw": s_val, "s_ratio": 0.5, "tau_99": 0.07,
                }) + "\n")
        lg = calibrate.load_log(log_p)
        cal = calibrate.compute_calibration(lg)
        assert int(cal["n_walk_ticks"]) == 70, f"Expected 70 steady warm unpicked ticks, got {cal['n_walk_ticks']}"
        assert abs(float(cal["q98"]) - 0.05) < 1e-5, f"Warmup/picked_up spikes leaked into q98: {cal}"


def test_v26_stateful_engine_reset_idempotence() -> None:
    enc_p = Path(__file__).resolve().parents[1] / "models" / "jepad_encoder_v2_6.onnx"
    if not enc_p.exists():
        raise unittest.SkipTest(f"Bundled encoder ONNX missing: {enc_p}")
    eng = jepad.OnnxJepaEngine(enc_p, auto_calibrate_walk=False)
    assert eng.is_stateful_v26, "Expected v2.6 incremental-ring stateful ONNX!"
    rng = np.random.default_rng(77)
    seq = rng.normal(0.0, 0.12, size=(12, 61)).astype(np.float32)
    seq[:, 5] = -1.0
    seq[:, 48] = 0.22
    out1 = [eng.step(seq[i], cmd_mag=0.22, is_walking=True) for i in range(12)]
    assert out1[-1].z_c.shape == (34,), f"Expected 34-D v2.6 Z_c, got {out1[-1].z_c.shape}"
    eng.reset()
    out2 = [eng.step(seq[i], cmd_mag=0.22, is_walking=True) for i in range(12)]
    assert np.allclose(out1[-1].z_c, out2[-1].z_c, atol=1e-6), "Reset idempotence failed on v2.6 Z_c!"
    assert abs(out1[-1].surprise_raw - out2[-1].surprise_raw) < 1e-6, "Reset idempotence failed on v2.6 surprise!"


def test_v26_daemon_resets_on_pickup_idle_and_nonwalk() -> None:
    """Verify SYS-P1-1: daemon calls engine.reset() on picked_up enter/exit (skipping mid-air step),
    on >=3 ticks of non-walk policy (preserving 1-tick `"held"` glitch immunity), and on >0.25s idle gaps!"""
    events = [
        ("walk", False, 0.01),
        ("walk", False, 0.01),
        ("held", False, 0.01),   # 1-tick held glitch -> MUST NOT reset!
        ("walk", False, 0.01),
        ("walk", True, 0.01),    # picked_up enter -> reset #1, MUST NOT call engine.step!
        ("walk", True, 0.01),    # still picked_up -> MUST NOT call engine.step!
        ("walk", False, 0.01),   # touchdown exit -> reset #2, resumes step!
        ("sit", False, 0.01),    # non-walk 1
        ("sit", False, 0.01),    # non-walk 2
        ("sit", False, 0.01),    # non-walk 3 -> reset #3!
        ("walk", False, 0.01),   # resume walk after >=3 non-walk -> reset #4!
        ("walk", False, 0.32),   # >0.25s idle gap -> reset #5!
    ]
    with tempfile.TemporaryDirectory() as td:
        sock_path = os.path.join(td, "robotd.sock")
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(sock_path)
        srv.listen(1)

        def server_fn() -> None:
            conn, _ = srv.accept()
            rf = conn.makefile("r", encoding="utf-8", buffering=1)
            h_req = json.loads(rf.readline())
            conn.sendall((json.dumps({"jsonrpc": "2.0", "id": h_req["id"], "result": {"api_version": 68}}) + "\n").encode())
            s_req = json.loads(rf.readline())
            conn.sendall((json.dumps({"jsonrpc": "2.0", "id": s_req["id"], "result": {"ok": True}}) + "\n").encode())
            t_cur = 0.0
            for pol, picked, dt_sleep in events:
                time.sleep(dt_sleep)
                t_cur += dt_sleep
                st = {
                    "jsonrpc": "2.0",
                    "method": "robot.state",
                    "params": {
                        "t": t_cur,
                        "policy": pol,
                        "obs": [0.0] * 5 + [-1.0] + [0.0] * 42 + [0.22, 0.0, 0.0] + [0.0] * 10,
                        "safety": {"picked_up": picked},
                        "move": {"requested": [0.22, 0.0, 0.0], "applied": [0.22, 0.0, 0.0], "source": "client"},
                    },
                }
                conn.sendall((json.dumps(st) + "\n").encode())
            time.sleep(0.03)
            conn.close()
            srv.close()

        th = threading.Thread(target=server_fn, daemon=True)
        th.start()
        eng = _FakeEngine([0.3] * 20)
        jepad.run_daemon(eng, sock_path, mode="shadow", govern_move=False, action_scale=1.0, log_out=None, quiet=True)
        th.join(timeout=3.0)

    # 12 frames total minus 2 picked_up frames = 10 engine.step() calls; 5 clean resets!
    assert eng.step_count == 10, f"Expected 10 engine.step calls (skipping 2 picked_up frames), got {eng.step_count}"
    assert eng.reset_count == 5, f"Expected 5 lifecycle resets (pickup enter/exit, sit>=3, walk resume, >0.25s gap), got {eng.reset_count}"


def test_prefall_shutdown_does_not_reinject_velocity() -> None:
    """Verify daemon `finally:` NEVER re-injects forward velocity if killed while PRE_FALL brake is latched!"""
    ratios = [3.0, 3.0, 3.0, 3.0, 3.0]
    received: list[dict] = []
    with tempfile.TemporaryDirectory() as td:
        sock_path = os.path.join(td, "robotd.sock")
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(sock_path)
        srv.listen(1)

        def server_fn() -> None:
            conn, _ = srv.accept()
            conn.settimeout(2.0)
            rf = conn.makefile("r", encoding="utf-8", buffering=1)
            h_req = json.loads(rf.readline())
            conn.sendall((json.dumps({"jsonrpc": "2.0", "id": h_req["id"], "result": {"api_version": 68}}) + "\n").encode())
            s_req = json.loads(rf.readline())
            conn.sendall((json.dumps({"jsonrpc": "2.0", "id": s_req["id"], "result": {"ok": True}}) + "\n").encode())
            conn.setblocking(False)
            buf = b""
            for i in range(len(ratios)):
                st = {
                    "jsonrpc": "2.0",
                    "method": "robot.state",
                    "params": {
                        "t": i * 0.02,
                        "policy": "walk",
                        "obs": [0.0] * 5 + [-1.0] + [0.0] * 42 + [0.25, 0.0, 0.0] + [0.0] * 10,
                        "safety": {"picked_up": False},
                        "move": {"requested": [0.25, 0.0, 0.0], "applied": [0.25, 0.0, 0.0], "source": "client"},
                    },
                }
                conn.sendall((json.dumps(st) + "\n").encode())
                time.sleep(0.01)
                try:
                    chunk = conn.recv(65536)
                    if chunk:
                        buf += chunk
                        while b"\n" in buf:
                            line, buf = buf.split(b"\n", 1)
                            if line:
                                received.append(json.loads(line.decode()))
                except BlockingIOError:
                    pass
            # Close server while PRE_FALL is latched -> triggers daemon shutdown finally block!
            conn.shutdown(socket.SHUT_WR)
            time.sleep(0.05)
            try:
                chunk = conn.recv(65536)
                if chunk:
                    buf += chunk
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        if line:
                            received.append(json.loads(line.decode()))
            except BlockingIOError:
                pass
            conn.close()
            srv.close()

        th = threading.Thread(target=server_fn, daemon=True)
        th.start()
        eng = _FakeEngine(ratios)
        jepad.run_daemon(eng, sock_path, mode="reflex", govern_move=True, action_scale=1.0, log_out=None, quiet=True)
        th.join(timeout=3.0)

    move_cmds = [m for m in received if m.get("method") == "robot.move"]
    assert move_cmds, "Expected PRE_FALL zero-velocity robot.move commands"
    assert all(m["params"]["vx"] == 0.0 for m in move_cmds), f"Shutdown re-injected non-zero velocity under PRE_FALL! {move_cmds}"


def test_robotd_config_audit_and_lr_symmetry() -> None:
    """Verify 3S `robotd.toml` config checker, corrupt JSONL skip, L/R mirror asymmetry & effective scale checks."""
    with tempfile.TemporaryDirectory() as td:
        p_bad = Path(td) / "bad_robotd.toml"
        p_bad.write_text("[policy]\naction_scale = 0.9\nvoltage_adapt = true\n", encoding="utf-8")
        warns_bad, v_ok_bad = jepad.check_robotd_config(expected_action_scale=1.0, toml_paths=(p_bad,))
        assert len(warns_bad) == 2 and not v_ok_bad, f"Expected 2 config warnings, got {warns_bad}"

        p_good = Path(td) / "good_robotd.toml"
        p_good.write_text("[policy]\naction_scale = 1.0\nvoltage_adapt = false\n", encoding="utf-8")
        warns_good, v_ok_good = jepad.check_robotd_config(expected_action_scale=1.0, toml_paths=(p_good,))
        assert not warns_good and v_ok_good, f"Expected clean config, got {warns_good}"

        # Synthetic +3 deg left-hip-pitch offset & bilateral Z_persist asymmetry + trailing truncated JSON line!
        log_p = Path(td) / "asym.jsonl"
        rng = np.random.default_rng(5)
        with log_p.open("w", encoding="utf-8") as f:
            for t in range(100):
                obs = np.zeros(61, dtype=np.float32)
                obs[5] = -1.0
                obs[48] = 0.22
                obs[6 + 2] = 0.055  # +3.15 deg unmirrored offset on left_hip_pitch!
                z_c = np.zeros(34, dtype=np.float32)
                z_c[10:14] = [0.8, 0.0, 0.0, 0.0]
                z_c[14:18] = [-0.4, 0.0, 0.0, 0.0]
                f.write(json.dumps({
                    "t": t * 0.02, "policy": "walk", "obs": obs.tolist(),
                    "z_c": z_c.tolist(), "s_raw": float(0.04 + 0.01 * rng.random()), "s_ratio": 0.5, "tau_99": 0.07,
                }) + "\n")
            f.write("{truncated_ctrl_c_line\n")
        log = calibrate.load_log(log_p)
        assert len(log.obs) == 100
        sym = calibrate.audit_lr_symmetry(log)
        assert len(sym["warnings"]) == 2, f"Expected both joint-offset & Z_persist asymmetry warnings, got {sym}"
        assert sym["worst_joint"] == "hip_pitch"

    # Upstream API v68 PoliciesResult (`slots: [{slot, path}]`) & SubscribeResult (`walk`/`stand`) stand-slot check
    assert jepad._check_stand_slot_warning({
        "mode": "walk", "enabled": True,
        "slots": [
            {"slot": "walk", "path": "/opt/jepad/models/phoebe_3d_jepa_v2_6_robotd_walk.onnx"},
            {"slot": "stand", "path": "/opt/robot/stand.onnx"},
        ],
    }), "Must warn when upstream PoliciesResult.slots has stand loaded alongside JEPA walk!"
    assert not jepad._check_stand_slot_warning({
        "mode": "walk", "enabled": True,
        "slots": [
            {"slot": "walk", "path": "/opt/jepad/models/phoebe_3d_jepa_v2_6_robotd_walk.onnx"},
            {"slot": "stand", "path": "none"},
        ],
    }), "Must not warn when stand slot is 'none'!"
    assert jepad._check_stand_slot_warning({
        "walk": "phoebe_3d_jepa_v2_6_robotd_walk.onnx", "stand": "stand.onnx",
    }), "Must warn on SubscribeResult top-level walk/stand keys!"

    # Empirical walk-ONNX effective action scale check via exact upstream robotd IIR wire packets (1.00x healthy & 0.70x crush!)
    walk_p = Path(__file__).resolve().parents[1] / "models" / "phoebe_3d_jepa_v2_6_robotd_walk.onnx"
    if walk_p.exists():
        import onnxruntime as ort
        sess = ort.InferenceSession(str(walk_p), providers=["CPUExecutionProvider"])
        st_dim = int(sess.get_inputs()[1].shape[-1])
        rng2 = np.random.default_rng(9)
        q_seq = rng2.normal(0.0, 0.08, size=(65, 14)).astype(np.float32)
        dq_seq = rng2.normal(0.0, 0.25, size=(65, 14)).astype(np.float32)
        for s_real, expect_warn in ((1.00, False), (0.70, True)):
            h_s = np.zeros((1, 1, st_dim), dtype=np.float32)
            c_s = np.zeros((1, 1, st_dim), dtype=np.float32)
            last_a = np.zeros(14, dtype=np.float32)
            y_filt = jepad.HOME_POS.copy()
            ps = jepad.ObsParserState(action_scale=1.0, iir_invert=True)
            obs_logged = np.zeros((65, 61), dtype=np.float32)
            for t in range(65):
                # Upstream robotd control.rs: build obs with unscaled last_action, infer a_t, emit RobotState(q_t, targets_t)!
                obs_rt = np.zeros((1, 61), dtype=np.float32)
                obs_rt[0, 5] = -1.0
                obs_rt[0, 6:20] = q_seq[t]
                obs_rt[0, 20:34] = dq_seq[t]
                obs_rt[0, 34:48] = last_a
                obs_rt[0, 48] = 0.22
                act, h_s, c_s = sess.run(["actions", "h_out", "c_out"], {"obs": obs_rt, "h_in": h_s, "c_in": c_s})
                last_a = act[0].copy()
                raw_tgt = jepad.HOME_POS + s_real * last_a
                y_filt = raw_tgt if t == 0 else (jepad.IIR_ALPHA * raw_tgt + (1.0 - jepad.IIR_ALPHA) * y_filt)
                pkt = {
                    "t": t * 0.02, "policy": "walk",
                    "imu": {"gyro": [0.0, 0.0, 0.0], "gravity": [0.0, 0.0, -1.0]},
                    "safety": {"picked_up": False},
                    "joints": _ins_mouth(jepad.HOME_POS + q_seq[t], 0.0),
                    "velocities": _ins_mouth(dq_seq[t], 0.0),
                    "targets": _ins_mouth(y_filt, 0.0),
                    "move": {"requested": [0.22, 0.0, 0.0], "applied": [0.22, 0.0, 0.0], "source": "client"},
                }
                obs_logged[t] = jepad.build_obs_61_from_robot_state(pkt, ps, now_mono=t * 0.02).obs_61
            fake_log = calibrate.LoadedLog(
                obs=obs_logged, z_c=np.zeros((65, 34), dtype=np.float32),
                s_ratio=np.zeros(65, dtype=np.float32), s_raw=np.zeros(65, dtype=np.float32),
                tau_99=np.ones(65, dtype=np.float32), policy=["walk"] * 65,
            )
            sc_res = calibrate.audit_effective_action_scale(fake_log, walk_p, logged_scale=1.0)
            assert abs(sc_res["s_eff"] - s_real) < 0.02, f"Expected s_eff~{s_real}, got {sc_res}"
            assert bool(sc_res["warnings"]) == expect_warn, f"Unexpected warning state for s_real={s_real}: {sc_res}"


class TestJepadV68(unittest.TestCase):
    def test_robot_state_reconstruction(self) -> None:
        test_v68_robot_state_reconstruction_and_dt_fallback()

    def test_calibrate_sraw_roundtrip(self) -> None:
        test_calibrate_exact_sraw_roundtrip()

    def test_socket_prefall_keepalive_and_stick_release(self) -> None:
        test_mock_robotd_socket_prefall_deadman_and_stick_release()

    def test_systemd_unit(self) -> None:
        test_jepad_service_config_valid()

    def test_v26_stateful_reset(self) -> None:
        test_v26_stateful_engine_reset_idempotence()

    def test_v26_daemon_lifecycle_resets(self) -> None:
        test_v26_daemon_resets_on_pickup_idle_and_nonwalk()

    def test_prefall_shutdown_safety(self) -> None:
        test_prefall_shutdown_does_not_reinject_velocity()

    def test_robotd_config_lr_sym_and_scale(self) -> None:
        test_robotd_config_audit_and_lr_symmetry()

    def test_idle_socket_timeout_recovery(self) -> None:
        test_idle_socket_timeout_survives_and_resets()

    def test_prefall_stand_swap_latch(self) -> None:
        test_prefall_latch_survives_stand_slot_swap()

    def test_unreadable_toml_and_warm_mask(self) -> None:
        test_unreadable_override_toml_and_warm_mask()


if __name__ == "__main__":
    unittest.main(verbosity=2)
