# Real-Hardware Bring-Up Guide (Microduck / Phoebe — JEPA v2.6)

This guide takes you from zero to **full closed-loop JEPA v2.6 Dual-Rate Proprioceptive World-Model locomotion** (via stock `robotd`'s native stateful ONNX loader — **zero Rust/firmware edits!**) plus live 50 Hz `jepad` observability on a real Microduck / Phoebe (`robotd` API v68) in **~10 minutes**.

---

## Step 1: Install `jepad` on the Robot Computer (Raspberry Pi / Orange Pi)

```bash
git clone <your-jepad-repo-url> ~/jepad
cd ~/jepad
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

The `models/` folder bundles both verified `v2.6` incremental-ring CPU ONNX graphs (`3.61 MB` total):
- `models/phoebe_3d_jepa_v2_6_robotd_walk.onnx` (`2.63 MB`, **`0.631 ms/tick`** on 1 CPU thread — **drop-in stock-`robotd` walk policy!**)
- `models/jepad_encoder_v2_6.onnx` (`0.98 MB`, **`0.424 ms/tick`** on 1 CPU thread — **slim encoder for `jepad` shadow/reflex**)

---

## Step 2: Offline Verification (Before Touching the Robot)

```bash
# 1. Verify robotd API v68 61-D obs reconstruction, PRE_FALL latch, calibrator & v2.6 reset idempotence
python3 -m unittest discover -s tests -v

# 2. Verify 1-thread CPU latency & anomaly spike detection on your robot's ARM CPU
jepad --onnx models/jepad_encoder_v2_6.onnx --self-test
```

Expect `< 1.2 ms` p50 on Raspberry Pi 5 / Cortex-A76 (`< 6%` of the 20 ms 50 Hz budget).

---

## Step 3: Safe Read-Only Shadow Mode (Zero Actuator Commands!)

Start Phoebe normally via `robotd` with your stock walking policy, place her on a normal flat floor (tile or hardwood), and launch `jepad` in `--mode shadow`:

```bash
jepad \
  --onnx models/jepad_encoder_v2_6.onnx \
  --sock /run/robotd.sock \
  --mode shadow \
  --log-out /tmp/phoebe_flat_tile.jsonl
```

1. Walk Phoebe around normally for ~60 seconds on flat ground (`jepad` auto-calibrates `z_flat_ref` and `tau_99` after `150` active walking ticks).
2. Stop (`Ctrl-C`) and run the channel audit + exact calibration check:

```bash
jepad-calibrate --flat /tmp/phoebe_flat_tile.jsonl
```

Confirm `[OK] All 61 observation channels look physically healthy!` and note the recommended `--tau99`.

3. Optional: record 30–60s walks on other home surfaces (`rug.jsonl`, `slippery_tile.jsonl`, `ramp.jsonl`) and verify unsupervised latent separation:

```bash
jepad-calibrate --flat /tmp/phoebe_flat_tile.jsonl --compare /tmp/rug.jsonl /tmp/ramp.jsonl
```

---

## Step 4 (Recommended): Load Full Closed-Loop JEPA v2.6 Directly Into Stock `robotd`!

Because upstream `robotd` (`duck-control/src/policy.rs:606-685`) natively executes stateful `(obs, h_in, c_in) -> (actions, h_out, c_out)` ONNX policies at 50 Hz, you get **full closed-loop Dual-Rate World-Model joint-space adaptation (zero Rust edits, zero IPC contention with `padd`/`autod`)**.

### Critical 3S Phoebe `robotd` Settings (Read Before Loading!)

Upstream `robotd` **does not read ONNX `action_scale` metadata** (`duck-control/src/policy.rs:588-692`) and ships with 2S Microduck defaults (`action_scale = 0.9`, `voltage_adapt = true` with `nominal_voltage = 7.4` clamped to `9.5 V` -> `0.9 * 7.4 / 9.5 = 0.701`, a silent **`-30%` action crush** on Phoebe's 3S 11.1–12.6 V HL-2915 bus!). In addition, if a separate standing policy is loaded in `[policy] stand`, `robotd` zeroes `h_in` whenever `||cmd|| <= 0.05 m/s`.

1. Verify your Phoebe `robotd.toml` sets:
```toml
[policy]
action_scale = 1.0
voltage_adapt = false
```
*(Note: `jepa_v2_6` was trained with 50% `robotd` action IIR randomization `legs=0.7, head=0.5` and verified across `N=128` GPU IIR parity + `K=10` live CPU `PhoebeSim` seeds — no IIR changes required!)*

2. Disable separate `stand` switching (JEPA v2.6 is mathematically bit-identical to `JEPA OFF` at calm stand: `stand_diff = 0.00e+00`!) and load the stateful walk ONNX:

```bash
robotctl policy load stand none
robotctl policy load walk ~/jepad/models/phoebe_3d_jepa_v2_6_robotd_walk.onnx
```

3. Run `jepad --mode shadow` alongside it for live 34-D latent terrain/dynamics telemetry and JSONL recording:

```bash
jepad --onnx ~/jepad/models/jepad_encoder_v2_6.onnx --sock /run/robotd.sock --mode shadow
```

To switch back to your original walk policy at any time:
```bash
robotctl policy load walk <path-to-your-stock-walk.onnx>
```

---

## Step 5 (Alternative): Active Sidecar `K=4` Reflex Velocity Governor

If you prefer keeping the stock walk policy untouched and adding speed-aware `K = 4` causal innovation braking over `/run/robotd.sock`:

```bash
jepad \
  --onnx models/jepad_encoder_v2_6.onnx \
  --sock /run/robotd.sock \
  --mode reflex \
  --govern-move \
  --tau99 <your_calibrated_tau99>
```

> **Note:** If a 50 Hz joystick writer (`padd` or `autod`) is simultaneously active during `--govern-move`, `jepad` emits a one-time contention warning; for smooth gamepad driving on slippery or uneven terrain, prefer **Step 4** (`phoebe_3d_jepa_v2_6_robotd_walk.onnx` + `jepad --mode shadow`).

**Built-in Hardware Safety Interlocks (`v0.2.6`):**
- Never calls `robot.pose {active: true}` while walking and never sends broken id-less `robot.stop` — sends clean zero-velocity `robot.move {vx:0, vy:0, vyaw:0}` on `PRE_FALL` (`S > 2.5x eff_tau_99` for 3 ticks) and stays latched until operator stick release (`||ext_req|| <= 0.02`) OR `10` consecutive genuinely calm ticks (`ratio < 0.85`, `0.20 s`), with 10 Hz keepalive across `[0.85, 1.0]` (zero 500 ms deadman hole).
- Speed-aware surprise margin (`eff_tau = tau_99 * (1 + 0.65 * max(0, |vx| - 0.22))`) prevents false braking during fast flat walks (`0.35–0.40 m/s`).
- Respects `safety.picked_up == true` (instantly suspends reflexes and zeroes surprise while held).
- Latches external `move.requested` ONLY when `move.source != "jepad"` with `0.50 s` TTL and immediate stick-release clear (`||ext_req|| <= 0.02`).
- Resets target IIR state on `policy != "walk"` without zeroing `prev_q_rel` on 1-tick `"held"` bus-coast glitches, tolerates malformed NDJSON lines, and uses `dt`-aware finite-difference velocities when `velocities: []`.

---

## Step 6: Optional Systemd Service (`jepad.service`)

```bash
sudo mkdir -p /opt/jepad
sudo cp -r src models pyproject.toml README.md LICENSE /opt/jepad/
cd /opt/jepad && sudo python3 -m venv .venv && sudo .venv/bin/pip install .
sudo cp ~/jepad/jepad.service /etc/systemd/system/jepad.service
sudo systemctl daemon-reload
sudo systemctl enable --now jepad.service
journalctl -u jepad -f
```
