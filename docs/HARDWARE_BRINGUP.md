# Hardware Bring-Up Guide (Microduck & Custom Bipeds)

This guide takes you from zero to running `jepad` on a real Microduck-class robot (stock Microduck with Dynamixel XL330 servos, or custom `robotd`-based servo builds) running upstream `robotd` (API v68) in **~10 minutes** — **with zero Rust or firmware edits**.

> **Example build note:** The commands below reference the bundled **Phoebe** example models (`models/jepad_encoder_v2_6.onnx` and `models/phoebe_3d_jepa_v2_6_robotd_walk.onnx`, trained for a custom 3S HL-2915 Microduck). If you are deploying on a stock Dynamixel XL330 Microduck or an STS3215 build, swap in the ONNX files trained for your own robot's MuJoCo model and base walk policy.

---

## Step 1: Install `jepad` on the Robot Computer (Raspberry Pi / Orange Pi)

```bash
git clone <your-jepad-repo-url> ~/jepad
cd ~/jepad
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

`jepad` has only two runtime dependencies (`numpy` and `onnxruntime` — no PyTorch required on the robot).

---

## Step 2: Offline Self-Test (Before Turning Motors On)

```bash
# 1. Verify telemetry parsing, safety latches, calibrator, and state reset
python3 -m unittest discover -s tests -v

# 2. Check single-thread CPU latency & anomaly detection on your robot's ARM CPU
jepad --onnx models/jepad_encoder_v2_6.onnx --self-test
```

Estimated **< 1.2 ms** per tick on a Raspberry Pi 5 / Cortex-A76 (< 6% of the 20 ms 50 Hz loop budget; measured `0.43 ms` on 1-thread x86 CPU).

---

## Step 3: Safe Read-Only Shadow Mode & Floor Calibration

Start your robot normally with `robotd` and your existing walking policy, place it on a normal flat floor (tile or hardwood), and launch `jepad` in read-only `--mode shadow`:

```bash
jepad \
  --onnx models/jepad_encoder_v2_6.onnx \
  --sock /run/robotd.sock \
  --mode shadow \
  --log-out /tmp/flat_floor.jsonl
```

1. Walk the robot around normally for ~60 seconds on flat ground (`jepad` automatically computes a calm flat-floor baseline after `150` active walking ticks).
2. Stop (`Ctrl-C`) and audit the recording:

```bash
jepad-calibrate --flat /tmp/flat_floor.jsonl
```

Confirm `[OK] All 61 observation channels look physically healthy!` and note the recommended `--tau99` threshold for your floor.

3. *(Optional)* Record 30–60 s walks on other surfaces (`rug.jsonl`, `slippery_tile.jsonl`, `ramp.jsonl`) to verify how clearly the world model separates them:

```bash
jepad-calibrate --flat /tmp/flat_floor.jsonl --compare /tmp/rug.jsonl /tmp/ramp.jsonl
```

---

## Step 4 (Recommended): Load a Drop-In Adaptive Policy Into Stock `robotd`

Upstream `robotd` natively executes stateful `(obs, h_in, c_in) -> (actions, h_out, c_out)` ONNX policies at 50 Hz (`duck-control/src/policy.rs`), giving you full closed-loop leg adaptation with zero firmware edits and zero joystick contention.

### Check `[policy]` in `robotd.toml` First

Upstream `robotd` defaults to stock 2S Microduck settings (`action_scale = 0.9`, `voltage_adapt = true` around `7.4 V`).
- **On a 3S custom build (like the Phoebe HL-2915 example):** Leaving 2S `voltage_adapt = true` silently shrinks actions by ~30%! Make sure `robotd.toml` sets:
  ```toml
  [policy]
  action_scale = 1.0
  voltage_adapt = false
  ```
- **Keep `stand` slot unloaded (`none`):** If a separate standing policy is loaded, `robotd` resets the recurrent state `h_in` every time speed drops below `0.05 m/s`. Because the adaptive policy is mathematically identical to the base policy at calm stand (`0.0` difference), you can safely unload the separate `stand` slot:

```bash
robotctl policy load stand none
robotctl policy load walk ~/jepad/models/<your_robot_adaptive_walk.onnx>
```

You can still run `jepad --mode shadow` alongside it for live telemetry and JSONL logging:

```bash
jepad --onnx ~/jepad/models/<your_robot_encoder.onnx> --sock /run/robotd.sock --mode shadow
```

To revert to your original walking policy at any time:
```bash
robotctl policy load walk <path-to-your-original-walk.onnx>
```

---

## Step 5 (Alternative): Active Sidecar Reflex Brake

If you prefer keeping your existing walking policy untouched and adding a slip/fall speed governor over `/run/robotd.sock`:

```bash
jepad \
  --onnx models/<your_robot_encoder.onnx> \
  --sock /run/robotd.sock \
  --mode reflex \
  --govern-move \
  --tau99 <your_calibrated_tau99>
```

> **Important limitation with gamepad daemons (`padd` / `autod`):** Active `--govern-move` velocity braking only works when **no other 50 Hz writer** is continuously streaming `robot.move` commands. If `padd` or `autod` is actively writing at 50 Hz, any reflex throttle or brake command from `jepad` is overwritten within one tick (20 ms), and `jepad` emits a warning. For live manual gamepad driving on rough or slippery terrain, use **Step 4** (drop-in adaptive walk ONNX + `jepad --mode shadow`).
> Also note: if your `robotd` has a separate `stand` policy loaded, `jepad` keeps the `PRE_FALL` latch active across `stand` swaps until stick release, pickup, or 10 consecutive calm ticks.

### Built-In Safety Interlocks

- **Clean pre-fall brake:** If unexpected motion spikes above `2.5x` the speed-adjusted threshold for 3 consecutive ticks, `jepad` sends a clean zero-velocity command (`robot.move {vx: 0, vy: 0, vyaw: 0}`) and stays latched until either the operator releases the stick or the robot is calm for 10 consecutive ticks (`0.20 s`).
- **Speed-aware threshold:** Automatically gives extra headroom during fast flat walking (`0.35–0.40 m/s`) so normal brisk walking does not false-trigger braking.
- **Picked-up awareness:** Respects `safety.picked_up == true`, immediately suspending reflexes while the robot is held in the air.
- **Bus resilience:** Ignores single-tick bus hiccups, tolerates malformed NDJSON lines, and falls back to `dt`-aware joint velocity estimates if the bus omits raw velocities.

---

## Step 6: Optional `systemd` Service (`jepad.service`)

```bash
sudo mkdir -p /opt/jepad
sudo cp -r src models pyproject.toml README.md LICENSE /opt/jepad/
cd /opt/jepad && sudo python3 -m venv .venv && sudo .venv/bin/pip install .
sudo cp ~/jepad/jepad.service /etc/systemd/system/jepad.service
sudo systemctl daemon-reload
sudo systemctl enable --now jepad.service
journalctl -u jepad -f
```
