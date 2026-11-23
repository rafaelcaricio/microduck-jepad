# `jepad`

**A lightweight proprioceptive "sense of feel" for Microduck and similar small bipedal robots.**

Most walking policies for small bipeds work great on clean, flat floors — until the robot steps onto a slippery tile, hits a ramp, walks across loose gravel, carries extra weight, or starts running low on battery. Without knowing *what changed under its feet*, a standard controller keeps walking the exact same way until it slips and falls.

`jepad` solves this **without adding cameras or changing your robot's firmware**. It runs a tiny self-supervised world model (JEPA) on the robot's existing IMU and joint encoders at 50 Hz, notices within a fraction of a second when the ground or body behaves unexpectedly, and either helps the robot adapt its gait automatically or gently slows it down before a fall.

---

## Why `jepad`?

- **No extra sensors:** Uses only the IMU and joint positions/velocities your robot already streams.
- **Drop-in for stock `robotd`:** Talks to stock upstream `robotd` over its normal Unix socket (API v68), or loads directly as a stateful ONNX walking policy — zero Rust edits or firmware reflashing required.
- **Built for the whole Microduck ecosystem:** Designed for the stock Open Duck Mini / Microduck (`Dynamixel XL330`) as well as custom community builds using different servos (`STS3215`, `HL-2915`, etc.), batteries, and 3D-printed bodies.
- **Raspberry Pi friendly:** Pure Python with only `numpy` and `onnxruntime` (no PyTorch on the robot), taking **under 1 millisecond per control tick** on a single CPU core.
- **Zero-harm by design:** Calm standing, head/neck control, and fallen get-up reflexes stay completely untouched.

---

## How It Works (The Simple Idea)

Think about how you walk across a dark room: even without seeing the floor, your ankles and inner ear immediately tell you whether you stepped on carpet, wet tile, or a slope — because your brain constantly compares *what it expected to feel next* with *what actually happened*.

`jepad` brings that same loop to small bipedal robots:

```text
  IMU + Joint Encoders + Recent Commands (last ~0.8 s)
                         │
                         ▼
        ┌─────────────────────────────────┐
        │   Proprioceptive World Model    │  (~0.5 ms on 1 CPU core)
        │  1. Summarizes ground & body    │
        │  2. Predicts next 80 ms motion  │
        └────────────────┬────────────────┘
                         │
            ┌────────────┴────────────┐
            ▼                         ▼
   Reality matches?           Unexpected slip / bump!
   Stay out of the way        Adapt leg balance (full policy)
   (0% interference)          or throttle speed (reflex sidecar)
```

### Three Ways to Run It

| Mode | What it does | Touches motors? | Best for |
|---|---|---|---|
| **Shadow (`--mode shadow`)** | Watches telemetry, logs what the world model feels, and auto-calibrates to your floor | **No** (100% read-only) | First bring-up, debugging, surface calibration |
| **Reflex (`--mode reflex --govern-move`)** | Keeps your existing walking policy untouched and throttles/pauses speed commands when a slip or impending fall is detected | Velocity commands only | Adding a safety net to any existing walk policy |
| **Full Adaptive Policy (ONNX drop-in)** | Loads directly into `robotd`'s walking slot so the robot actively adjusts its leg gait on ice, slopes, pebbles, or payload changes | Full closed-loop legs (head & stand untouched) | Best stability on rough or slippery terrain |

---

## Built for Any Microduck-Class Robot (Example Build: Phoebe)

Many makers build their own variants of Microduck with different servos (`XL330-M288-T`, `STS3215`, `HL-2915`, etc.), 2S or 3S LiPo packs, and custom shells or sensors.

Because motor torque, gear backlash, and weight distribution vary from robot to robot, **you should train/export a model matched to your own robot's MuJoCo model and base walking policy** rather than blindly loading weights from a different servo setup.

To make it easy to test the software end-to-end right out of the box, this repository bundles a **reference example** trained for **Phoebe** — a custom 14-DOF Microduck build powered by HL-2915 servos on a 3S battery:

- **On normal flat ground:** Matches the base policy identically when standing still (`0.0` difference) and preserves fast forward, reverse, turning, and self-righting get-up behavior.
- **On hard & unseen terrain (independent CPU MuJoCo physics with `robotd` motor smoothing):** Improves survival across ice, side-slopes, 3D cobblestones, an unseen slippery left foot, and a wet rocking deck from **54%** (base robust policy) to **92%**, at **~0.6 ms/tick** on a single CPU thread.

Full simulation tables and controlled ablations for the Phoebe example build are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

---

## Quick Start

### 1. Install & Run Offline Self-Test (No Robot Needed)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .

# Run unit tests (telemetry parsing, safety latches, calibrator)
python3 -m unittest discover -s tests -v

# Benchmark CPU latency and anomaly detection with the bundled example encoder
jepad --onnx models/jepad_encoder_v2_6.onnx --self-test
```

### 2. Safe Read-Only Shadow Mode & Floor Calibration

Start your robot normally with `robotd`, walk it on a normal flat floor for ~60 seconds, and record a baseline:

```bash
jepad \
  --onnx models/jepad_encoder_v2_6.onnx \
  --sock /run/robotd.sock \
  --mode shadow \
  --log-out /tmp/flat_floor.jsonl

# Audit all 61 sensor channels and compute your floor's calm threshold (--tau99)
jepad-calibrate --flat /tmp/flat_floor.jsonl
```

### 3. Activate Protection on the Robot

**Option A — Reflex Safety Brake (keeps your current walk policy):**
```bash
jepad \
  --onnx models/jepad_encoder_v2_6.onnx \
  --sock /run/robotd.sock \
  --mode reflex \
  --govern-move \
  --tau99 <your_calibrated_tau99>
```

**Option B — Full Adaptive Walk Policy (drop-in ONNX for `robotd`):**
```bash
# Using a policy trained for your robot (shown below with the Phoebe example bundle)
robotctl policy load stand none
robotctl policy load walk models/phoebe_3d_jepa_v2_6_robotd_walk.onnx
```

> **Note for custom builds:** Before loading a drop-in policy, check `[policy]` settings in `robotd.toml` (`action_scale` and `voltage_adapt`) for your battery and servo setup. See [docs/HARDWARE_BRINGUP.md](docs/HARDWARE_BRINGUP.md) for the full 10-minute setup checklist, safety interlock details, and `systemd` service.

---

## Training for Your Own Robot

Want to build a `jepad` world model for a stock XL330 Microduck, an STS3215 build, or another small biped?

1. Start with your robot's MuJoCo model and working `velstand` base walking policy.
2. Train the proprioceptive world model on simulated stress conditions (low friction, slopes, uneven bumps, moving floor, payload/voltage sag) — takes ~5 minutes on a single consumer GPU.
3. Train the lightweight residual adapter on top of your frozen walking trunk (~15 minutes) and export the standalone CPU ONNX files for `robotd` and `jepad`.
4. Calibrate in `--mode shadow` on your real floor with `jepad-calibrate`.

---

## Documentation & Further Reading

- **[Hardware Bring-Up Guide](docs/HARDWARE_BRINGUP.md)** — Step-by-step Raspberry Pi installation, calibration, `robotd.toml` checklist, safety interlocks, and `systemd` unit.
- **[Bundled Example Models](models/README.md)** — Details on the reference ONNX models included in `models/`.
- **[Benchmarks & Ablations](docs/BENCHMARKS.md)** — Detailed 3D simulation metrics and controlled comparisons on the Phoebe reference build.
- **[Scientific References](docs/REFERENCES.md)** — Complete bibliography and BibTeX for the research behind `jepad` (JEPA, LeJEPA/SIGReg, FiLM, LP-FT, RMA, MuJoCo, and more).

## License

MIT — see [LICENSE](LICENSE).
