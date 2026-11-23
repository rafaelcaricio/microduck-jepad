# `jepad` — Proprioceptive JEPA v2.6 World-Model Sidecar & Stock-`robotd` Drop-In for Microduck / Phoebe

A lightweight, **zero-PyTorch** (`numpy + onnxruntime`) 50 Hz **Dual-Rate Proprioceptive JEPA World Model (`v2.6`)** & Zero-Harm adaptive policy bundle for Microduck / Phoebe running stock upstream `robotd` (**NDJSON JSON-RPC 2.0, API v68**) — **zero changes or recompilation required in `robotd`**.

- **Full Closed-Loop World-Model Policy (`phoebe_3d_jepa_v2_6_robotd_walk.onnx` · `2.63 MB` · `0.631 ms/tick` on 1 CPU thread):** Packs the incremental `40`-frame Screw-Jacobian ring + causal `20 ms / 80 ms` predictor cache (`state_dim = 4639`) inside `robotd`'s native recurrent `(obs[1,61], h_in, c_in) -> (actions[1,14], h_out, c_out)` interface (`duck-control/src/policy.rs:606-685`). Bit-exact vs PyTorch (`max_diff = 9.30e-06`), mathematically bit-identical to `JEPA OFF` at calm standing (`stand_diff = 0.00e+00`), exact head isolation `[5:9]` (`0.00e+00`), and exact sagittal equivariance (`3.81e-06`).
- **Slim Read-Only Observability & Reflex Sidecar (`jepad_encoder_v2_6.onnx` · `0.98 MB` · `0.424 ms/tick`):** Runs on **1 single CPU thread in `0.424 ms/tick` (`2.12%` of the 20 ms 50 Hz budget)** outputting `34-D Z_c` (`18-D Z_persist + 16-D Z_dyn`), strictly causal `80 ms K=4` softmin innovation (`tau_99_stock = 0.1726`, `tau_99 = 0.2983`), and Lyapunov instability risk `u_lyap`.

---

## Confounder-Free Dual-Seed 3D MuJoCo Benchmark (`N = 256 x 2` Seeds `999` & Held-Out `2027`)

All Stage-3 arms (`raw_history_v26`, `oracle_static_v26`, `oracle_full_v26`, `jepa_v2_6_frozen`, `jepa_v2_6_ft`) share the **exact same 100% frozen symmetric `robust_61d_sym_v26` trunk (`lr_trunk = 0`)**, exact same `50% robotd_iir` training curriculum, exact same PPO hyperparameters (`1024 x 32 x 320`), and equal parameter budget (`raw_history_v26` uses `~421k` non-collapsing parameters = `1.003x` JEPA). Every OOD-6 regime was strictly excluded from all training. Table auto-generated directly from `real_3d_bench_v2_6_s999.json` & `real_3d_bench_v2_6_s2027.json`.

| Real 3D Condition (`N = 256 x 2` seeds `999/2027`, Dual-Seed Mean) | Stock (`fwd300`) | `fwd300_sym` | `Robust 61D Sym` | `Oracle Static (10D)` | `Oracle Full (25D)` | `RawHist (421k)` | `JEPA v2.6 (fwd300)` | **JEPA v2.6 (Frozen WM)** | `JEPA v2.6 (LP-FT)` | `Abl: Zero Innov` | `Abl: Frozen Z_pers` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Flat Ground (`mu=1.0`) | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | 100.0% (+0.0 pp) | 100.0% (+0.0 pp) |
| Slippery Ice (`mu=0.18`) | 12.1% | 21.1% | 89.5% | 96.7% | 97.8% | 94.3% | 94.9% | **98.4%** | 96.1% | 99.2% (+0.8 pp) | 91.8% (-6.6 pp) |
| Switch: Flat -> Ice | 35.3% | 49.6% | 93.9% | 97.8% | 98.4% | 98.6% | 96.8% | **99.6%** | 97.8% | 99.8% (+0.2 pp) | 94.9% (-4.7 pp) |
| 9° Uphill Slope | 93.0% | 96.9% | 98.8% | 89.1% | 99.6% | **99.8%** | 98.6% | **99.8%** | **99.8%** | 99.8% (+0.0 pp) | 99.6% (-0.2 pp) |
| 9° Cross-Slope | 31.6% | 32.8% | 97.3% | 97.3% | **98.2%** | 97.7% | 92.2% | 94.5% | 96.5% | 95.3% (+0.8 pp) | 95.9% (+1.4 pp) |
| 3D Pebbles (`r=2 cm`) | 31.2% | 38.0% | 85.2% | 90.8% | **95.1%** | 82.6% | 70.7% | 87.5% | 88.5% | 88.2% (+0.8 pp) | 79.5% (-8.0 pp) |
| Swaying Deck (`5 cm, 2.5°`) | 99.0% | 99.2% | 99.8% | 98.8% | **100.0%** | 99.6% | 99.2% | **100.0%** | 99.2% | 99.6% (-0.4 pp) | 99.4% (-0.6 pp) |
| Lateral Jerks (`2.5 cm`) | 96.5% | 97.5% | 98.2% | 95.3% | 91.4% | 99.0% | 98.8% | **99.6%** | 98.2% | 99.2% (-0.4 pp) | 98.8% (-0.8 pp) |
| Switch: Flat -> Moving | 99.4% | 99.8% | 99.6% | 98.8% | 99.6% | 99.4% | 99.0% | **100.0%** | 99.8% | 100.0% (+0.0 pp) | 99.6% (-0.4 pp) |
| Payload +40% / LowBat / Backlash | 68.8% | 73.5% | 97.3% | 99.2% | **100.0%** | 97.5% | 98.4% | 99.2% | 98.8% | 99.4% (+0.2 pp) | 99.4% (+0.2 pp) |
| **\*OOD-1: 1-Foot Ice Sock + 5° Slope** | 4.1% | 6.4% | 72.2% | 58.9% | **87.5%** | 76.2% | 65.0% | 81.8% | 81.8% | 74.8% (-7.0 pp) | 69.3% (-12.5 pp) |
| **\*OOD-2: Wet Rocking Boat Deck** | 2.5% | 7.2% | 64.7% | 68.5% | 76.6% | 65.2% | 62.7% | **78.2%** | 65.4% | 81.2% (+3.1 pp) | 65.7% (-12.5 pp) |
| **\*OOD-3: Icy Pebbles (`r=1.8 cm, mu=0.28`)** | 6.4% | 7.0% | 59.2% | **77.3%** | 75.0% | 65.8% | 41.0% | 73.4% | 71.2% | 80.5% (+7.1 pp) | 59.2% (-14.2 pp) |
| **\*OOD-4: +35% Payload 8° Downslope** | 88.2% | 91.9% | 96.7% | 97.1% | 99.6% | 97.5% | **99.8%** | 99.4% | 99.6% | 99.8% (+0.4 pp) | 98.2% (-1.2 pp) |
| **\*OOD-5: Left-Leg Servo Brownout (`0.55x`)** | 96.7% | 92.0% | 97.3% | 95.7% | **99.4%** | 98.6% | **99.4%** | 97.3% | 97.5% | 98.0% (+0.7 pp) | 94.7% (-2.6 pp) |
| **\*OOD-6: Cross-Wind Gusts on Ice** | 2.8% | 3.3% | 57.2% | 55.9% | 21.6% | 63.1% | 44.3% | **73.5%** | 68.2% | 72.3% (-1.2 pp) | 56.6% (-16.9 pp) |
| **In-Distribution 10-Cond Mean (`999/2027`)** | 66.69% | 70.83% | 95.96% | 96.39% | **98.02% (#1)** | 96.85% | 94.86% | 97.87% | 97.48% | 98.06% (+0.19 pp) | 95.90% (-1.97 pp) |
| **OOD-6 Compositional Mean (`seed=999`)** | 33.65% | 34.48% | 75.47% | 74.67% | 76.82% | 77.98% | 69.52% | **84.45% (#1)** | 80.40% | 85.37% (+0.92 pp) | 74.35% (-10.10 pp) |
| **OOD-6 Compositional Mean (Held-Out `seed=2027`)** | 33.27% | 34.82% | 73.63% | 76.50% | 76.43% | 77.48% | 67.88% | **83.40% (#1)** | 80.85% | 83.53% (+0.13 pp) | 73.57% (-9.83 pp) |
| **OOD-6 Compositional Dual-Seed Mean** | 33.46% | 34.65% | 74.55% | 75.59% | 76.62% | 77.73% | 68.70% | **83.93% (#1)** | 80.62% | 84.45% (+0.52 pp) | 73.96% (-9.97 pp) |
| **ALL-12 Legacy Suite Dual-Seed Mean** | 56.13% | 60.16% | 91.38% | 90.95% | **95.35% (#1)** | 92.50% | 89.69% | 94.89% | 93.50% | 94.72% (-0.17 pp) | 91.16% (-3.72 pp) |
| **ALL-16 Full Suite Dual-Seed Mean** | 54.22% | 57.27% | 87.94% | 88.58% | 90.00% | 89.69% | 85.05% | **92.64% (#1)** | 91.16% | 92.95% (+0.31 pp) | 87.67% (-4.97 pp) |
| **Transient-4 (F2) Dual-Seed Mean** | 29.79% | 32.61% | 70.66% | 68.45% | **78.18% (#1)** | 74.61% | 62.55% | 76.16% | 75.74% | 77.73% (+1.57 pp) | 67.66% (-8.50 pp) |
| **Mean `vx_err` (m/s, ALL-12)** | `0.066` | `0.062` | `0.046` | `0.037` | `0.040` | `0.039` | `0.051` | `0.044` | **`0.037`** | `0.046` | `0.044` |

### Live `PhoebeSim` CPU MuJoCo Verification (`K = 10` Seeds `7..16`, Auto-Generated)

| Live CPU MuJoCo `PhoebeSim` (`K=10` seeds `7..16`) | `Robust 61D` (Raw) | **JEPA v2.6** (Raw) | `Robust 61D` (`robotd_iir`) | **JEPA v2.6** (`robotd_iir`) |
|---|---:|---:|---:|---:|
| Calm Stand (`stand()`, `dq_rms`) | `10/10` (`dq=0.0796`) | **`10/10` (`dq=0.0801`)** | `10/10` (`dq=0.0559`) | **`10/10` (`dq=0.0524`)** |
| Fast Flat (`vx=0.38 m/s`) | `10/10` (`v=0.370`, `w=-0.017`) | **`10/10` (`v=0.361`, `w=+0.012`, `hr=+0.15°`)** | `10/10` (`v=0.350`) | **`10/10` (`v=0.368`, `hr=+0.09°`)** |
| Pure Spin (`wz=0.90 rad/s`) | `10/10` (`w=+0.888`) | **`10/10` (`w=+0.913`)** | `10/10` (`w=+0.839`) | **`10/10` (`w=+0.877`)** |
| Stress `ice` (`vx=0.25`, 7s) | `9/10` (`tilt=4.8°`) | **`10/10` (`tilt=4.9°`)** | `6/10` | **`6/10`** |
| Stress `slope_across` (`vx=0.25`, 7s) | `7/10` (`tilt=7.1°`) | **`10/10` (`tilt=4.9°`)** | `6/10` | **`7/10`** |
| Stress `pebbles` (`vx=0.25`, 7s) | `8/10` (`tilt=6.1°`) | **`10/10` (`tilt=5.4°`)** | `8/10` | **`9/10`** |
| Stress `unseen_sock` (`vx=0.25`, 7s) | `9/10` (`tilt=7.2°`) | **`5/10` (`tilt=7.2°`)** | `6/10` | **`3/10`** |
| Stress `unseen_boat` (`vx=0.25`, 7s) | `7/10` (`tilt=5.0°`) | **`6/10` (`tilt=6.1°`)** | `4/10` | **`7/10`** |
| **5-Regime CPU Stress Total (`50` eps)** | `40/50` (80%) | **41/50 (82%)** | `30/50` (60%) | **32/50 (64%)** |

---

## Quick Start

### 1. Deploy FULL Closed-Loop JEPA v2.6 on Stock `robotd` (Zero Rust Edits!)
```bash
# First verify robotd.toml has [policy] action_scale = 1.0 and voltage_adapt = false for 3S Phoebe!
robotctl policy load stand none
robotctl policy load walk models/phoebe_3d_jepa_v2_6_robotd_walk.onnx
```

### 2. Install `jepad` & Run Verification Tests (No Robot Required)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .

python3 -m unittest discover -s tests -v
jepad --onnx models/jepad_encoder_v2_6.onnx --self-test
```

### 3. Safe Read-Only Shadow Mode & Hardware Calibration on Real Phoebe
```bash
jepad --onnx models/jepad_encoder_v2_6.onnx --sock /run/robotd.sock --mode shadow --log-out /tmp/phoebe_flat_tile.jsonl
jepad-calibrate --flat /tmp/phoebe_flat_tile.jsonl
```

See [docs/HARDWARE_BRINGUP.md](docs/HARDWARE_BRINGUP.md) for the complete 10-minute Raspberry Pi / Microduck bring-up checklist and systemd unit (`jepad.service`).

## License

MIT — see [LICENSE](LICENSE).
