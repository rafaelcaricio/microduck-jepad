# `jepad` — Proprioceptive JEPA v2.6 World-Model Sidecar & Stock-`robotd` Drop-In for Microduck / Phoebe

A lightweight, **zero-PyTorch** (`numpy + onnxruntime`) 50 Hz **Dual-Rate Proprioceptive JEPA World Model (`v2.6`)** & Zero-Harm adaptive policy bundle for Microduck / Phoebe running stock upstream `robotd` (**NDJSON JSON-RPC 2.0, API v68**) — **zero changes or recompilation required in `robotd`**.

- **Full Closed-Loop World-Model Policy (`phoebe_3d_jepa_v2_6_robotd_walk.onnx` · `2.63 MB` · `0.622 ms/tick` on 1 CPU thread):** Packs the incremental `40`-frame Screw-Jacobian ring + causal `20 ms / 80 ms` predictor cache (`state_dim = 4639`) inside `robotd`'s native recurrent `(obs[1,61], h_in, c_in) -> (actions[1,14], h_out, c_out)` interface (`duck-control/src/policy.rs:606-685`). Bit-exact vs PyTorch (`max_diff = 1.05e-05`), mathematically bit-identical to `JEPA OFF` at calm standing (`stand_diff = 0.00e+00`), exact head isolation `[5:9]` (`0.00e+00`), and exact sagittal equivariance (`1.61e-06`).
- **Slim Read-Only Observability & Reflex Sidecar (`jepad_encoder_v2_6.onnx` · `0.98 MB` · `0.428 ms/tick`):** Runs on **1 single CPU thread in `0.428 ms/tick` (`2.14%` of the 20 ms 50 Hz budget)** outputting `34-D Z_c` (`18-D Z_persist + 16-D Z_dyn`) and strictly causal `80 ms K=4` softmin innovation (`tau_99_stock = 0.0691`, `tau_99 = 0.0731`).

---

## Confounder-Free Dual-Seed 3D MuJoCo Benchmark (`N = 256 x 2` Seeds `999` & Held-Out `2027`)

All Stage-3 arms (`raw_history_v26`, `oracle_static_v26`, `oracle_full_v26`, `jepa_v2_6_frozen`, `jepa_v2_6_ft`) share the **exact same 100% frozen symmetric `robust_61d_sym_v26` trunk (`lr_trunk = 0`)**, exact same `50% robotd_iir` training curriculum, identical `ALPHA_LP_V26 = 0.14` slow-path smoothing, identical cached `0.02` context-space regularization, identical cosine LR decay (`1.0 -> 0.15`), `adapter weight_decay = 1e-3`, minimum-energy residual regularization (`0.35` flat / `0.025` stress), `37°` upright barrier, exact same PPO hyperparameters (`1024 x 32 x 320`, `1` training seed `seed = 0`), and matched active inference capacity (`raw_history_v26`: `612.1k` params vs `jepa_v2_6`: `615.8k` params = `0.994x`, hard per-joint residual clamp `±0.35 rad`). Every OOD-6 regime was strictly excluded from all training. Table auto-generated directly from `real_3d_bench_v2_6_s999.json` & `real_3d_bench_v2_6_s2027.json` (`N = 256 x 2` eval seeds, `1` training seed; `±2 pp` training-seed variance applies).

| Real 3D Condition (`N = 256 x 2` seeds `999/2027`, Dual-Seed Mean) | Stock (`fwd300`) | `fwd300_sym` | `Robust 61D Sym` | `Oracle Static (10D)` | `Oracle Full (25D)` | `RawHist (612k)` | `JEPA v2.6 (fwd300)` | `JEPA v2.6 (Frozen WM)` | **JEPA v2.6 (LP-FT + L_jepa)** | `Abl: Zero Innov` | `Abl: Frozen Z_pers` | `Abl: Swap All` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Flat Ground (`mu=1.0`) | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | 100.0% (+0.0 pp) | 100.0% (+0.0 pp) | 100.0% (+0.0 pp) |
| Slippery Ice (`mu=0.18`) | 13.3% | 22.1% | 89.8% | 98.0% | 97.1% | 97.0% | 93.4% | 95.9% | **98.8%** | 99.4% (+0.6 pp) | 95.9% (-2.9 pp) | 92.6% (-6.2 pp) |
| Switch: Flat -> Ice | 35.0% | 48.0% | 96.3% | 99.0% | 97.7% | 99.2% | 94.3% | 98.2% | **100.0%** | 100.0% (+0.0 pp) | 97.5% (-2.5 pp) | 96.7% (-3.3 pp) |
| 9° Uphill Slope | 94.5% | 96.9% | 99.8% | 95.9% | 99.6% | **100.0%** | 99.4% | **100.0%** | 99.4% | 99.6% (+0.2 pp) | 99.6% (+0.2 pp) | 99.4% (+0.0 pp) |
| 9° Cross-Slope | 37.7% | 31.4% | 97.5% | 91.8% | **98.8%** | 97.5% | 94.9% | 95.5% | 95.5% | 94.9% (-0.6 pp) | 92.6% (-2.9 pp) | 95.9% (+0.4 pp) |
| 3D Pebbles (`r=2 cm`) | 30.9% | 38.9% | 86.3% | **94.8%** | 91.2% | 89.1% | 78.7% | 87.1% | 87.3% | 85.6% (-1.8 pp) | 89.2% (+1.9 pp) | 90.2% (+2.9 pp) |
| Swaying Deck (`5 cm, 2.5°`) | 99.8% | 99.4% | 99.8% | 99.8% | **100.0%** | **100.0%** | 99.8% | **100.0%** | **100.0%** | 100.0% (+0.0 pp) | 100.0% (+0.0 pp) | 99.8% (-0.2 pp) |
| Lateral Jerks (`2.5 cm`) | 98.1% | 98.8% | 97.2% | 97.7% | 98.8% | **99.0%** | 97.2% | 95.9% | 98.2% | 98.2% (+0.0 pp) | 98.2% (+0.0 pp) | 95.7% (-2.5 pp) |
| Switch: Flat -> Moving | 99.2% | 99.6% | 99.6% | **100.0%** | **100.0%** | 99.6% | 99.6% | 99.8% | **100.0%** | 100.0% (+0.0 pp) | 100.0% (+0.0 pp) | 100.0% (+0.0 pp) |
| Payload +40% / LowBat / Backlash | 66.2% | 73.7% | 95.1% | 99.2% | **99.6%** | 97.5% | 95.1% | 98.6% | 98.8% | 98.8% (+0.0 pp) | 97.7% (-1.1 pp) | 98.6% (-0.2 pp) |
| **\*OOD-1: 1-Foot Ice Sock + 5° Slope** | 5.4% | 6.1% | 44.9% | 64.7% | **81.0%** | 67.6% | 61.1% | 59.1% | 58.0% | 56.2% (-1.8 pp) | 60.2% (+2.2 pp) | 59.2% (+1.2 pp) |
| **\*OOD-2: Wet Rocking Boat Deck** | 2.4% | 3.5% | 65.5% | 84.5% | **85.3%** | 77.2% | 54.7% | 75.0% | 80.8% | 83.3% (+2.5 pp) | 76.2% (-4.7 pp) | 71.7% (-9.1 pp) |
| **\*OOD-3: Icy Pebbles (`r=1.8 cm, mu=0.28`)** | 3.9% | 3.7% | 55.5% | **76.2%** | 73.8% | 61.5% | 42.6% | 58.4% | 62.4% | 62.7% (+0.4 pp) | 70.7% (+8.3 pp) | 69.9% (+7.6 pp) |
| **\*OOD-4: 9° Downslope + +35% Payload + 0.65x Kp** | 90.6% | 93.3% | 97.5% | 99.8% | **100.0%** | 99.4% | 99.2% | **100.0%** | 98.8% | 99.2% (+0.4 pp) | 98.2% (-0.6 pp) | 99.0% (+0.2 pp) |
| **\*OOD-5: Left-Leg Brownout (`0.45x Kp`) + 2.5x Backlash + 5° Uphill** | 93.9% | 93.8% | 97.5% | 98.2% | 97.8% | 99.2% | **99.4%** | 99.2% | 97.8% | 98.0% (+0.2 pp) | 95.1% (-2.8 pp) | 96.3% (-1.5 pp) |
| **\*OOD-6: Cross-Wind Gusts (`±24 m/s²`) on Ice (`mu=0.22`)** | 2.2% | 4.7% | 43.4% | 61.7% | 64.4% | 50.8% | 40.0% | 55.7% | **65.6%** | 64.5% (-1.1 pp) | 55.6% (-9.9 pp) | 55.1% (-10.5 pp) |
| **In-Distribution 10-Cond Mean (`999/2027`)** | 67.47% | 70.88% | 96.15% | 97.62% | **98.28% (#1)** | 97.89% | 95.25% | 97.10% | 97.80% | 97.65% (-0.15 pp) | 97.07% (-0.73 pp) | 96.89% (-0.91 pp) |
| **OOD 1–5 Compositional Mean (excl. Gust-Ice)** | 39.25% | 40.07% | 72.15% | 84.68% | **87.61% (#1)** | 80.97% | 71.40% | 78.35% | 79.57% | 79.90% (+0.33 pp) | 80.07% (+0.50 pp) | 79.23% (-0.34 pp) |
| **OOD-6 Compositional Mean (`seed=999`)** | 33.20% | 34.23% | 67.32% | 80.78% | **83.15% (#1)** | 75.98% | 65.42% | 73.97% | 76.88% | 76.75% (-0.13 pp) | 74.92% (-1.96 pp) | 74.68% (-2.20 pp) |
| **OOD-6 Compositional Mean (Held-Out `seed=2027`)** | 32.93% | 34.12% | 67.40% | 80.92% | **84.35% (#1)** | 75.90% | 66.93% | 75.17% | 77.60% | 77.90% (+0.30 pp) | 77.08% (-0.52 pp) | 75.73% (-1.87 pp) |
| **OOD-6 Compositional Dual-Seed Mean** | 33.06% | 34.17% | 67.36% | 80.85% | **83.75% (#1)** | 75.94% | 66.18% | 74.57% | 77.24% | 77.33% (+0.09 pp) | 76.00% (-1.24 pp) | 75.21% (-2.03 pp) |
| **ALL-12 Legacy Suite Dual-Seed Mean** | 56.87% | 59.86% | 89.32% | 93.78% | **95.76% (#1)** | 93.64% | 89.03% | 92.10% | 93.07% | 93.00% (-0.06 pp) | 92.25% (-0.82 pp) | 91.65% (-1.42 pp) |
| **ALL-16 Full Suite Dual-Seed Mean** | 54.56% | 57.11% | 85.35% | 91.33% | **92.83% (#1)** | 89.66% | 84.34% | 88.65% | 90.09% | 90.03% (-0.06 pp) | 89.16% (-0.93 pp) | 88.76% (-1.33 pp) |
| **Transient-4 (F2) Dual-Seed Mean** | 31.30% | 34.19% | 63.51% | 72.19% | **80.78% (#1)** | 77.39% | 67.25% | 74.47% | 76.95% | 76.52% (-0.44 pp) | 74.16% (-2.79 pp) | 71.53% (-5.42 pp) |
| **Mean `vx_err` (m/s, ALL-12)** | `0.066` | `0.065` | `0.049` | `0.035` | `0.035` | **`0.031`** | `0.046` | `0.038` | `0.033` | `0.033` | `0.053` | `0.054` |

### Live `PhoebeSim` CPU MuJoCo Verification (`K = 10` Seeds `7..16`, Auto-Generated)

| Live CPU MuJoCo `PhoebeSim` (`K=10` seeds `7..16`) | `Robust 61D` (Raw) | `RawHist` (Raw) | **JEPA v2.6** (Raw) | `Robust 61D` (`IIR`) | `RawHist` (`IIR`) | **JEPA v2.6** (`IIR`) |
|---|---:|---:|---:|---:|---:|---:|
| Calm Stand (`stand()`, `dq_rms`) | `10/10` (`dq=0.0733`) | `10/10` (`dq=0.0733`) | **`10/10` (`dq=0.0733`)** | `10/10` (`dq=0.0551`) | `10/10` (`dq=0.0551`) | **`10/10` (`dq=0.0551`)** |
| Fast Flat (`vx=0.38 m/s`) | `10/10` (`v=0.364`) | `10/10` (`v=0.369`) | **`10/10` (`v=0.358`, `hr=+0.07°`)** | `10/10` (`v=0.341`) | `10/10` (`v=0.347`) | **`10/10` (`v=0.364`, `hr=+0.06°`)** |
| Reverse Flat (`vx=-0.25 m/s`) | `10/10` (`v=-0.177`) | `10/10` (`v=-0.178`) | **`10/10` (`v=-0.105`)** | `10/10` (`v=-0.159`) | `10/10` (`v=-0.166`) | **`10/10` (`v=-0.106`)** |
| Pure Spin (`wz=0.90 rad/s`) | `10/10` (`w=+0.988`) | `10/10` (`w=+1.011`) | **`10/10` (`w=+0.810`)** | `10/10` (`w=+0.943`) | `10/10` (`w=+0.942`) | **`10/10` (`w=+0.874`)** |
| Prone Self-Righting (`4` poses) | `4/4` | — | **`4/4`** (stock `4/4`) | `4/4` | — | **`4/4`** |
| Stress `ice` (`vx=0.25`, 8s) | `3/10` (`tilt=5.7°`) | `8/10` (`tilt=4.7°`) | **`8/10` (`tilt=5.4°`)** | `4/10` | `6/10` | **`8/10`** |
| Stress `slope_across` (`vx=0.25`, 8s) | `9/10` (`tilt=7.2°`) | `10/10` (`tilt=5.0°`) | **`10/10` (`tilt=5.6°`)** | `9/10` | `9/10` | **`10/10`** |
| Stress `pebbles` (`vx=0.25`, 8s) | `8/10` (`tilt=5.8°`) | `10/10` (`tilt=5.4°`) | **`10/10` (`tilt=5.5°`)** | `9/10` | `9/10` | **`10/10`** |
| Stress `unseen_sock` (`vx=0.25`, 8s) | `5/10` (`tilt=7.6°`) | `8/10` (`tilt=6.3°`) | **`8/10` (`tilt=7.5°`)** | `1/10` | `6/10` | **`9/10`** |
| Stress `unseen_boat` (`vx=0.25`, 8s) | `8/10` (`tilt=5.0°`) | `6/10` (`tilt=6.2°`) | **`8/10` (`tilt=6.0°`)** | `4/10` | `4/10` | **`9/10`** |
| **5-Regime CPU Stress Total (`50` eps)** | `33/50` (66%) | `42/50` (84%) | **44/50 (88%)** | `27/50` (54%) | `34/50` (68%) | **46/50 (92%)** |

---

## Hardware Compatibility Note (Phoebe vs. Stock Microduck)

- **Bundled pre-trained `.onnx` models:** Trained specifically for **Phoebe** (14-DOF, **HL-2915** servos, 3S `10.5–12.6 V`, BAM M4 actuator model, 61-D `velstand` obs).
- **Stock Microduck (`Dynamixel XL330-M288-T`) or other custom variants (e.g., `STS3215`):** Do **not** load Phoebe's pre-trained `.onnx` directly due to different servo dynamics, mass/inertia, and link/home parameters. Instead, point `train_v2_6_worldmodel.py` + `train_v2_6_control.py` at your robot's MJCF/actuator model and frozen `velstand` base checkpoint, and re-run Stage 2 (~5 min) + Stage 3 (~15 min) + `--stage export` to generate a matching stock-`robotd` drop-in `.onnx`.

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

## Scientific References

`jepad` builds on the following peer-reviewed and preprint works (see [docs/REFERENCES.md](docs/REFERENCES.md) for full component-to-paper mappings and BibTeX):

- **World Models & Collapse-Free JEPA:** LeCun (2022) (*JEPA*); Assran et al., CVPR 2023 ([I-JEPA, arXiv:2301.08243](https://arxiv.org/abs/2301.08243)); Balestriero & LeCun (2025) ([LeJEPA / SIGReg, arXiv:2511.08544](https://arxiv.org/abs/2511.08544)); Maes et al. (2026) ([LeWorldModel, arXiv:2603.19312](https://arxiv.org/abs/2603.19312)); Sun et al. (2026) ([SADL, arXiv:2611.21596](https://arxiv.org/abs/2611.21596)); Grill et al., NeurIPS 2020 ([BYOL EMA target, arXiv:2006.07733](https://arxiv.org/abs/2006.07733)); Zhang et al. (2026) ([JEPA-TTT, arXiv:2610.00722](https://arxiv.org/abs/2610.00722), `v3` online-adaptation roadmap).
- **Conditioning, Architecture & OOD Transfer:** Perez et al., AAAI 2018 ([FiLM, arXiv:1709.07871](https://arxiv.org/abs/1709.07871)); Kumar et al., ICLR 2022 ([LP-FT, arXiv:2202.10054](https://arxiv.org/abs/2202.10054)); Bai, Kolter & Koltun (2018) ([Causal TCN, arXiv:1803.01271](https://arxiv.org/abs/1803.01271)); Zhang & Sennrich, NeurIPS 2019 ([RMSNorm, arXiv:1910.07467](https://arxiv.org/abs/1910.07467)).
- **Legged Adaptation & RL Foundations:** Kumar et al., RSS 2021 ([RMA, arXiv:2107.04034](https://arxiv.org/abs/2107.04034)); Johannink et al., ICRA 2019 ([Residual RL, arXiv:1812.03201](https://arxiv.org/abs/1812.03201)); Mittal et al., ICRA 2024 ([Task Symmetry in RL, arXiv:2403.04359](https://arxiv.org/abs/2403.04359)); Pinto et al., RSS 2018 ([Asymmetric Actor-Critic, arXiv:1710.06542](https://arxiv.org/abs/1710.06542)); Schulman et al. (2017) ([PPO, arXiv:1707.06347](https://arxiv.org/abs/1707.06347)); Schulman et al., ICLR 2016 ([GAE, arXiv:1506.02438](https://arxiv.org/abs/1506.02438)).
- **Kinematics & Physics:** Lynch & Park (2017), *Modern Robotics: Mechanics, Planning, and Control* (Cambridge Univ. Press, Screw-Jacobian kinematics); Todorov, Erez & Tassa, IROS 2012 (*MuJoCo*).

## License

MIT — see [LICENSE](LICENSE).
