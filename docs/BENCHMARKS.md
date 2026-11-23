# Benchmarks & Ablation Study (Reference Build: Phoebe)

This document collects the detailed simulation benchmarks and controlled ablation tables for the bundled **Phoebe** reference build (a custom 14-DOF Microduck variant with HL-2915 servos, 3S 10.5–12.6 V bus, BAM M4 actuator model, and 61-D `velstand` observation contract).

> **Note for builders:** These numbers measure the proprioceptive world-model approach on one specific robot configuration (`Phoebe`). Your exact numbers will depend on your robot's servos, mass distribution, and base walking policy.

---

## 1. Dual-Seed 3D MuJoCo Stress & OOD Suite (`N = 256 x 2` Eval Seeds `999` & `2027`)

All adaptive arms except `JEPA (fwd300)` (which intentionally wraps stock `fwd300_100` to test plug-and-play transfer) share the exact same frozen symmetric base trunk (`robust_61d_sym_v26`, `lr_trunk = 0`), the same `50% robotd_iir` training curriculum, identical slow-path smoothing (`alpha = 0.14`), matched active inference parameter count (`raw_history`: `612.1k` vs `jepa`: `615.8k`, `0.994x`), and identical PPO hyperparameters (`1` training seed `seed = 0`; `±2 pp` training-seed variance applies). Table 1 was evaluated **unclamped** (`residual_clamp = 0.0`, matching Stage-3 training); the hard `±0.35 rad` per-joint leg cap is applied at Stage-5 ONNX export and evaluated in Table 2 (`PhoebeSim`). Every `OOD-*` scenario was strictly excluded from all training.

> **Ablation footnote (`Abl: Frozen Z_pers` & `Abl: Swap All`):** In the recorded `s999/s2027` runs below, `swap_persist` replaced raw `Z_persist` with static `z_pf` and `swap_all` zeroed raw `Z_dyn` *before* command-conditioned flat baseline subtraction (`slow_cmd_0 + phi @ slow_cmd_W`), injecting a residual `~1.6σ` centering offset at `0.22 m/s` rather than collapsing `delta` to `0.0` (`robust_61d_sym_v26`). Post-centering ablation zeroing has since been fixed in `train_v2_6_control.py` for future benchmarks. Note also that `Abl: Zero Innov` (`77.33%` OOD-6 vs `77.24%`) confirms closed-loop GPU survival is driven primarily by `(Z_persist, Z_dyn, gait-phase fast_head)`, whereas causal innovation's main proven value is `~4.4×` scalar anomaly detection in `jepad --mode reflex` and offline zero-reward sensor calibration (Table 2 evaluates the full exported JEPA policy under hardware-IIR CPU MuJoCo stress without a separate `Zero Innov` arm).

| Real 3D Condition (`N = 256 x 2` seeds `999/2027`, Dual-Seed Mean) | Stock (`fwd300`) | `fwd300_sym` | `Robust 61D Sym` | `Oracle Static (10D)` | `Oracle Full (25D)` | `RawHist (612k)` | `JEPA (fwd300)` | `JEPA (Frozen WM)` | **JEPA (LP-FT + L_jepa)** | `Abl: Zero Innov` | `Abl: Frozen Z_pers` | `Abl: Swap All` |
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
| **In-Distribution 10-Cond Mean** | 67.47% | 70.88% | 96.15% | 97.62% | **98.28% (#1)** | 97.89% | 95.25% | 97.10% | 97.80% | 97.65% (-0.15 pp) | 97.07% (-0.73 pp) | 96.89% (-0.91 pp) |
| **OOD-6 Compositional Mean** | 33.06% | 34.17% | 67.36% | 80.85% | **83.75% (#1)** | 75.94% | 66.18% | 74.57% | 77.24% | 77.33% (+0.09 pp) | 76.00% (-1.24 pp) | 75.21% (-2.03 pp) |
| **ALL-16 Full Suite Mean** | 54.56% | 57.11% | 85.35% | 91.33% | **92.83% (#1)** | 89.66% | 84.34% | 88.65% | 90.09% | 90.03% (-0.06 pp) | 89.16% (-0.93 pp) | 88.76% (-1.33 pp) |
| **Transient-4 Mid-Stride Mean** | 31.30% | 34.19% | 63.51% | 72.19% | **80.78% (#1)** | 77.39% | 67.25% | 74.47% | 76.95% | 76.52% (-0.44 pp) | 74.16% (-2.79 pp) | 71.53% (-5.42 pp) |
| **Mean `vx_err` (m/s, ALL-12)** | `0.066` | `0.065` | `0.049` | `0.035` | `0.035` | **`0.031`** | `0.046` | `0.038` | `0.033` | `0.033` | `0.053` | `0.054` |

---

## 2. Independent CPU MuJoCo Verification (`PhoebeSim`, `K = 10` Seeds `7..16`)

Tested in an independent single-threaded CPU MuJoCo simulator with full actuator backlash, command delay, and hardware `robotd` action IIR smoothing (`legs = 0.7`, `head = 0.5`):

| CPU MuJoCo Scenario (`K = 10` seeds) | `Robust 61D` (Raw) | `RawHist` (Raw) | **JEPA** (Raw) | `Robust 61D` (`IIR`) | `RawHist` (`IIR`) | **JEPA** (`IIR`) |
|---|---:|---:|---:|---:|---:|---:|
| Calm Stand (`stand()`, `dq_rms`) | `10/10` (`0.0733`) | `10/10` (`0.0733`) | **`10/10` (`0.0733`)** | `10/10` (`0.0551`) | `10/10` (`0.0551`) | **`10/10` (`0.0551`)** |
| Fast Flat (`vx = 0.38 m/s`) | `10/10` (`0.364`) | `10/10` (`0.369`) | **`10/10` (`0.358`)** | `10/10` (`0.341`) | `10/10` (`0.347`) | **`10/10` (`0.364`)** |
| Reverse Flat (`vx = -0.25 m/s`) | `10/10` (`-0.177`) | `10/10` (`-0.178`) | **`10/10` (`-0.105`)** | `10/10` (`-0.159`) | `10/10` (`-0.166`) | **`10/10` (`-0.106`)** |
| Pure Spin (`wz = 0.90 rad/s`) | `10/10` (`+0.988`) | `10/10` (`+1.011`) | **`10/10` (`+0.810`)** | `10/10` (`+0.943`) | `10/10` (`+0.942`) | **`10/10` (`+0.874`)** |
| Prone Self-Righting (`4` poses) | `4/4` | — | **`4/4`** | `4/4` | — | **`4/4`** |
| Stress `ice` (`vx = 0.25`, 8s) | `3/10` | `8/10` | **`8/10`** | `4/10` | `6/10` | **`8/10`** |
| Stress `slope_across` (`vx = 0.25`, 8s) | `9/10` | `10/10` | **`10/10`** | `9/10` | `9/10` | **`10/10`** |
| Stress `pebbles` (`vx = 0.25`, 8s) | `8/10` | `10/10` | **`10/10`** | `9/10` | `9/10` | **`10/10`** |
| Stress `unseen_sock` (`vx = 0.25`, 8s) | `5/10` | `8/10` | **`8/10`** | `1/10` | `6/10` | **`9/10`** |
| Stress `unseen_boat` (`vx = 0.25`, 8s) | `8/10` | `6/10` | **`8/10`** | `4/10` | `4/10` | **`9/10`** |
| **5-Regime CPU Stress Total (`50` eps)** | `33/50` (66%) | `42/50` (84%) | **44/50 (88%)** | `27/50` (54%) | `34/50` (68%) | **46/50 (92%)** |

---

## 3. CPU Runtime & Algebraic Safety Verification

- **Closed-loop policy ONNX:** `2.63 MB`, **`0.622 ms/tick`** on 1 CPU thread (`3.1%` of the 20 ms 50 Hz loop budget).
- **Read-only encoder sidecar ONNX:** `0.98 MB`, **`0.428 ms/tick`** on 1 CPU thread (`2.1%` of the 20 ms 50 Hz loop budget).
- **Exact algebraic invariants verified in ONNX Runtime:**
  - Calm standing parity vs base policy: `0.00e+00`
  - Prone self-righting parity vs base policy: `0.00e+00`
  - Head joint isolation `[5:9]`: `0.00e+00`
  - Left/right sagittal mirror equivariance: `1.61e-06`
  - PyTorch vs ONNX numerical parity: `1.05e-05`
