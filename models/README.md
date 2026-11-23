# Exported CPU ONNX Models (`v2.6` Dual-Rate Proprioceptive JEPA World Model — Dual-Seed `92.64%` ALL-16 / `83.93%` OOD-6!)

This folder ships the verified CPU-only (`1-thread ORT`) incremental-ring ONNX bundle (`3.61 MB` total) for stock Microduck / Phoebe (`robotd` API v68).

| File | Size | 1-Thread CPU p50 | Role |
|---|---:|---:|---|
| `phoebe_3d_jepa_v2_6_robotd_walk.onnx` | `2.63 MB` | **`0.631 ms`** | **Stock-`robotd` Drop-In Full Closed-Loop World-Model Policy** — exact `duck-control/src/policy.rs:606-685` `(obs[1,61], h_in[1,1,4639], c_in[1,1,4639]) -> (actions[1,14], h_out[1,1,4639], c_out[1,1,4639])` contract. Bit-exact vs PyTorch (`max_diff=9.30e-06`), exact calm-stand parity (`stand_diff=0.00e+00`), exact head isolation `[5:9]` (`0.00e+00`), and exact sagittal equivariance (`3.81e-06`). Runs Screw-Jacobian FK on `T=1` new frame/tick! |
| `jepad_encoder_v2_6.onnx` | `0.98 MB` | **`0.424 ms`** | **Slim Incremental-Ring World-Model Encoder for `jepad`** — strips the actor MLP; accepts `(obs[1,61], state_in[1,1,4484])` and outputs `z_c[1,34]` (`18-D Z_persist + 16-D Z_dyn`), causal `80 ms K=4` surprise (`tau_99_stock = 0.1726`, `tau_99 = 0.2983`), Lyapunov risk `u_lyap[1]`, and `state_out`. Policy-agnostic (`obs[34:48] == a_{t-1}`). |

> **Important 3S Phoebe Hardware Note (`robotd.toml`):** Upstream `robotd` ignores ONNX `action_scale` metadata and defaults to `action_scale = 0.9` with `voltage_adapt = true` (`nominal_voltage = 7.4` clamped at `9.5 V` -> `-30%` action crush on Phoebe's 3S 11.1–12.6 V bus!), and wipes `h_in` if `[policy] stand` switches in at `<= 0.05 m/s`. Before loading `phoebe_3d_jepa_v2_6_robotd_walk.onnx` on real 3S Phoebe hardware, set `action_scale = 1.0`, `voltage_adapt = false`, and run `robotctl policy load stand none` (see [docs/HARDWARE_BRINGUP.md](../docs/HARDWARE_BRINGUP.md)).

Re-export all 4 ONNX graphs (including `phoebe_3d_robust_61d_sym_v26.onnx` and `phoebe_3d_jepa_v2_6_playground.onnx`) via:
```bash
python phoebe_adapt/mujoco3d/train_v2_6_control.py --stage export --arm jepa_v2_6_frozen
```
