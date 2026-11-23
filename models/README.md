# Bundled Reference ONNX Models (Example Build: Phoebe)

This folder ships a ready-to-run CPU-only (`1-thread ONNX Runtime`) example bundle (`3.61 MB` total) trained for **Phoebe** — a custom 14-DOF Microduck build using HL-2915 servos on a 3S battery (`10.5–12.6 V`), running stock `robotd` (API v68).

| File | Size | 1-Thread CPU | Role |
|---|---:|---:|---|
| `phoebe_3d_jepa_v2_6_robotd_walk.onnx` | `2.63 MB` | **`~0.62 ms/tick`** | **Drop-in adaptive walking policy for `robotd`** — plugs straight into `robotd`'s recurrent `(obs, h_in, c_in) -> (actions, h_out, c_out)` slot with zero Rust/firmware edits. Leaves calm standing, head joints, and fallen get-up identical to the base policy. |
| `jepad_encoder_v2_6.onnx` | `0.98 MB` | **`~0.43 ms/tick`** | **Slim proprioceptive world-model encoder for `jepad`** — runs alongside any walking policy for shadow telemetry, floor calibration, or active slip/fall velocity braking. |

## Important Notes for Builders

- **Different servos or body?** Do **not** deploy Phoebe's HL-2915 weights directly onto a stock Dynamixel XL330 Microduck or an STS3215 build — servo torque, gear backlash, and weight distribution differ significantly. Use this bundle for offline testing (`jepad --self-test`) and train/export a matching pair from your own robot's MuJoCo config and base walk policy.
- **3S `robotd.toml` check (Phoebe example):** Upstream `robotd` defaults to 2S Microduck scaling (`action_scale = 0.9`, `voltage_adapt = true` around `7.4 V`), which silently shrinks actions by ~30% on a 3S bus. For 3S HL-2915 builds, set `action_scale = 1.0`, `voltage_adapt = false`, and run `robotctl policy load stand none` before loading the adaptive walk policy. See [docs/HARDWARE_BRINGUP.md](../docs/HARDWARE_BRINGUP.md).
