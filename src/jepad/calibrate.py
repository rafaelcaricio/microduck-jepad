#!/usr/bin/env python3
"""jepad-calibrate — Shadow Telemetry Analyzer, L/R Symmetry Auditor & Floor Threshold Calibrator.

Inspects unlabeled `.jsonl` sessions recorded by `jepad --mode shadow --log-out` on real
Microduck-class hardware, verifies all 61 observation channels against healthy physical bounds,
audits L/R servo-encoder & bilateral `Z_persist` symmetry, optionally verifies empirical effective
`robotd` action scale against the loaded walk ONNX, computes hardware-calibrated `tau_99` &
`z_flat_ref` directly from logged `s_raw` (excluding warmup & picked-up ticks), and measures
unsupervised floor-cluster separability across multiple sessions.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_SIM_TAU99 = 0.0691  # Shipped v2.6 stock-walk fallback ONLY for legacy logs without `s_raw` or `tau_99`
LEG_JOINT_NAMES = ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")


@dataclass
class LoadedLog:
    obs: np.ndarray
    z_c: np.ndarray
    s_ratio: np.ndarray
    s_raw: np.ndarray | None
    tau_99: np.ndarray | None
    policy: list[str]
    warm: np.ndarray | None = None
    picked_up: np.ndarray | None = None


def load_log(path: Path) -> LoadedLog:
    obs_l, zc_l, sr_l, pol_l = [], [], [], []
    sraw_l, tau_l, warm_l, pick_l = [], [], [], []
    has_sraw = True
    has_tau = True
    has_warm = True
    has_pick = True
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "obs" not in d or "z_c" not in d:
                continue
            obs_l.append(d["obs"])
            zc_l.append(d["z_c"])
            sr_l.append(float(d.get("s_ratio", 0.0)))
            pol_l.append(str(d.get("policy", "")))
            if "s_raw" in d:
                sraw_l.append(float(d["s_raw"]))
            else:
                has_sraw = False
            if "tau_99" in d:
                tau_l.append(float(d["tau_99"]))
            else:
                has_tau = False
            if "warm" in d:
                warm_l.append(bool(d["warm"]))
            else:
                has_warm = False
            if "picked_up" in d:
                pick_l.append(bool(d["picked_up"]))
            else:
                has_pick = False
    if not obs_l:
        raise ValueError(f"No valid telemetry records found in {path}")
    return LoadedLog(
        obs=np.asarray(obs_l, dtype=np.float32),
        z_c=np.asarray(zc_l, dtype=np.float32),
        s_ratio=np.asarray(sr_l, dtype=np.float32),
        s_raw=np.asarray(sraw_l, dtype=np.float32) if has_sraw and len(sraw_l) == len(obs_l) else None,
        tau_99=np.asarray(tau_l, dtype=np.float32) if has_tau and len(tau_l) == len(obs_l) else None,
        policy=pol_l,
        warm=np.asarray(warm_l, dtype=bool) if has_warm and len(warm_l) == len(obs_l) else None,
        picked_up=np.asarray(pick_l, dtype=bool) if has_pick and len(pick_l) == len(obs_l) else None,
    )


def _walk_mask(log: LoadedLog, min_ticks: int = 25) -> np.ndarray:
    obs_f = log.obs
    mask = np.array(
        [(p == "walk") or (np.linalg.norm(obs_f[i, 48:51]) > 0.04) for i, p in enumerate(log.policy)],
        dtype=bool,
    )
    if log.picked_up is not None:
        mask &= ~log.picked_up
    if log.warm is not None:
        mask &= log.warm
    elif len(mask) > 40:
        mask[:40] = False
    if int(mask.sum()) < min_ticks:
        mask = np.ones(len(obs_f), dtype=bool)
        if log.picked_up is not None:
            mask &= ~log.picked_up
        if log.warm is not None:
            mask &= log.warm
        elif len(mask) > 40:
            mask[:40] = False
    return mask


def compute_calibration(
    log: LoadedLog,
    z_persist_dim: int = 18,
    fallback_sim_tau99: float = DEFAULT_SIM_TAU99,
) -> dict[str, float | int | str]:
    walk_mask = _walk_mask(log, min_ticks=25)
    if log.s_raw is not None:
        raw_surp = log.s_raw[walk_mask]
        source = "s_raw (exact)"
    elif log.tau_99 is not None:
        raw_surp = log.s_ratio[walk_mask] * log.tau_99[walk_mask]
        source = "s_ratio * logged tau_99 [WARN: EMA-smoothed approximation, underestimates raw q98!]"
    else:
        raw_surp = log.s_ratio[walk_mask] * float(fallback_sim_tau99)
        source = f"legacy s_ratio * {fallback_sim_tau99:.4f} [WARN: EMA-smoothed approximation!]"

    q50 = float(np.median(raw_surp))
    q98 = float(np.quantile(raw_surp, 0.98))
    rec_tau99 = q98 * 1.15
    z_ref = log.z_c[walk_mask, :z_persist_dim].mean(axis=0)
    return {
        "n_walk_ticks": int(walk_mask.sum()),
        "source": source,
        "q50": q50,
        "q98": q98,
        "rec_tau99": rec_tau99,
        "z_ref_norm": float(np.linalg.norm(z_ref)),
    }


def audit_channels(obs: np.ndarray, name: str) -> list[str]:
    n = len(obs)
    gyro_rms = float(np.sqrt(np.mean(obs[:, 0:3] ** 2)))
    grav_norm = float(np.mean(np.linalg.norm(obs[:, 3:6], axis=1)))
    grav_z_mean = float(np.mean(obs[:, 5]))
    q_std = float(np.mean(np.std(obs[:, 6:20], axis=0)))
    dq_rms = float(np.sqrt(np.mean(obs[:, 20:34] ** 2)))
    act_rms = float(np.sqrt(np.mean(obs[:, 34:48] ** 2)))
    cmd_max = float(np.max(np.linalg.norm(obs[:, 48:51], axis=1)))
    body_max = float(np.max(np.abs(obs[:, 55:61])))
    zero_joints = int(np.sum(np.std(obs[:, 6:20], axis=0) < 1e-6))

    print(f"=== Channel Audit: {name} (N={n} ticks = {n/50.0:.1f}s) ===")
    print(f"  IMU   : gyro_rms={gyro_rms:.3f} rad/s | |grav|={grav_norm:.3f} (expect ~1.00) | grav_z={grav_z_mean:+.3f} (expect ~-1.0)")
    print(f"  Joints: q_std={q_std:.3f} rad | dq_rms={dq_rms:.3f} rad/s | act_rms={act_rms:.3f} | dead_joints={zero_joints}/14")
    print(f"  Cmds  : max |twist|={cmd_max:.3f} | max |body_cmd|={body_max:.3f}")

    warnings = []
    if abs(grav_norm - 1.0) > 0.12 or grav_z_mean > -0.7:
        warnings.append("Gravity vector does not point near [0, 0, -1] — check IMU frame/sign!")
    if zero_joints >= 4:
        warnings.append(f"{zero_joints}/14 joints had zero variance — check robotd `joints` wire parsing!")
    if body_max > 0.6:
        warnings.append("Large obs[55:61] values detected — confirm obs[55:61] = [0,0,z,roll,pitch,0]!")
    if warnings:
        for w in warnings:
            print(f"  [WARN] {w}")
    else:
        print("  [OK] All 61 observation channels look physically healthy!")
    return warnings


def audit_lr_symmetry(log: LoadedLog) -> dict[str, Any]:
    """Audit bilateral L/R servo-encoder offset (`q_L + q_R`) and `Z_persist` leg-latent symmetry
    (`z_c[10:14]` vs `z_c[14:18]`) on upright straight walking (fallback: upright calm standing).
    """
    obs = log.obs
    upright = (-obs[:, 5]) > 0.85
    straight = upright & (obs[:, 48] > 0.08) & (np.abs(obs[:, 49]) < 0.05) & (np.abs(obs[:, 50]) < 0.10)
    if len(straight) > 40:
        straight[:40] = False
    mask = straight if int(straight.sum()) >= 20 else upright
    if len(mask) > 40 and int(mask[40:].sum()) >= 10:
        mask = mask.copy()
        mask[:40] = False
    if not np.any(mask):
        mask = np.ones(len(obs), dtype=bool)

    bias_5 = np.mean(obs[mask, 6:11] + obs[mask, 15:20], axis=0)
    worst_idx = int(np.argmax(np.abs(bias_5)))
    max_bias_rad = float(np.abs(bias_5[worst_idx]))
    max_bias_deg = math.degrees(max_bias_rad)

    leg_z_asym: float | None = None
    if log.z_c.shape[1] >= 18:
        z_l = log.z_c[mask, 10:14].mean(axis=0)
        z_r = log.z_c[mask, 14:18].mean(axis=0)
        leg_z_asym = float(np.linalg.norm(z_l - z_r))

    warnings: list[str] = []
    if max_bias_rad > 0.035:
        warnings.append(
            f"L/R servo encoder zero offset on {LEG_JOINT_NAMES[worst_idx]}: "
            f"{bias_5[worst_idx]:+.3f} rad ({math.degrees(float(bias_5[worst_idx])):+.2f} deg > 2.0 deg)"
        )
    if leg_z_asym is not None and leg_z_asym > 0.85:
        warnings.append(
            f"L/R Z_persist leg asymmetry ||z_L - z_R|| = {leg_z_asym:.2f} (> 0.85) — "
            "flat floor may read as asymmetric unseen_sock; verify servo encoder zeros!"
        )

    print(
        f"=== L/R Mirror Symmetry Audit ({int(mask.sum())} upright ticks) ===\n"
        f"  Joint q_L+q_R (deg): "
        + ", ".join(f"{n}={math.degrees(float(b)):+.2f}°" for n, b in zip(LEG_JOINT_NAMES, bias_5, strict=True))
    )
    if leg_z_asym is not None:
        print(f"  Z_persist ||z_L - z_R|| : {leg_z_asym:.3f} (warn > 0.85)")
    for w in warnings:
        print(f"  [WARN] {w}")
    if not warnings:
        print("  [OK] Bilateral L/R servo zeroing & Z_persist leg latents look symmetric!")
    return {
        "n_ticks": int(mask.sum()),
        "bias_rad": [round(float(x), 4) for x in bias_5],
        "max_bias_deg": round(max_bias_deg, 2),
        "worst_joint": LEG_JOINT_NAMES[worst_idx],
        "leg_z_asym": round(leg_z_asym, 4) if leg_z_asym is not None else None,
        "warnings": warnings,
    }


def audit_effective_action_scale(
    log: LoadedLog,
    walk_onnx: Path,
    logged_scale: float = 1.0,
) -> dict[str, Any]:
    """Empirically estimate `robotd`'s effective action scale by replaying `obs` through the loaded walk ONNX
    and fitting least-squares `s_eff` against the observed pre-IIR commands `obs[t+1, 34:48] * logged_scale`.
    Detects silent 3S `-30%` crush (`s_eff ~ 0.70`) even over forwarded sockets without `robotd.toml` access!
    """
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(walk_onnx), opts, providers=["CPUExecutionProvider"])
    in_meta = {i.name: i for i in sess.get_inputs()}
    meta = sess.get_modelmeta().custom_metadata_map or {}
    expected_scale = float(meta.get("action_scale", 1.0))

    obs = log.obs
    t_len = len(obs)
    if t_len < 10:
        raise ValueError("Need at least 10 ticks to audit effective action scale")

    stateful = "h_in" in in_meta and "c_in" in in_meta
    in0 = sess.get_inputs()[0].name
    h_st = c_st = None
    if stateful:
        sh = in_meta["h_in"].shape[-1]
        st_dim = int(sh) if isinstance(sh, int) and sh > 0 else int(meta.get("state_dim", 4639))
        h_st = np.zeros((1, 1, st_dim), dtype=np.float32)
        c_st = np.zeros((1, 1, st_dim), dtype=np.float32)

    preds = np.zeros((t_len - 1, 14), dtype=np.float32)
    prev_pred = np.zeros(14, dtype=np.float32)
    for t in range(t_len - 1):
        obs_in = obs[t : t + 1].copy()
        obs_in[0, 34:48] = prev_pred
        if stateful:
            act, h_st, c_st = sess.run(["actions", "h_out", "c_out"], {"obs": obs_in, "h_in": h_st, "c_in": c_st})
            preds[t] = act[0]
        else:
            preds[t] = sess.run(None, {in0: obs_in})[0][0]
        prev_pred = preds[t]

    wmask = _walk_mask(log, min_ticks=10)[:-1]
    y_obs = obs[1:, 34:48][wmask] * float(logged_scale)
    a_pred = preds[wmask]
    denom = float(np.sum(a_pred * a_pred))
    s_eff = float(np.sum(y_obs * a_pred) / max(1e-8, denom))

    warnings: list[str] = []
    if abs(s_eff - expected_scale) > 0.10:
        warnings.append(
            f"Empirical robotd effective action_scale={s_eff:.3f} deviates from ONNX expected {expected_scale:.3f} "
            "(~0.70 indicates 3S voltage_adapt=true / action_scale=0.9 crush in robotd.toml!)"
        )
    print(f"=== Empirical Walk-ONNX Action Scale Audit ({walk_onnx.name}) ===")
    print(f"  s_eff={s_eff:.3f} (expected {expected_scale:.3f} ± 0.10 across {int(wmask.sum())} ticks)")
    for w in warnings:
        print(f"  [WARN] {w}")
    if not warnings:
        print("  [OK] Empirical robotd action scale matches ONNX metadata!")
    return {
        "s_eff": round(s_eff, 4),
        "expected_scale": round(expected_scale, 4),
        "n_ticks": int(wmask.sum()),
        "warnings": warnings,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Audit shadow telemetry logs and calibrate hardware floor threshold (--tau99).")
    p.add_argument("--flat", type=Path, required=True, help="Nominal flat-floor walking .jsonl log")
    p.add_argument("--compare", type=Path, nargs="*", default=[], help="Optional extra floor logs (rug, ramp, slippery, etc.)")
    p.add_argument("--walk-onnx", type=Path, default=None, help="Optional walk ONNX to empirically verify robotd action_scale")
    p.add_argument("--logged-scale", type=float, default=1.0, help="action_scale used by jepad when recording the log (default 1.0)")
    p.add_argument("--z-persist-dim", type=int, default=18, help="Persistent context prefix dim (18 for v2.x)")
    p.add_argument("--sim-tau99", type=float, default=DEFAULT_SIM_TAU99, help="Fallback sim tau_99 ONLY for legacy logs without `s_raw`")
    args = p.parse_args()

    flat_log = load_log(args.flat)
    audit_channels(flat_log.obs, args.flat.name)
    audit_lr_symmetry(flat_log)
    if args.walk_onnx is not None:
        audit_effective_action_scale(flat_log, args.walk_onnx, logged_scale=args.logged_scale)
    cal = compute_calibration(flat_log, z_persist_dim=args.z_persist_dim, fallback_sim_tau99=args.sim_tau99)

    print(f"\n=== Recommended Real-Hardware Calibration ({cal['n_walk_ticks']} walking ticks | {cal['source']}) ===")
    print(f"  flat median surprise : {cal['q50']:.4f}")
    print(f"  flat 98th percentile : {cal['q98']:.4f}")
    print(f"  recommended --tau99  : {cal['rec_tau99']:.4f}")
    print(f"  z_flat_ref L2 norm   : {cal['z_ref_norm']:.3f}")

    if args.compare:
        print("\n=== Unsupervised Floor Separability (Nearest-Centroid on Z_persist, Zero Labels!) ===")
        walk_mask = _walk_mask(flat_log, min_ticks=25)
        z_ref = flat_log.z_c[walk_mask, : args.z_persist_dim].mean(axis=0)
        datasets = [(args.flat.stem, flat_log.z_c[walk_mask, : args.z_persist_dim])]
        for cp in args.compare:
            clog = load_log(cp)
            audit_channels(clog.obs, cp.name)
            wm = _walk_mask(clog, min_ticks=25)
            datasets.append((cp.stem, clog.z_c[wm, : args.z_persist_dim]))

        centroids = np.stack([z.mean(axis=0) for _, z in datasets], axis=0)
        accs = []
        for idx, (name, z) in enumerate(datasets):
            dists = np.linalg.norm(z[:, None, :] - centroids[None, :, :], axis=-1)
            acc = float(np.mean(dists.argmin(axis=-1) == idx) * 100.0)
            drift = float(np.mean(np.linalg.norm(z - z_ref[None, :], axis=-1)))
            accs.append(acc)
            print(f"  {name:20s}: nearest-centroid={acc:5.1f}% | mean Z_persist drift from flat={drift:.2f}")
        print(f"  OVERALL UNSUPERVISED FLOOR SEPARABILITY: {float(np.mean(accs)):.1f}% across {len(datasets)} surfaces!")


if __name__ == "__main__":
    main()
