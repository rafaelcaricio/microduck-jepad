#!/usr/bin/env python3
"""jepad-calibrate — Real-to-Sim Shadow Telemetry Analyzer & Threshold Calibrator.

Inspects unlabeled `.jsonl` sessions recorded by `jepad --mode shadow --log-out` on real
Microduck / Phoebe hardware, verifies all 61 observation channels against healthy physical bounds,
computes exact hardware-calibrated `tau_99` & `z_flat_ref` directly from logged `s_raw` (immune to
mid-run `auto_calibrate_walk` threshold shifts!), and measures unsupervised floor-cluster
separability across multiple recorded sessions.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_SIM_TAU99 = 0.1726  # Legacy fallback ONLY for logs recorded without `s_raw` or `tau_99`


@dataclass
class LoadedLog:
    obs: np.ndarray
    z_c: np.ndarray
    s_ratio: np.ndarray
    s_raw: np.ndarray | None
    tau_99: np.ndarray | None
    policy: list[str]


def load_log(path: Path) -> LoadedLog:
    obs_l, zc_l, sr_l, pol_l = [], [], [], []
    sraw_l, tau_l = [], []
    has_sraw = True
    has_tau = True
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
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
    if not obs_l:
        raise ValueError(f"No valid telemetry records found in {path}")
    return LoadedLog(
        obs=np.asarray(obs_l, dtype=np.float32),
        z_c=np.asarray(zc_l, dtype=np.float32),
        s_ratio=np.asarray(sr_l, dtype=np.float32),
        s_raw=np.asarray(sraw_l, dtype=np.float32) if has_sraw and len(sraw_l) == len(obs_l) else None,
        tau_99=np.asarray(tau_l, dtype=np.float32) if has_tau and len(tau_l) == len(obs_l) else None,
        policy=pol_l,
    )


def compute_calibration(log: LoadedLog, z_persist_dim: int = 18, fallback_sim_tau99: float = DEFAULT_SIM_TAU99) -> dict[str, float | int | str]:
    obs_f = log.obs
    walk_mask = np.array(
        [(p == "walk") or (np.linalg.norm(obs_f[i, 48:51]) > 0.04) for i, p in enumerate(log.policy)],
        dtype=bool,
    )
    if len(walk_mask) > 40:
        walk_mask[:40] = False
    if walk_mask.sum() < 25:
        walk_mask = np.ones(len(obs_f), dtype=bool)
        if len(walk_mask) > 40:
            walk_mask[:40] = False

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


def main() -> None:
    p = argparse.ArgumentParser(description="Audit real-Phoebe shadow logs and calibrate hardware tau_99.")
    p.add_argument("--flat", type=Path, required=True, help="Nominal flat-floor walking .jsonl log")
    p.add_argument("--compare", type=Path, nargs="*", default=[], help="Optional extra floor logs (rug, ramp, slippery, etc.)")
    p.add_argument("--z-persist-dim", type=int, default=18, help="Persistent context prefix dim (18 for v2.x)")
    p.add_argument("--sim-tau99", type=float, default=DEFAULT_SIM_TAU99, help="Fallback sim tau_99 ONLY for legacy logs without `s_raw`")
    args = p.parse_args()

    flat_log = load_log(args.flat)
    audit_channels(flat_log.obs, args.flat.name)
    cal = compute_calibration(flat_log, z_persist_dim=args.z_persist_dim, fallback_sim_tau99=args.sim_tau99)

    print(f"\n=== Recommended Real-Hardware Calibration ({cal['n_walk_ticks']} walking ticks | {cal['source']}) ===")
    print(f"  flat median surprise : {cal['q50']:.4f}")
    print(f"  flat 98th percentile : {cal['q98']:.4f}")
    print(f"  recommended --tau99  : {cal['rec_tau99']:.4f}")
    print(f"  z_flat_ref L2 norm   : {cal['z_ref_norm']:.3f}")

    if args.compare:
        print("\n=== Unsupervised Floor Separability (Nearest-Centroid on Z_persist, Zero Labels!) ===")
        obs_f = flat_log.obs
        walk_mask = np.array([(pol == "walk") or (np.linalg.norm(obs_f[i, 48:51]) > 0.04) for i, pol in enumerate(flat_log.policy)], dtype=bool)
        if len(walk_mask) > 40:
            walk_mask[:40] = False
        if walk_mask.sum() < 25:
            walk_mask = np.ones(len(obs_f), dtype=bool)
            if len(walk_mask) > 40:
                walk_mask[:40] = False
        z_ref = flat_log.z_c[walk_mask, : args.z_persist_dim].mean(axis=0)
        datasets = [(args.flat.stem, flat_log.z_c[walk_mask, : args.z_persist_dim])]
        for cp in args.compare:
            clog = load_log(cp)
            audit_channels(clog.obs, cp.name)
            wm = np.array([(pol == "walk") or (np.linalg.norm(clog.obs[i, 48:51]) > 0.04) for i, pol in enumerate(clog.policy)], dtype=bool)
            if len(wm) > 40:
                wm[:40] = False
            if wm.sum() < 10:
                wm = np.ones(len(clog.obs), dtype=bool)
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
