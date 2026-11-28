#!/usr/bin/env python3
"""v95: quantitative infeasibility argument — physical f x step ceiling.

Derivation (RECORD_BOOK 12.15 E): speed = 1.86 f step (family invariant);
clock pins f exactly (policy follows +-0.01 Hz); f x step = 0.48-0.49
across all 40+ checkpoints; step capped by swing dynamics/balance (not
joint limits: hip_pitch uses 110 of 172 deg p2p). This script computes
the invariant over every walk10 npz in acceptance/v83_eval and reports
the f x step distribution + implied v_max, for operator adjudication.
"""
import glob, json, sys, re
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
rows = []
for f in sorted(glob.glob(str(ROOT / "acceptance/v83_eval/*_walk10.npz"))):
    name = Path(f).stem.replace("_walk10", "")
    rj = ROOT / "acceptance/v83_eval" / f"{name}_rhythm10.json"
    if not rj.exists():
        continue
    d = json.load(open(rj))
    txt = json.dumps(d)
    cads = [float(x) for x in re.findall(r'"(?:L_|R_)?cadence_hz[^"]*":\s*([0-9.]+)', txt)][:2]
    steps = [float(x) for x in re.findall(r'"(?:L_|R_)?step_len_m[^"]*":\s*([0-9.]+)', txt)][:2]
    if not cads or not steps:
        continue
    npz = np.load(f, allow_pickle=True)
    b = npz["base_pos"]; t = npz["t"]
    mask = t > 0.5
    v = np.linalg.norm(np.diff(b[:, :2], axis=0), axis=1) / 0.02
    v = float(np.median(v[mask[:-1]])) if mask[:-1].any() else float(np.median(v))
    rows.append((name, float(np.mean(cads)), float(np.mean(steps)), v))

print(f"{'ckpt':22s} {'f_hz':>6s} {'step_m':>7s} {'v_meas':>7s} {'f*step':>7s} {'v/fstep':>7s}")
prod, ratio = [], []
for n, f_, s_, v_ in rows:
    p = f_ * s_
    prod.append(p); ratio.append(v_ / p if p > 0 else float("nan"))
    print(f"{n:22s} {f_:6.3f} {s_:7.3f} {v_:7.3f} {p:7.3f} {v_/p if p>0 else float('nan'):7.3f}")
prod = np.array(prod); ratio = np.array(ratio)
print(f"\nN={len(rows)}  f*step: median {np.median(prod):.3f} p90 {np.percentile(prod,90):.3f} max {prod.max():.3f}")
print(f"v/(f*step) ratio: median {np.nanmedian(ratio):.3f} (the 1.86 identity)")
print(f"implied v_max at the family f*step max = 1.86 x {prod.max():.3f} = {1.86*prod.max():.3f} m/s")
print("NOTE: the f*step product is clock-schedule-independent (v84 clock-up -> step-down); "
      "its max over 40+ policies is the realized physical ceiling of this actuator+PD+clock family.")
