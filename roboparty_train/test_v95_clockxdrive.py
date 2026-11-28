#!/usr/bin/env python3
"""v95 unit test: clock x drive combination (isaaclab-free)."""
import importlib.util, math, os
from pathlib import Path
print = __import__("functools").partial(print, flush=True)
REPO = Path(__file__).resolve().parents[1]
GC = REPO / "roboparty_train/robolab/robolab/tasks/manager_based/amp/mdp/gait_clock.py"

def load(env):
    for k in ("X1_CLOCK_T_A", "X1_CLOCK_T_B"): os.environ.pop(k, None)
    os.environ.update(env); import torch
    spec = importlib.util.spec_from_file_location("gc", GC); m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m); return m, torch

m, torch = load({"X1_CLOCK_T_A": "1.69", "X1_CLOCK_T_B": "0.82"})
t10 = m.t_star(torch.tensor([1.0])).item(); t05 = m.t_star(torch.tensor([0.5])).item()
assert abs(t10 - 0.87) < 1e-6 and abs(t05 - 1.28) < 1e-6, (t10, t05)
f = 1.0 / t10; d = m.duty_star(torch.tensor([1.0])).item(); swing = (1 - d) * t10
assert f <= 1.20 and swing >= 0.28, (f, swing)
Lstar = 1.0 / (1.86 * f)
assert Lstar >= 0.45, Lstar          # R4 floor
v_pred = 2.0 * f * 0.46              # corrected identity, step 0.46
print(f"[1] PASS — T*(1.0)={t10:.2f}s = {f:.3f} Hz (R1 ok), swing {swing:.2f}s (R2 ok), L*={Lstar:.3f} (R4 ok), predicted steady v={v_pred:.2f}")
L = (REPO / "roboparty_train/run_v95_clockxdrive.py").read_text()
for k in ('X1_CLOCK_T_A"] = "1.69"', 'X1_CLOCK_T_B"] = "0.82"', 'X1_STEP_DRIVE_W"] = "2.0"',
          "model_4499_v91b.pt", 'X1_FINE_TUNE_ITERS"] = "1500"', 'X1_ROBUST_TRAIN"] = "1"'):
    assert k in L, k
assert 'X1_FRESH_ITERS' not in L and 'X1_ACTOR_HIDDEN' not in L
print("[2] PASS — launcher contract (clock slope is the single variable; capacity knobs absent)")
print("\nALL v95 UNIT TESTS PASS")
