#!/usr/bin/env python3
"""v95 launcher: CLOCK-UP x STEP-DRIVE — break the v84 speed invariance
(RECORD_BOOK 12.16).

The N=52 invariant scan (acceptance/ceiling_invariant.py, 2026-11-28):
the true kinematic identity is v = 2 f step (ratio 1.99; the 1.86 used
in the v91 step drive under-counted), family f x step median 0.471 /
p90 0.491 / max 0.492 (outliers excluded), steady-state median speed of
the best policies 0.957-0.975 (the 12 s mean under-counts by the ~1 s
ramp-up). The v84 'speed invariance' (clock-up -> step-down) arose
because the STYLE anchor pulled the step back; the analytic step drive
(v91, the only positive lever) now pins the step independent of cadence.

v95 single variable = the clock schedule slope, with the step drive held:
  X1_CLOCK_T_A 1.61 -> 1.69, X1_CLOCK_T_B 0.66 -> 0.82
  T*(1.0) = 0.87 s = 1.149 Hz/foot (R1 <= 1.20 ok; swing (1-0.61) T = 0.34 s
  >= 0.28 R2 ok); T*(0.5) = 1.28 s unchanged (walk05 untouched).
  Step-drive target at 1.149 Hz (ratio 1.86 kept as the conservative-
  high anchor): L* = 1.0/(1.86 x 1.149) = 0.468 m (R4 >= 0.45 ok).
  Predicted: steady v = 2 x 1.149 x 0.46 = 1.06 m/s -> 12 s mean ~0.98-1.01.

Base: embedded v91b-q4499 (the 0.899 all-pass delivery) +1500; v87 recipe
otherwise byte-identical (ROBUST=1, track 2.25/std 0.25, STANCE+FORM).
sim2sim twin: X1_CLOCK_T_A=1.69 X1_CLOCK_T_B=0.82 at rollout.

PRE-REGISTERED acceptance (binding): walk10 12 s mean >= 0.95 AND F5 AND
rhythm R1-R4+L1 all-pass AND 4/4 AND walk05 >= 0.30.
Decision tree: >=1.0 all-pass -> CONTRACT MET + full battery + delivery;
0.95-1.0 all-pass -> CONTRACT BINDING MET (>=0.95 audit gate) + battery +
delivery; L1/R2 break (faster cadence crushes apex/swing) -> intermediate
clock 1.10 Hz (T_A 1.66/T_B 0.76) retry; F5 widens -> hinge co-dose;
speed invariance persists (step falls despite the drive) -> the invariance
is drive-resistant: final quantitative argument stands.
"""
import os
import runpy
import sys
from pathlib import Path

_here = Path(__file__).resolve().parent

# --- THE v95 VARIABLE: clock slope (step drive held) -----------------------
os.environ["X1_CLOCK_T_A"] = "1.69"
os.environ["X1_CLOCK_T_B"] = "0.82"

# --- v91 recipe (byte-identical) -------------------------------------------
os.environ["X1_STEP_DRIVE_W"] = "2.0"
os.environ["X1_ROBUST_TRAIN"] = "1"
os.environ["X1_TRACK_W"] = "2.25"
os.environ["X1_TRACK_STD"] = "0.25"
os.environ["X1_STANCE_MAX"] = "0.30"
os.environ["X1_STANCE_HINGE_W"] = "3.0"
os.environ["X1_STANCE_HINGE_MAX"] = "0.32"
os.environ["X1_FORM_PACKAGE"] = "1"
os.environ["X1_TOE_GUARD"] = "0.6"
os.environ["X1_ABD_GUARD"] = "0.8"
os.environ["X1_SOFLAT_W"] = "1.5"
os.environ["X1_ARM_DC_W"] = "0.9"
os.environ["X1_HIPYAW_W"] = "0.8"
os.environ["X1_INITIAL_REWARD"] = "1"
os.environ["X1_GAIT_CLOCK"] = "1"
os.environ["X1_FOOT_CLOCK_W"] = "1.0"
os.environ["X1_CONTACT_CLOCK_W"] = "0.5"
os.environ["X1_VMATCH_TOL"] = "0.15"
os.environ["X1_DISC_VEL"] = "1"
os.environ["X1_AMP_NUM_STEPS"] = "30"
os.environ["X1_DISC_LINVEL"] = "1"
os.environ["X1_DISC_BUFFER"] = "24"
os.environ["X1_MOTION_DIR"] = "x1_lab_v72"
os.environ["X1_DISC_VMATCH"] = "1"

_EMBEDDED = _here / "checkpoints" / "model_4499_v91b.pt"
if _EMBEDDED.is_file():
    os.environ["X1_RESUME_CKPT"] = str(_EMBEDDED)
else:
    raise FileNotFoundError(f"v95 embedded base not found: {_EMBEDDED}")
os.environ["X1_FINE_TUNE_ITERS"] = "1500"
os.environ.setdefault("X1_CONTROL_HZ", "50")

sys.argv = [str(_here / "run_x1_amp_train.py")] + sys.argv[1:]
runpy.run_path(str(_here / "run_x1_amp_train.py"), run_name="__main__")
