import pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

local_thresh = pd.read_csv(ROOT / "experiments" / "appearance_shift_v1" / "local_thresholds.csv")
rot_local    = pd.read_csv(ROOT / "experiments" / "rotation_threshold" / "results" / "rotation_local_thresholds.csv")

print("=== Calibration score std: brightness vs contrast vs rotation ===")
print(f"  {'Condition':<24} {'cal_std':>8}  interpretation")
print("-" * 60)
for _, r in local_thresh.iterrows():
    std = r["cal_std"]
    note = "normal" if std > 2.0 else ("*** NEAR-ZERO" if std < 0.1 else "reduced")
    print(f"  {r['condition']:<24} {std:>8.4f}  {note}")

print()
for _, r in rot_local.iterrows():
    std = r["cal_std"]
    note = "*** NEAR-ZERO" if std < 0.1 else ("reduced" if std < 1.0 else "normal")
    print(f"  rotation_{int(r['angle_deg']):+4d}             {std:>8.4f}  {note}")

print()
print("Brightness/contrast stds: 2.4–3.0  (image content still drives score)")
print("Rotation stds at >=10°:   0.03–0.26 (structural information lost)")
