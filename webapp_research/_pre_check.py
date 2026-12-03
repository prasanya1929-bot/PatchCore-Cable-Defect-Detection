import pandas as pd, hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

files = {
    "A_universal": "experiments/universal_camera_threshold/A_universal_thresholds.csv",
    "B_exact":     "experiments/threshold_audit/results/audit_B_exact_thresholds.csv",
    "ci_A":        "experiments/threshold_audit/results/audit_ci_analysis_A.csv",
    "ci_B":        "experiments/threshold_audit/results/audit_ci_analysis_B_exact.csv",
    "unified":     "experiments/final_results/unified_comparison.csv",
}
for name, path in files.items():
    p = ROOT / path
    if p.exists():
        df = pd.read_csv(p)
        print(f"{name}: shape={df.shape}")
        print(f"  cols: {list(df.columns)}")
        if name in ("A_universal","B_exact"):
            print(f"  methods: {sorted(df.iloc[:,0].unique())}")
    else:
        print(f"{name}: MISSING at {path}")

ckpt = ROOT / "webapp/models/cable_patchcore_approx.ckpt"
h = hashlib.sha256(ckpt.read_bytes()).hexdigest()[:16]
print(f"\nCheckpoint hash: {h}  match={h=='f445c63a42de32cf'}")

# Show exact threshold values we'll load
ut_a = pd.read_csv(ROOT / files["A_universal"])
ut_b = pd.read_csv(ROOT / files["B_exact"])
print("\n=== A (rotation-only) P90 ===")
print(ut_a[ut_a["percentile"]=="P90"][["method","threshold"]].to_string(index=False))
print("\n=== B-exact (all-25) P90 ===")
print(ut_b[ut_b["percentile"]=="P90"][["method","threshold_exact"]].to_string(index=False))

# CI availability
ci_a = pd.read_csv(ROOT / files["ci_A"])
ci_b = pd.read_csv(ROOT / files["ci_B"])
print("\n=== CI availability (A, P90) ===")
sub = ci_a[(ci_a["analysis"]=="A_camera") & (ci_a["percentile"]=="P90")]
print(sub[["method","threshold","ci_lo_2pct5","ci_hi_97pct5","ci_width"]].to_string(index=False))
