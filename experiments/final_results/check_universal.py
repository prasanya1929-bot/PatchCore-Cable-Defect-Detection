import pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

print("=" * 65)
print("CHECK 1: Rotation-only universal thresholds (Analysis A)")
print("=" * 65)

agg = pd.read_csv(ROOT / "experiments/universal_camera_threshold/A_aggregated_metrics.csv")
print("A_aggregated_metrics.csv:")
print(agg[["method","percentile","threshold","mean_auroc","mean_recall",
           "mean_fpr","mean_f1","worst_recall","worst_fpr","composite"]].to_string(index=False))

per = pd.read_csv(ROOT / "experiments/universal_camera_threshold/A_per_condition_metrics.csv")
print(f"\nA_per_condition_metrics.csv: shape={per.shape}")
print(f"  methods: {sorted(per['method'].unique())}")
print(f"  percentiles: {sorted(per['percentile'].unique())}")
print(f"  angles: {sorted(per['angle_deg'].unique())}")
print(f"  columns: {list(per.columns)}")

# Verify crop scores used: at angle=20, Median threshold should be ~52, not ~64
row = per[(per["method"]=="3_Median") & (per["percentile"]=="P90") & (per["angle_deg"]==20)].iloc[0]
print(f"\n  Median P90 at angle+20: threshold={row['threshold']:.4f}  recall={row['recall']:.4f}  fpr={row['fpr']:.4f}")
print(f"  => threshold ~52 means CROP pipeline used (not ~64 which would be no-crop)")

# Check script to confirm
script = (ROOT / "experiments/universal_camera_threshold/analysis_A.py").read_text(encoding="utf-8", errors="replace")
used_crop = "score_crop" in script
print(f"\n  analysis_A.py explicitly uses score_crop: {used_crop}")

# Check if M5 and M6 are distinct or identical
ut = pd.read_csv(ROOT / "experiments/universal_camera_threshold/A_universal_thresholds.csv")
m5_p90 = float(ut[(ut["method"]=="5_PooledConformal") & (ut["percentile"]=="P90")]["threshold"].values[0])
m6_p90 = float(ut[(ut["method"]=="6_CrossCondWeighted") & (ut["percentile"]=="P90")]["threshold"].values[0])
print(f"\n  M5 PooledConformal P90={m5_p90:.6f}  M6 CrossCondWeighted P90={m6_p90:.6f}")
print(f"  M5==M6: {abs(m5_p90-m6_p90) < 1e-6}  (expected: same for single variation type)")

print()
print("=" * 65)
print("CHECK 2: Combined universal thresholds (Analysis B — all 25)")
print("=" * 65)

# Check which B results use crop rotation vs no-crop
b_dir = ROOT / "experiments/universal_all_variations_threshold"
print(f"\nFiles in {b_dir.name}/:")
for f in sorted(b_dir.glob("*.csv")):
    df = pd.read_csv(f)
    print(f"  {f.name}: {df.shape}")

bt = pd.read_csv(b_dir / "B_universal_thresholds.csv")
print("\nB_universal_thresholds.csv:")
print(bt[["method","percentile","threshold","bootstrap_ci_lo","bootstrap_ci_hi","contrast_approx"]].to_string(index=False))

# Check what rotation scores were used in Analysis B
b_script = (b_dir / "analysis_B.py").read_text(encoding="utf-8", errors="replace")
used_crop_B = "score_crop" in b_script
no_crop_note = "no_crop" in b_script
print(f"\n  analysis_B.py uses score_crop: {used_crop_B}")

# Verify: check the per_condition metrics for rotation at angle=20
bper = pd.read_csv(b_dir / "B_per_condition_metrics.csv")
print(f"\nB_per_condition_metrics.csv: shape={bper.shape}")
print(f"  variation types: {sorted(bper['variation_type'].unique())}")
print(f"  methods: {sorted(bper['method'].unique())}")
print(f"  rotation conditions: {sorted([c for c in bper['condition'].unique() if 'rotation' in c])}")

# Check rotation threshold at angle+20 for Median method
row_b = bper[(bper["method"]=="3_Median") & (bper["percentile"]=="P90") &
             (bper["condition"]=="rotation_+20")].iloc[0]
recall_col = "Recall" if "Recall" in bper.columns else "recall"
fpr_col    = "FPR"    if "FPR"    in bper.columns else "fpr"
print(f"\n  B Median P90 at rotation+20: threshold={row_b['threshold']:.4f}  "
      f"recall={row_b[recall_col]:.4f}  fpr={row_b[fpr_col]:.4f}")
print(f"  => threshold ~52 = CROP pipeline  |  ~64 = no-crop pipeline")

# Check aggregated B results
bagg = pd.read_csv(b_dir / "B_aggregated_metrics.csv")
print("\nB_aggregated_metrics.csv (P90):")
p90b = bagg[bagg["percentile"]=="P90"]
print(p90b[["method","threshold","mean_f1","mean_recall","mean_fpr",
            "worst_recall","worst_fpr","composite"]].to_string(index=False))

# Check audit: exact contrast B
audit_b = ROOT / "experiments/threshold_audit/results/audit_B_exact_thresholds.csv"
if audit_b.exists():
    ab = pd.read_csv(audit_b)
    print("\nAudit exact-contrast B thresholds (audit_B_exact_thresholds.csv):")
    print(ab[["method","percentile","threshold_exact","bootstrap_ci_lo","bootstrap_ci_hi"]].to_string(index=False))
else:
    print("\naudit_B_exact_thresholds.csv: NOT FOUND")
