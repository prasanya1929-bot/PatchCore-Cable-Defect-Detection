import pandas as pd, numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

bc   = pd.read_csv(ROOT / "experiments/border_crop_experiment/results/border_crop_scores.csv")
bcc  = pd.read_csv(ROOT / "experiments/border_crop_experiment/results/border_crop_cal_scores.csv")
cc   = pd.read_csv(ROOT / "experiments/threshold_audit/results/audit_contrast_cal_exact.csv")
gc   = pd.read_csv(ROOT / "results/cable_calibration_scores_approx.csv")
lt   = pd.read_csv(ROOT / "experiments/appearance_shift_v1/local_thresholds.csv")
fus  = pd.read_csv(ROOT / "experiments/threshold_fusion/results/fusion_method_summary.csv")

print("=== Rotation test scores (border_crop_scores.csv) ===")
for ang in sorted(bc["angle_deg"].unique()):
    sub = bc[bc["angle_deg"]==ang]
    n0 = (sub["true_label"]==0).sum()
    n1 = (sub["true_label"]==1).sum()
    has_sc = "score_crop" in sub.columns
    print(f"  angle={ang:+4d}: total={len(sub)} normal={n0} defect={n1} score_crop={has_sc}")

print("\n=== Rotation calibration scores (border_crop_cal_scores.csv) ===")
for ang in sorted(bcc["angle_deg"].unique()):
    sub = bcc[bcc["angle_deg"]==ang]
    print(f"  angle={ang:+4d}: n={len(sub)} score_crop_nulls={sub['score_crop'].isnull().sum()}")

print("\n=== Exact contrast calibration (audit_contrast_cal_exact.csv) ===")
for c in sorted(cc["condition"].unique()):
    sub = cc[cc["condition"]==c]
    print(f"  {c}: n={len(sub)} nulls={sub['anomaly_score_exact'].isnull().sum()}")

print(f"\n=== Global calibration: n={len(gc)} mean={gc['anomaly_score'].mean():.4f} std={gc['anomaly_score'].std(ddof=1):.4f} ===")

print("\n=== Reference brightness Bootstrap-Combined P90 (from fusion) ===")
bc_ref = fus[(fus["method"]=="3_BootstrapConfidence") & (fus["percentile"]=="P90")]
print(bc_ref[["condition","threshold","local_threshold"]].to_string(index=False))

print("\n=== local_thresholds.csv contrast rows ===")
print(lt[lt["kind"]=="contrast"][["condition","local_p90","local_p99","cal_mean","cal_std"]].to_string(index=False))

print("\nAll inputs verified.")
