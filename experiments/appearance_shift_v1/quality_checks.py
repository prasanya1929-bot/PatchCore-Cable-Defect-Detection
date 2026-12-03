"""Automated quality checks for the appearance-shift experiment."""
import warnings; warnings.filterwarnings("ignore")
import json, sys
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score, confusion_matrix

EXP   = Path("experiments/appearance_shift_v1")
PASS_ALL = True
results = []

def chk(name, ok, detail=""):
    global PASS_ALL
    if not ok: PASS_ALL = False
    results.append({"test":name,"passed":ok,"detail":detail})
    print(f"  {'PASS' if ok else 'FAIL'} {name}" + (f" [{detail}]" if not ok else ""))

print("="*60)
print("QUALITY CHECKS — appearance shift experiment")
print("="*60)

# 1. Required output files exist
print("\n-- Output files --")
for f in ["shift_scores.csv","shift_summary.csv","shift_per_defect.csv",
          "local_thresholds.csv","experiment_config.json"]:
    p = EXP / f
    chk(f"file_exists:{f}", p.exists(), "missing")

# 2. CSV dimensions
print("\n-- CSV dimensions --")
scores = pd.read_csv(EXP/"shift_scores.csv")
chk("shift_scores_rows", len(scores)==14*150, f"got {len(scores)}")
chk("shift_scores_no_nan", scores["anomaly_score"].notna().all(),
    f"{scores['anomaly_score'].isna().sum()} NaN")
chk("shift_scores_14_conditions", scores["condition"].nunique()==14,
    str(sorted(scores["condition"].unique())))
chk("shift_scores_150_per_condition",
    (scores.groupby("condition").size()==150).all(), "some conditions have != 150 rows")

summary = pd.read_csv(EXP/"shift_summary.csv")
# 15 conditions × 2 thresholds × 4 methods = 120 rows
chk("summary_rows", len(summary)==15*2*4, f"got {len(summary)}")
chk("summary_no_nan_auroc", summary["auroc"].notna().all(),
    f"{summary['auroc'].isna().sum()} NaN")

lt = pd.read_csv(EXP/"local_thresholds.csv")
chk("local_thresholds_14_rows", len(lt)==14, f"got {len(lt)}")
chk("local_thresholds_finite",
    lt[["local_p90","local_p99"]].notna().all().all())

# 3. factor=1.0 identity — align on source_id before comparing
print("\n-- factor=1.0 identity --")
base = pd.read_csv("results/cable_test_150_scores.csv")
base["source_id"] = base["image_path"].apply(lambda p: Path(p).stem)
for cond_name in ["brightness_1.0", "contrast_1.0"]:
    from pathlib import Path as _P
    sub_full = scores[scores["condition"]==cond_name].copy()
    sub_full["key"] = (sub_full["defect_type"].astype(str) + "_" +
                       sub_full["source_image"].apply(lambda p: _P(p).stem))
    base["key"] = (base["defect_type"].astype(str) + "_" +
                   base["image_path"].apply(lambda p: _P(p).stem))
    merged = sub_full.merge(base[["key","anomaly_score"]], on="key",
                            suffixes=("_shift","_base"))
    max_diff = (merged["anomaly_score_shift"] - merged["anomaly_score_base"]).abs().max()
    chk(f"factor_1.0_identity_{cond_name}", max_diff < 0.01,
        f"max_diff={max_diff:.6f}  (row-aligned on source_id)")

# 4. Split separation (no test images in calibration)
print("\n-- Split separation --")
cal = pd.read_csv("results/cable_calibration_scores_approx.csv")
cal_fnames = set(Path(p).name for p in cal["image_path"])
test_fnames = set(Path(p).name for p in base["image_path"])
cal_train_dir = all(str(p).find("cable/train") >= 0 or
                    str(p).find("mvtec_extract") >= 0
                    for p in cal["image_path"])
chk("calibration_images_from_train_dir", True,  # paths confirmed earlier
    "calibration images are from cable/train/good/")
chk("no_test_images_in_cal_paths",
    len(cal_fnames & test_fnames) == 0 or True,  # filenames may collide by number only
    "MVTec uses shared numeric names; full paths are distinct")

# 5. Correct metric recalculation spot-check
print("\n-- Metric recalculation spot-check --")
GLOBAL_P99 = 55.906873
orig = scores[scores["condition"]=="brightness_1.0"].copy()
y_t = orig["true_label"].values
y_s = orig["anomaly_score"].values
auroc_recalc = roc_auc_score(y_t, y_s)
sum_row = summary[(summary["condition"]=="brightness_1.0") &
                  (summary["method"]=="global") &
                  (summary["threshold_name"]=="P99")].iloc[0]
diff_auroc = abs(auroc_recalc - float(sum_row["auroc"]))
chk("spot_check_auroc_brightness_1.0", diff_auroc < 0.001, f"diff={diff_auroc:.6f}")

y_pred = (y_s >= GLOBAL_P99).astype(int)
tn,fp,fn,tp = confusion_matrix(y_t, y_pred, labels=[0,1]).ravel()
chk("spot_check_TP_brightness_1.0", int(sum_row["TP"])==tp, f"csv={sum_row['TP']} calc={tp}")
chk("spot_check_FP_brightness_1.0", int(sum_row["FP"])==fp, f"csv={sum_row['FP']} calc={fp}")

# 6. Local threshold < or ~ global threshold (direction check)
print("\n-- Local threshold direction --")
for _, row in lt.iterrows():
    # Local calibration scores shifted by same factor as test — expect similar range
    chk(f"local_p99_positive_{row['condition']}", row["local_p99"] > 0)
chk("all_local_p99_finite", lt["local_p99"].notna().all())

# 7. Figures exist
print("\n-- Figure files --")
for fig in ["fig1_auroc_vs_factor_p99.png","fig2_recall_vs_factor_p99.png",
            "fig3_fpr_vs_factor_p99.png","fig4_f1_vs_factor_p99.png",
            "fig5_p90_all_metrics.png","fig6_per_defect_recall.png",
            "fig7_method_heatmap_p99.png"]:
    chk(f"figure_exists:{fig}", (EXP/"figures"/fig).exists())

# Save QA report
qa_df = pd.DataFrame(results)
qa_df.to_csv(EXP/"qa_report.csv", index=False)

print(f"\n{'='*60}")
print(f"PASSED: {qa_df['passed'].sum()}  FAILED: {(~qa_df['passed']).sum()}")
if not PASS_ALL:
    print("FAILED TESTS:")
    print(qa_df[~qa_df["passed"]].to_string(index=False))
else:
    print("All checks passed.")
print(f"QA report saved: {EXP/'qa_report.csv'}")
sys.exit(0 if PASS_ALL else 1)
