"""
UNIVERSAL THRESHOLD DERIVATION
================================
Goal: derive ONE universal P90 and ONE universal P99 that can be applied to
every test image regardless of brightness or contrast condition.

Four methods compared:
  1. Arithmetic Mean Fusion      — mean of all 14 local thresholds + global
  2. Median-Based Fusion         — median of all 14 local thresholds + global
  3. Minimax / Max Fusion        — worst-case: maximum of all local thresholds
  4. Pooled Conformal Calibration — percentile of the pooled distribution of
                                   ALL calibration scores across conditions,
                                   with cluster-robust bootstrap CIs to account
                                   for the fact that all 14 conditions share
                                   the same 45 underlying calibration images.

Data leakage prevention:
  - Thresholds derived from calibration images only (45 normal hold-out).
  - Test defect labels never used for threshold selection.
  - Variations of the same original image kept together — image-level grouping
    enforced in conformal calibration bootstrap by sampling image IDs, not
    individual condition scores independently.
  - contrast_1.0 == brightness_1.0 (same images, same scores) — counted once
    in pooled calibration to avoid double-weighting the identity condition.

Model, memory bank and scoring pipeline unchanged.
"""

import warnings; warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT      = Path(__file__).parent.parent.parent
SCORES_DIR = ROOT / "experiments" / "appearance_shift_v1" / "scores"
LOCAL_CSV  = ROOT / "experiments" / "appearance_shift_v1" / "local_thresholds.csv"
GLOBAL_CAL = ROOT / "results" / "cable_calibration_scores_approx.csv"
COND_CAL   = ROOT / "experiments" / "threshold_fusion" / "condition_calibration_scores.csv"
OUT_DIR    = Path(__file__).parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Load inputs ───────────────────────────────────────────────────────────────
local_df  = pd.read_csv(LOCAL_CSV)       # 14 rows: brightness + contrast × 7 factors
global_cal = pd.read_csv(GLOBAL_CAL)["anomaly_score"].values.astype(float)  # 45 scores
cond_cal   = pd.read_csv(COND_CAL)       # 315 rows: brightness × 7 only (no contrast)

G_P90 = float(np.percentile(global_cal, 90))
G_P99 = float(np.percentile(global_cal, 99))
N_CAL = len(global_cal)

print(f"Global P90={G_P90:.4f}  P99={G_P99:.4f}  n_cal={N_CAL}")
print(f"Local thresholds loaded: {len(local_df)} conditions")

# All 14 local thresholds (brightness + contrast, all factors)
all_local_p90 = local_df["local_p90"].values.astype(float)
all_local_p99 = local_df["local_p99"].values.astype(float)

# ── Load all test scores ──────────────────────────────────────────────────────
conditions = sorted([f.stem for f in SCORES_DIR.glob("*.csv")])
test_data  = {c: pd.read_csv(SCORES_DIR / f"{c}.csv") for c in conditions}
print(f"Test conditions loaded: {len(conditions)}")

# ════════════════════════════════════════════════════════════════════════════
# METHOD 1 — Arithmetic Mean Fusion
# T_universal = mean([global] + all_14_locals)
# Rationale: unweighted average treats every condition as equally probable
# at deployment time, so the universal threshold is the expected threshold
# averaged over all anticipated appearance conditions.
# ════════════════════════════════════════════════════════════════════════════
pool_p90 = np.concatenate([[G_P90], all_local_p90])
pool_p99 = np.concatenate([[G_P99], all_local_p99])

M1_P90 = float(np.mean(pool_p90))
M1_P99 = float(np.mean(pool_p99))

print(f"\nMethod 1 — Arithmetic Mean:   P90={M1_P90:.4f}  P99={M1_P99:.4f}")

# ════════════════════════════════════════════════════════════════════════════
# METHOD 2 — Median-Based Fusion
# T_universal = median([global] + all_14_locals)
# Rationale: more robust than mean to extreme outlier conditions (e.g.
# brightness_1.6 local P99=60.26 would inflate the mean). The median gives
# the threshold that at least half the conditions are individually calibrated
# at or above, without being dominated by worst-case outliers.
# ════════════════════════════════════════════════════════════════════════════
M2_P90 = float(np.median(pool_p90))
M2_P99 = float(np.median(pool_p99))

print(f"Method 2 — Median:            P90={M2_P90:.4f}  P99={M2_P99:.4f}")

# ════════════════════════════════════════════════════════════════════════════
# METHOD 3 — Minimax / Maximum Threshold Fusion
# T_universal = max(all_14_locals)   [global excluded — it's always dominated]
# Rationale: conservative worst-case guarantee. Any test image, under any
# condition in the calibration set, will have its normal score below this
# threshold (at the given percentile). Maximises specificity at the expense
# of recall on hard conditions.
# ════════════════════════════════════════════════════════════════════════════
M3_P90 = float(np.max(all_local_p90))
M3_P99 = float(np.max(all_local_p99))
M3_cond_p90 = local_df.loc[local_df["local_p90"].idxmax(), "condition"]
M3_cond_p99 = local_df.loc[local_df["local_p99"].idxmax(), "condition"]

print(f"Method 3 — Minimax/Max:       P90={M3_P90:.4f} (from {M3_cond_p90})  "
      f"P99={M3_P99:.4f} (from {M3_cond_p99})")

# ════════════════════════════════════════════════════════════════════════════
# METHOD 4 — Pooled Conformal Calibration
#
# Step 1: Pool all calibration scores across the original (brightness) conditions
#         PLUS the global (un-augmented) scores, treating each score as a
#         non-conformity measure.
#         contrast_1.0 == brightness_1.0 → include once (use global scores).
#         brightness conditions only from cond_cal (we have actual scores).
#         contrast conditions: use the linear approximation from (mean, std)
#         matching local_thresholds.csv documented values.
#
# Step 2: To account for correlation (all conditions share the same 45 images):
#         compute the cluster-robust bootstrap CI by resampling IMAGE IDs
#         (not individual scores), keeping all 15 condition-scores for each
#         image together.  This correctly treats the 45 images as the
#         independent units, not 45×15 = 675 scores.
#
# Step 3: Universal threshold = ceil((n+1)(1-α)/n) conformal quantile of the
#         pooled distribution, using α = 0.10 (P90) and α = 0.01 (P99).
#         This gives a marginal coverage guarantee over the mixture of
#         conditions represented in the calibration pool.
# ════════════════════════════════════════════════════════════════════════════

# Build calibration score matrix: shape (45_images × n_conditions)
# Columns: global(original) + 7 brightness + 6 contrast (excluding contrast_1.0
# which is identical to brightness_1.0 / global)

image_names = cond_cal[cond_cal["condition"]=="brightness_1.0"]["image"].values  # 45 names

# Global scores — align to same 45 images used in condition_calibration_scores
# (global_cal order matches local_threshold.py which uses cal_csv order)
global_cal_series = pd.Series(global_cal, name="global_original")

# Brightness cal scores (45 × 7) — from condition_calibration_scores.csv
bright_pivot = cond_cal.pivot(index="image", columns="condition", values="anomaly_score")
bright_pivot = bright_pivot.reindex(image_names)  # align rows

# Contrast cal scores: approximate from documented (mean, std) using
# standardised transform of global scores — same approach as threshold_fusion,
# but here we use it only for the contrast conditions (brightness_1.0 excluded
# as it's identical to global; contrast_1.0 excluded for same reason).
contrast_conds = local_df[
    (local_df["kind"] == "contrast") &
    (local_df["factor"] != 1.0)
].copy()

global_std_safe = float(global_cal.std(ddof=1))
contrast_matrices = {}
for _, row in contrast_conds.iterrows():
    loc_mean = float(row["cal_mean"])
    loc_std  = float(row["cal_std"]) if row["cal_std"] > 1e-9 else 1e-9
    # Standardise global, re-scale to contrast condition stats
    approx = ((global_cal - global_cal.mean()) / global_std_safe) * loc_std + loc_mean
    contrast_matrices[row["condition"]] = approx  # shape (45,)

# Assemble pooled matrix: rows = 45 images, columns = conditions
# Global (original) + 7 brightness + 6 contrast (excluding factor=1.0)
cal_matrix = pd.DataFrame(index=image_names)
cal_matrix["global_original"] = global_cal  # already aligned (same 45 images, same order)

for cond in sorted(bright_pivot.columns):
    if cond != "brightness_1.0":  # brightness_1.0 ≈ global; keep global version
        cal_matrix[cond] = bright_pivot[cond].values

for cname, scores in sorted(contrast_matrices.items()):
    cal_matrix[cname] = scores

n_images     = cal_matrix.shape[0]   # 45
n_conditions = cal_matrix.shape[1]   # 1 + 6 + 6 = 13
print(f"\nPooled cal matrix: {n_images} images × {n_conditions} conditions")
print(f"Conditions in pool: {list(cal_matrix.columns)}")

# Flatten — 45 × 13 = 585 scores
pooled_scores = cal_matrix.values.flatten()

# Conformal quantile: q = ceil((n+1)(1-α)) / n  (finite-sample corrected)
# Here n = number of independent calibration UNITS = 45 images.
# Using the marginal conformal formula over the pooled distribution.
def conformal_quantile(scores, alpha, n_independent):
    """
    Finite-sample conformal quantile.
    q_hat = the ceil((n+1)(1-alpha))/n -th empirical quantile of scores.
    n_independent = number of truly independent samples (images, not augmented copies).
    """
    level = np.ceil((n_independent + 1) * (1 - alpha)) / n_independent
    level = min(level, 1.0)
    return float(np.quantile(scores, level))

M4_P90 = conformal_quantile(pooled_scores, alpha=0.10, n_independent=N_CAL)
M4_P99 = conformal_quantile(pooled_scores, alpha=0.01, n_independent=N_CAL)

print(f"Method 4 — Pooled Conformal:  P90={M4_P90:.4f}  P99={M4_P99:.4f}")

# Cluster-robust bootstrap CI (resample IMAGE IDs, not individual scores)
rng = np.random.default_rng(42)
N_BOOT = 5000
boot_p90, boot_p99 = [], []
image_indices = np.arange(n_images)

for _ in range(N_BOOT):
    # Resample 45 image IDs with replacement — all conditions for each image travel together
    idx = rng.choice(image_indices, size=n_images, replace=True)
    boot_scores = cal_matrix.values[idx].flatten()
    boot_p90.append(conformal_quantile(boot_scores, 0.10, N_CAL))
    boot_p99.append(conformal_quantile(boot_scores, 0.01, N_CAL))

M4_P90_lo, M4_P90_hi = np.percentile(boot_p90, [2.5, 97.5])
M4_P99_lo, M4_P99_hi = np.percentile(boot_p99, [2.5, 97.5])
print(f"  Bootstrap 95% CI (cluster-robust, resample images):")
print(f"    P90: [{M4_P90_lo:.4f}, {M4_P90_hi:.4f}]  width={M4_P90_hi-M4_P90_lo:.4f}")
print(f"    P99: [{M4_P99_lo:.4f}, {M4_P99_hi:.4f}]  width={M4_P99_hi-M4_P99_lo:.4f}")

# ════════════════════════════════════════════════════════════════════════════
# UNIVERSAL THRESHOLDS SUMMARY
# ════════════════════════════════════════════════════════════════════════════
universal = {
    "Global_Only":        {"P90": G_P90,  "P99": G_P99},
    "1_ArithMean":        {"P90": M1_P90, "P99": M1_P99},
    "2_Median":           {"P90": M2_P90, "P99": M2_P99},
    "3_Minimax":          {"P90": M3_P90, "P99": M3_P99},
    "4_PooledConformal":  {"P90": M4_P90, "P99": M4_P99},
}

print("\n" + "="*60)
print("  UNIVERSAL THRESHOLDS SUMMARY")
print("="*60)
print(f"  {'Method':<22}  {'P90':>10}  {'P99':>10}")
print("-"*50)
for mname, vals in universal.items():
    print(f"  {mname:<22}  {vals['P90']:>10.4f}  {vals['P99']:>10.4f}")

# Save universal thresholds
thresh_rows = []
for mname, vals in universal.items():
    row = {"method": mname, "universal_P90": round(vals["P90"],6),
           "universal_P99": round(vals["P99"],6)}
    if mname == "4_PooledConformal":
        row.update({"P90_ci_lo": round(M4_P90_lo,6), "P90_ci_hi": round(M4_P90_hi,6),
                    "P99_ci_lo": round(M4_P99_lo,6), "P99_ci_hi": round(M4_P99_hi,6)})
    thresh_rows.append(row)

pd.DataFrame(thresh_rows).to_csv(OUT_DIR / "universal_thresholds.csv", index=False)
print(f"\nSaved: {OUT_DIR}/universal_thresholds.csv")

# ════════════════════════════════════════════════════════════════════════════
# EVALUATION — apply each universal threshold to every condition
# ════════════════════════════════════════════════════════════════════════════
def evaluate(scores, labels, threshold):
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    preds  = (scores >= threshold).astype(int)
    TP = int(((preds==1)&(labels==1)).sum())
    FP = int(((preds==1)&(labels==0)).sum())
    TN = int(((preds==0)&(labels==0)).sum())
    FN = int(((preds==0)&(labels==1)).sum())
    recall    = TP/(TP+FN) if (TP+FN)>0 else 0.0
    fpr       = FP/(FP+TN) if (FP+TN)>0 else 0.0
    precision = TP/(TP+FP) if (TP+FP)>0 else 0.0
    f1        = 2*precision*recall/(precision+recall) if (precision+recall)>0 else 0.0
    try:    auroc = float(roc_auc_score(labels, scores))
    except: auroc = float("nan")
    return dict(auroc=round(auroc,4), recall=round(recall,4), fpr=round(fpr,4),
                f1=round(f1,4), precision=round(precision,4),
                TP=TP, FP=FP, TN=TN, FN=FN)

def per_defect_recall(test_df, threshold):
    rows = []
    for defect, grp in test_df.groupby("defect_type"):
        if grp["true_label"].iloc[0] == 0:
            continue
        n = len(grp)
        det = int((grp["anomaly_score"] >= threshold).sum())
        rows.append({"defect_type": defect, "n": n, "detected": det,
                     "recall": round(det/n, 4) if n>0 else 0.0})
    return rows

eval_rows        = []
per_defect_rows  = []

print("\nEvaluating universal thresholds across all conditions...")
for cond, df in test_data.items():
    scores = df["anomaly_score"].values
    labels = df["true_label"].values
    kind   = df["kind"].iloc[0]
    factor = float(df["factor"].iloc[0])

    for pct_label in ["P90", "P99"]:
        for mname, vals in universal.items():
            T = vals[pct_label]
            m = evaluate(scores, labels, T)
            m.update({"condition": cond, "kind": kind, "factor": factor,
                      "percentile": pct_label, "method": mname,
                      "universal_threshold": round(T, 6)})
            eval_rows.append(m)

            for pd_row in per_defect_recall(df, T):
                pd_row.update({"condition": cond, "kind": kind, "factor": factor,
                               "percentile": pct_label, "method": mname,
                               "universal_threshold": round(T, 6)})
                per_defect_rows.append(pd_row)

eval_df      = pd.DataFrame(eval_rows)
per_def_df   = pd.DataFrame(per_defect_rows)

eval_df.to_csv(OUT_DIR / "universal_eval_per_condition.csv", index=False)
per_def_df.to_csv(OUT_DIR / "universal_per_defect.csv", index=False)
print(f"Saved: universal_eval_per_condition.csv  ({len(eval_df)} rows)")
print(f"Saved: universal_per_defect.csv          ({len(per_def_df)} rows)")

# ════════════════════════════════════════════════════════════════════════════
# AGGREGATED RESULTS + WORST-CASE ANALYSIS
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*72)
print("AGGREGATED RESULTS (mean across all 14 conditions)")
print("="*72)

for pct_label in ["P90", "P99"]:
    sub = eval_df[eval_df["percentile"] == pct_label]
    agg = sub.groupby("method").agg(
        mean_auroc  =("auroc",   "mean"),
        mean_recall =("recall",  "mean"),
        mean_fpr    =("fpr",     "mean"),
        mean_f1     =("f1",      "mean"),
        std_f1      =("f1",      "std"),
        worst_fpr   =("fpr",     "max"),
        worst_recall=("recall",  "min"),
    ).round(4).reset_index()
    agg["composite"] = (0.4*agg["mean_f1"] + 0.3*agg["mean_recall"]
                       + 0.2*(1-agg["mean_fpr"]) + 0.1*agg["mean_auroc"]).round(4)
    agg = agg.sort_values("composite", ascending=False)

    print(f"\n--- {pct_label} ---")
    print(agg[["method","universal_threshold" if False else "method",
               "composite","mean_f1","mean_recall","mean_fpr",
               "worst_fpr","worst_recall","mean_auroc","std_f1"]].to_string(index=False))

    # Add threshold value back
    agg2 = agg.copy()
    agg2["universal_threshold"] = agg2["method"].map({k: v[pct_label] for k,v in universal.items()})
    agg2.to_csv(OUT_DIR / f"universal_aggregated_{pct_label}.csv", index=False)
    print(f"Saved: universal_aggregated_{pct_label}.csv")

# ════════════════════════════════════════════════════════════════════════════
# WORST-CASE TABLE — per-condition FPR and Recall for each method (P90)
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*72)
print("PER-CONDITION FPR (P90) — worst case highlighted")
print("="*72)
sub90 = eval_df[eval_df["percentile"]=="P90"]
fpr_pivot = sub90.pivot_table(index="condition", columns="method", values="fpr").round(4)
print(fpr_pivot.to_string())

print("\n" + "="*72)
print("PER-CONDITION RECALL (P90) — worst case highlighted")
print("="*72)
rec_pivot = sub90.pivot_table(index="condition", columns="method", values="recall").round(4)
print(rec_pivot.to_string())

print("\n" + "="*72)
print("PER-CONDITION F1 (P90)")
print("="*72)
f1_pivot = sub90.pivot_table(index="condition", columns="method", values="f1").round(4)
print(f1_pivot.to_string())

fpr_pivot.to_csv(OUT_DIR / "universal_fpr_per_condition_P90.csv")
rec_pivot.to_csv(OUT_DIR / "universal_recall_per_condition_P90.csv")
f1_pivot.to_csv(OUT_DIR / "universal_f1_per_condition_P90.csv")

# ════════════════════════════════════════════════════════════════════════════
# PER-DEFECT RECALL (P90, mean across all conditions)
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*72)
print("PER-DEFECT RECALL (P90, mean across all 14 conditions)")
print("="*72)
pd90 = per_def_df[per_def_df["percentile"]=="P90"]
pd_agg = pd90.groupby(["method","defect_type"])["recall"].mean().round(4).reset_index()
pd_pivot = pd_agg.pivot(index="defect_type", columns="method", values="recall")
print(pd_pivot.to_string())
pd_pivot.to_csv(OUT_DIR / "universal_per_defect_P90.csv")

# ════════════════════════════════════════════════════════════════════════════
# FINAL RECOMMENDATION
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*72)
print("FINAL RECOMMENDATION")
print("="*72)
sub90 = eval_df[eval_df["percentile"]=="P90"]
rank = sub90.groupby("method").agg(
    composite=("f1","mean"),   # placeholder, recomputed below
    mean_f1=("f1","mean"),
    mean_recall=("recall","mean"),
    mean_fpr=("fpr","mean"),
    worst_fpr=("fpr","max"),
    worst_recall=("recall","min"),
    std_f1=("f1","std"),
).reset_index()
rank["composite"] = (0.4*rank["mean_f1"]+0.3*rank["mean_recall"]
                    +0.2*(1-rank["mean_fpr"])+0.1*rank["worst_recall"]).round(4)
rank = rank.sort_values("composite",ascending=False)
best = rank.iloc[0]
print(f"\n  Best method (P90): {best['method']}")
print(f"  Composite={best['composite']:.4f}  F1={best['mean_f1']:.4f}  "
      f"Recall={best['mean_recall']:.4f}  FPR={best['mean_fpr']:.4f}  "
      f"Worst-FPR={best['worst_fpr']:.4f}  Worst-Recall={best['worst_recall']:.4f}  "
      f"std_F1={best['std_f1']:.4f}")
rank.to_csv(OUT_DIR / "universal_ranking_P90.csv", index=False)
print(f"\nSaved: universal_ranking_P90.csv")
print("\nAll done.")
