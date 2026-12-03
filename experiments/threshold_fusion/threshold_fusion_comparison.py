"""
THRESHOLD FUSION COMPARISON
============================
Implements 9 methods for combining Global + Local thresholds on the PatchCore
cable defect detection pipeline. Evaluates each method using AUROC, Recall,
FPR, F1, and per-defect recall across all 7 brightness levels.

Data sources (no model re-run, no data leakage):
  - experiments/appearance_shift_v1/scores/brightness_*.csv  — test anomaly scores
  - experiments/appearance_shift_v1/local_thresholds.csv     — local cal stats
  - results/cable_calibration_scores_approx.csv              — global cal scores (45 normal)

Global threshold: P90 / P99 of the 45 original calibration scores.
Local threshold:  P90 / P99 of the 45 calibration images transformed per condition.

NO test scores are used for threshold derivation. Calibration set is strictly separate.
"""

import warnings; warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.metrics import roc_auc_score, f1_score
from itertools import product

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE = Path(__file__).parent.parent  # experiments/
ROOT = BASE.parent                   # project root

SCORES_DIR   = BASE / "appearance_shift_v1" / "scores"
LOCAL_THRESH = BASE / "appearance_shift_v1" / "local_thresholds.csv"
GLOBAL_CAL   = ROOT / "results" / "cable_calibration_scores_approx.csv"
OUT_DIR      = Path(__file__).parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Load calibration data
# ---------------------------------------------------------------------------
cal_df   = pd.read_csv(GLOBAL_CAL)
cal_scores_global = cal_df["anomaly_score"].values.astype(float)  # 45 values, original

# Per-condition raw calibration scores (from dump_condition_calibration.py,
# same 45 calibration images, brightness-transformed — no test data involved)
COND_CAL = Path(__file__).parent / "condition_calibration_scores.csv"
cond_cal_df = pd.read_csv(COND_CAL)
COND_CAL_MAP = {c: g["anomaly_score"].values.astype(float)
                for c, g in cond_cal_df.groupby("condition")}

local_df = pd.read_csv(LOCAL_THRESH)
# local_df has: condition, kind, factor, n_cal_images, cal_mean, cal_std, cal_min, cal_max,
#               local_p90, local_p99

# Global thresholds (computed from original cal scores — no brightness transform)
G_P90 = float(np.percentile(cal_scores_global, 90))
G_P99 = float(np.percentile(cal_scores_global, 99))
G_MEAN = float(cal_scores_global.mean())
G_STD  = float(cal_scores_global.std(ddof=1))
N_CAL  = len(cal_scores_global)

print(f"Global P90={G_P90:.4f}  P99={G_P99:.4f}  mean={G_MEAN:.4f}  std={G_STD:.4f}  n={N_CAL}")

# ---------------------------------------------------------------------------
# Load all brightness condition scores (brightness only as requested)
# ---------------------------------------------------------------------------
brightness_conditions = [0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6]

all_test_dfs = {}
for factor in brightness_conditions:
    cname = f"brightness_{factor:.1f}"
    csv_path = SCORES_DIR / f"{cname}.csv"
    df = pd.read_csv(csv_path)
    all_test_dfs[cname] = df

# ---------------------------------------------------------------------------
# Helper: compute evaluation metrics from scores + labels + threshold
# ---------------------------------------------------------------------------
def evaluate(scores, labels, threshold):
    """
    scores  : array of float anomaly scores
    labels  : array of int (1=defect, 0=normal)
    threshold: float decision boundary (predict 1 if score >= threshold)
    Returns dict of metrics.
    """
    scores  = np.asarray(scores, dtype=float)
    labels  = np.asarray(labels, dtype=int)
    preds   = (scores >= threshold).astype(int)

    TP = int(((preds == 1) & (labels == 1)).sum())
    FP = int(((preds == 1) & (labels == 0)).sum())
    TN = int(((preds == 0) & (labels == 0)).sum())
    FN = int(((preds == 0) & (labels == 1)).sum())

    recall      = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    fpr         = FP / (FP + TN) if (FP + TN) > 0 else 0.0
    precision   = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    f1          = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    try:
        auroc = float(roc_auc_score(labels, scores))
    except Exception:
        auroc = float("nan")

    return dict(auroc=round(auroc,4), recall=round(recall,4), fpr=round(fpr,4),
                f1=round(f1,4), precision=round(precision,4),
                TP=TP, FP=FP, TN=TN, FN=FN)

def per_defect_recall(test_df, threshold):
    rows = []
    for defect, grp in test_df.groupby("defect_type"):
        if grp["true_label"].iloc[0] == 0:
            continue  # skip normal
        n = len(grp)
        detected = int((grp["anomaly_score"] >= threshold).sum())
        rows.append({"defect_type": defect, "n": n, "detected": detected,
                     "recall": round(detected / n, 4) if n > 0 else 0.0})
    return rows

# ---------------------------------------------------------------------------
# 9 Threshold Fusion Methods
# ---------------------------------------------------------------------------

def method_1_simple_average(G, L, **kw):
    """Simple unweighted average of global and local thresholds."""
    return (G + L) / 2.0

def method_2_weighted_average(G, L, w_g=0.5, w_l=0.5, **kw):
    """
    Weighted average. Weights based on inverse-distance to cal set size:
    Both sets have 45 samples → equal weights (0.5/0.5) by default.
    Weight can be tuned; here we use 0.5/0.5 for fair comparison.
    """
    return w_g * G + w_l * L

def method_3_bootstrap_confidence_weighted(G, L,
                                           cal_global, cal_local,
                                           n_boot=2000, seed=42, **kw):
    """
    Bootstrap-based confidence-weighted fusion.
    Runs bootstrap on both calibration sets, computes std of bootstrapped
    percentile → confidence = 1/std. Fuses as:
        T = (conf_G * G + conf_L * L) / (conf_G + conf_L)
    Uses percentile matching the threshold level (P90 or P99).
    """
    rng = np.random.default_rng(seed)
    pct = kw.get("pct", 90)

    boot_G = np.array([np.percentile(rng.choice(cal_global, size=len(cal_global), replace=True), pct)
                       for _ in range(n_boot)])
    boot_L = np.array([np.percentile(rng.choice(cal_local,  size=len(cal_local),  replace=True), pct)
                       for _ in range(n_boot)])

    std_G = boot_G.std() + 1e-9
    std_L = boot_L.std() + 1e-9
    conf_G = 1.0 / std_G
    conf_L = 1.0 / std_L
    return (conf_G * G + conf_L * L) / (conf_G + conf_L)

def method_4_inverse_variance_weighted(G, L, std_G, std_L, **kw):
    """
    Inverse-variance weighted average.
    w_i ∝ 1/var_i.  Pools two Gaussian-distributed threshold estimates.
    std_G / std_L are from the respective calibration sets (sample std of scores,
    propagated as std_percentile ≈ std_scores * sqrt(pct*(1-pct)/n) / pdf_at_pct).
    We approximate with std of the calibration scores directly (bounded below at 1e-9).
    """
    var_G = (std_G ** 2) + 1e-9
    var_L = (std_L ** 2) + 1e-9
    w_G   = 1.0 / var_G
    w_L   = 1.0 / var_L
    return (w_G * G + w_L * L) / (w_G + w_L)

def method_5_adaptive_shrinkage(G, L, n_G, n_L, **kw):
    """
    Adaptive shrinkage (James-Stein style).
    Shrinks the local threshold toward the global (prior) proportional to
    n_G / (n_G + n_L). With equal sample sizes → 0.5 (reduces to simple avg).
    With more global data the result is pulled more toward global.
    """
    alpha = n_G / (n_G + n_L)   # shrinkage toward global
    return alpha * G + (1 - alpha) * L

def method_6_covariance_aware(G, L, cal_global, cal_local, **kw):
    """
    Covariance-aware optimal fusion.
    Models [T_G, T_L] as a bivariate Gaussian where the optimal linear
    combination minimises estimation variance (BLUE estimator).
    
    Variance of the percentile estimator (Gaussian approx):
        Var(T) ≈ pct*(1-pct) / (n * [pdf(T)]^2)
    
    With covariance estimated from the outer product of bootstrapped deviations.
    Falls back to simple average on numerical failure.
    """
    pct = kw.get("pct", 90)
    n_G = len(cal_global)
    n_L = len(cal_local)

    # Kernel density estimate for pdf at threshold
    def pdf_at(arr, x):
        kde = stats.gaussian_kde(arr)
        return float(kde(x)[0]) + 1e-9

    var_G = pct/100 * (1 - pct/100) / (n_G * pdf_at(cal_global, G)**2)
    var_L = pct/100 * (1 - pct/100) / (n_L * pdf_at(cal_local,  L)**2)

    # Estimate covariance: correlation between global and local cal scores
    # (they share the same underlying images; local = brightness-transformed global)
    # Align lengths — both should be 45
    min_n = min(n_G, n_L)
    cov   = float(np.cov(cal_global[:min_n], cal_local[:min_n])[0, 1])
    cov   = max(min(cov, 0.99 * np.sqrt(var_G * var_L)), -0.99 * np.sqrt(var_G * var_L))

    sigma = np.array([[var_G, cov], [cov, var_L]])
    ones  = np.ones(2)
    try:
        sigma_inv = np.linalg.inv(sigma)
        w = sigma_inv @ ones / (ones @ sigma_inv @ ones)
        return float(w[0] * G + w[1] * L)
    except np.linalg.LinAlgError:
        return (G + L) / 2.0

def method_7_condition_aware_normalization(scores, cal_global, cal_local,
                                           G, L=None, **kw):
    """
    Condition-aware anomaly score normalization.
    Instead of fusing thresholds, normalises the raw test scores by the
    local calibration statistics, then applies the global threshold.
    
    Normalised score = (s - local_mean) / local_std * global_std + global_mean
    Then threshold = G (global P90/P99 applied to normalised scores).
    
    Returns the effective threshold to apply to the ORIGINAL scores that
    is equivalent to applying G to the normalised scores.
    
    Effective threshold T* such that:
      (T* - local_mean) / local_std * global_std + global_mean = G
      T* = (G - global_mean) / global_std * local_std + local_mean
    """
    local_mean = kw.get("local_mean", np.mean(cal_local))
    local_std  = kw.get("local_std",  np.std(cal_local, ddof=1))
    global_std_safe = G_STD if G_STD > 1e-9 else 1e-9
    local_std_safe  = local_std if local_std > 1e-9 else 1e-9

    T_star = (G - G_MEAN) / global_std_safe * local_std_safe + local_mean
    return float(T_star)

def method_8_median_fusion(G, L, cal_global, cal_local, **kw):
    """
    Median-based threshold fusion.
    Fuses medians of the two calibration distributions, then scales by the
    ratio of the target threshold to its own distribution median.
    
    T_fused = median_avg * (G / median_G + L / median_L) / 2
    
    This is robust to outliers in the calibration set while respecting
    the relative position (percentile) of each threshold.
    """
    med_G = float(np.median(cal_global)) + 1e-9
    med_L = float(np.median(cal_local))  + 1e-9
    # Normalised threshold positions
    pos_G = G / med_G
    pos_L = L / med_L
    avg_pos = (pos_G + pos_L) / 2.0
    # Combined median as reference
    combined_median = np.median(np.concatenate([cal_global, cal_local]))
    return float(avg_pos * combined_median)

def method_9_mad_robust(G, L, cal_global, cal_local, **kw):
    """
    Robust statistical threshold fusion (MAD-based).
    Uses Median Absolute Deviation (MAD) as a robust spread estimate.
    Weight ∝ 1/MAD (tighter distribution → more reliable threshold).
    
    MAD = median(|X - median(X)|)
    """
    mad_G = float(np.median(np.abs(cal_global - np.median(cal_global)))) + 1e-9
    mad_L = float(np.median(np.abs(cal_local  - np.median(cal_local))))  + 1e-9
    w_G   = 1.0 / mad_G
    w_L   = 1.0 / mad_L
    return float((w_G * G + w_L * L) / (w_G + w_L))


# ---------------------------------------------------------------------------
# Main experiment loop
# ---------------------------------------------------------------------------
print("\nRunning 9 threshold fusion methods across brightness conditions...\n")

PERCENTILE_CONFIGS = [
    {"label": "P90", "pct": 90, "G": G_P90},
    {"label": "P99", "pct": 99, "G": G_P99},
]

summary_rows   = []
per_defect_rows = []

for cond_name, test_df in all_test_dfs.items():
    factor = float(cond_name.split("_")[1])

    # Local calibration stats for this condition
    loc_row = local_df[local_df["condition"] == cond_name].iloc[0]
    loc_mean = float(loc_row["cal_mean"])
    loc_std  = float(loc_row["cal_std"])
    loc_n    = int(loc_row["n_cal_images"])

    # True per-condition calibration scores (brightness-transformed normal images)
    cal_local_approx = COND_CAL_MAP[cond_name]  # shape (45,), no test images used

    scores  = test_df["anomaly_score"].values.astype(float)
    labels  = test_df["true_label"].values.astype(int)

    for pconf in PERCENTILE_CONFIGS:
        pct_label = pconf["label"]
        pct_val   = pconf["pct"]
        G_thresh  = pconf["G"]
        L_key     = f"local_{pct_label.lower()}"
        L_thresh  = float(loc_row[L_key])

        # Compute local cal percentile from approximated local cal scores
        cal_local_pct = float(np.percentile(cal_local_approx, pct_val))

        methods = {
            "1_SimpleAverage": method_1_simple_average(
                G_thresh, L_thresh),
            "2_WeightedAverage": method_2_weighted_average(
                G_thresh, L_thresh, w_g=0.5, w_l=0.5),
            "3_BootstrapConfidence": method_3_bootstrap_confidence_weighted(
                G_thresh, L_thresh,
                cal_global=cal_scores_global,
                cal_local=cal_local_approx,
                pct=pct_val),
            "4_InverseVariance": method_4_inverse_variance_weighted(
                G_thresh, L_thresh,
                std_G=G_STD, std_L=loc_std),
            "5_AdaptiveShrinkage": method_5_adaptive_shrinkage(
                G_thresh, L_thresh,
                n_G=N_CAL, n_L=loc_n),
            "6_CovarianceAware": method_6_covariance_aware(
                G_thresh, L_thresh,
                cal_global=cal_scores_global,
                cal_local=cal_local_approx,
                pct=pct_val),
            "7_ConditionAwareNorm": method_7_condition_aware_normalization(
                scores, cal_scores_global, cal_local_approx,
                G=G_thresh,
                local_mean=loc_mean, local_std=loc_std),
            "8_MedianFusion": method_8_median_fusion(
                G_thresh, L_thresh,
                cal_global=cal_scores_global,
                cal_local=cal_local_approx),
            "9_MADRobust": method_9_mad_robust(
                G_thresh, L_thresh,
                cal_global=cal_scores_global,
                cal_local=cal_local_approx),
        }

        # Also add the baselines for direct comparison
        methods["0a_Global_Baseline"]     = G_thresh
        methods["0b_Local_Baseline"]      = L_thresh
        methods["0c_Union_min(G,L)"]      = min(G_thresh, L_thresh)
        methods["0d_Intersection_max(G,L)"] = max(G_thresh, L_thresh)

        for method_name, threshold in methods.items():
            m = evaluate(scores, labels, threshold)
            m.update({
                "condition": cond_name,
                "factor": factor,
                "percentile": pct_label,
                "method": method_name,
                "threshold": round(float(threshold), 6),
                "global_threshold": round(G_thresh, 6),
                "local_threshold": round(L_thresh, 6),
            })
            summary_rows.append(m)
            print(f"  {cond_name}  {pct_label}  {method_name:<35}  "
                  f"T={threshold:6.3f}  AUROC={m['auroc']:.4f}  "
                  f"Recall={m['recall']:.4f}  FPR={m['fpr']:.4f}  F1={m['f1']:.4f}")

            # Per-defect recall
            for pd_row in per_defect_recall(test_df, threshold):
                pd_row.update({
                    "condition": cond_name,
                    "factor": factor,
                    "percentile": pct_label,
                    "method": method_name,
                    "threshold": round(float(threshold), 6),
                })
                per_defect_rows.append(pd_row)

# ---------------------------------------------------------------------------
# Save raw results
# ---------------------------------------------------------------------------
summary_df    = pd.DataFrame(summary_rows)
per_defect_df = pd.DataFrame(per_defect_rows)

summary_df.to_csv(OUT_DIR / "fusion_method_summary.csv", index=False)
per_defect_df.to_csv(OUT_DIR / "fusion_method_per_defect.csv", index=False)
print(f"\nSaved: {OUT_DIR}/fusion_method_summary.csv  ({len(summary_df)} rows)")
print(f"Saved: {OUT_DIR}/fusion_method_per_defect.csv  ({len(per_defect_df)} rows)")

# ---------------------------------------------------------------------------
# Statistical comparison (rank + Friedman test across conditions)
# ---------------------------------------------------------------------------
print("\n--- Aggregated Performance (mean across all brightness conditions) ---\n")

# Focus on P90 (higher recall, more discriminative for defect detection)
for pct_label in ["P90", "P99"]:
    sub = summary_df[summary_df["percentile"] == pct_label].copy()

    agg = sub.groupby("method").agg(
        mean_auroc=("auroc", "mean"),
        std_auroc=("auroc", "std"),
        mean_recall=("recall", "mean"),
        std_recall=("recall", "std"),
        mean_fpr=("fpr", "mean"),
        std_fpr=("fpr", "std"),
        mean_f1=("f1", "mean"),
        std_f1=("f1", "std"),
        n_conditions=("condition", "count"),
    ).round(4).reset_index()

    agg = agg.sort_values("mean_f1", ascending=False)
    print(f"\n=== {pct_label} — Sorted by mean F1 ===")
    print(agg[["method","mean_auroc","mean_recall","mean_fpr","mean_f1",
               "std_f1","n_conditions"]].to_string(index=False))

    agg.to_csv(OUT_DIR / f"fusion_aggregated_{pct_label}.csv", index=False)
    print(f"Saved: {OUT_DIR}/fusion_aggregated_{pct_label}.csv")

# ---------------------------------------------------------------------------
# Friedman test: are methods significantly different across conditions?
# ---------------------------------------------------------------------------
print("\n--- Friedman Test (non-parametric, F1 across conditions) ---")
for pct_label in ["P90", "P99"]:
    sub = summary_df[summary_df["percentile"] == pct_label].copy()
    pivot = sub.pivot_table(index="condition", columns="method", values="f1")
    # Drop any columns with NaN
    pivot = pivot.dropna(axis=1)
    if pivot.shape[1] < 2:
        print(f"  {pct_label}: Not enough methods for Friedman test.")
        continue
    stat, p = stats.friedmanchisquare(*[pivot[col].values for col in pivot.columns])
    print(f"  {pct_label}: Friedman stat={stat:.3f}  p={p:.4f}  "
          f"({'Significant difference' if p < 0.05 else 'No significant difference'})")

# ---------------------------------------------------------------------------
# Per-defect recall summary (mean across conditions, by method)
# ---------------------------------------------------------------------------
print("\n--- Per-Defect Recall (P90, mean across brightness conditions) ---")
pd_p90 = per_defect_df[per_defect_df["percentile"] == "P90"]
pd_agg = pd_p90.groupby(["method","defect_type"])["recall"].mean().round(4).reset_index()
pd_pivot = pd_agg.pivot(index="defect_type", columns="method", values="recall")
print(pd_pivot.to_string())
pd_pivot.to_csv(OUT_DIR / "fusion_per_defect_recall_P90.csv")
print(f"\nSaved: {OUT_DIR}/fusion_per_defect_recall_P90.csv")

# ---------------------------------------------------------------------------
# Best method selection (empirical ranking)
# ---------------------------------------------------------------------------
print("\n" + "="*70)
print("BEST METHOD SELECTION — Empirical Ranking (P90)")
print("="*70)

sub90 = summary_df[summary_df["percentile"] == "P90"].copy()
agg90 = sub90.groupby("method").agg(
    mean_f1=("f1","mean"),
    mean_recall=("recall","mean"),
    mean_fpr=("fpr","mean"),
    mean_auroc=("auroc","mean"),
    std_f1=("f1","std"),
).round(4).reset_index()

# Composite score: 0.4*F1 + 0.3*Recall + 0.2*(1-FPR) + 0.1*AUROC
agg90["composite"] = (0.4 * agg90["mean_f1"]
                    + 0.3 * agg90["mean_recall"]
                    + 0.2 * (1 - agg90["mean_fpr"])
                    + 0.1 * agg90["mean_auroc"]).round(4)

agg90 = agg90.sort_values("composite", ascending=False)
print(agg90[["method","composite","mean_f1","mean_recall","mean_fpr","mean_auroc","std_f1"]].to_string(index=False))
agg90.to_csv(OUT_DIR / "fusion_ranking_P90.csv", index=False)
print(f"\nSaved: {OUT_DIR}/fusion_ranking_P90.csv")

best = agg90.iloc[0]
print(f"\n★ BEST METHOD: {best['method']}")
print(f"   Composite={best['composite']:.4f}  F1={best['mean_f1']:.4f}  "
      f"Recall={best['mean_recall']:.4f}  FPR={best['mean_fpr']:.4f}  "
      f"AUROC={best['mean_auroc']:.4f}  std_F1={best['std_f1']:.4f}")

print("\nDone.")
