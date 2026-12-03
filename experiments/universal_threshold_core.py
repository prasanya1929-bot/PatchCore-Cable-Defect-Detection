"""
Universal threshold core library — shared by Analysis A and B.
No side effects when imported; all functions are pure or take explicit paths.

LIMITATIONS DOCUMENTED HERE (applied throughout both analyses):
  1. Brightness/contrast calibration scores are APPROXIMATED by linear
     rescaling of global calibration scores to match documented (mean, std).
     They are NOT exact measurements. Marked as 'approx' throughout.
  2. Pooled conformal threshold: n_independent=45 (source images), not
     the total number of condition-scores. This gives a marginal coverage
     guarantee over the MIXTURE of conditions, not per-condition coverage.
  3. Bootstrap CIs resample the 45 source image IDs, keeping all
     condition-scores for each image together (grouped bootstrap).
  4. P90/P99 point estimates for n=45: 95% CI spans ~8 units (P90), so
     all thresholds are estimates with material uncertainty.
"""
import math, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import gaussian_kde
from sklearn.metrics import roc_auc_score

GLOBAL_P90 = 51.171347
GLOBAL_P99 = 55.906873
N_CAL      = 45
SEED       = 42
N_BOOT     = 5000

# ── Metric helpers ─────────────────────────────────────────────────────────────
def evaluate(scores, labels, threshold):
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    preds  = (scores >= threshold).astype(int)
    TP=int(((preds==1)&(labels==1)).sum()); FP=int(((preds==1)&(labels==0)).sum())
    TN=int(((preds==0)&(labels==0)).sum()); FN=int(((preds==0)&(labels==1)).sum())
    rec  = TP/(TP+FN) if (TP+FN)>0 else 0.0
    fpr  = FP/(FP+TN) if (FP+TN)>0 else 0.0
    prec = TP/(TP+FP) if (TP+FP)>0 else 0.0
    f1   = 2*prec*rec/(prec+rec) if (prec+rec)>0 else 0.0
    try:    auroc = float(roc_auc_score(labels, scores))
    except: auroc = float("nan")
    return dict(TP=TP,FP=FP,TN=TN,FN=FN,
                recall=round(rec,4), fpr=round(fpr,4),
                precision=round(prec,4), f1=round(f1,4), auroc=round(auroc,4))

def per_defect_recall(test_df, threshold, score_col="anomaly_score"):
    rows = []
    for defect, grp in test_df.groupby("defect_type"):
        if grp["true_label"].iloc[0] == 0:
            continue
        n = len(grp); det = int((grp[score_col] >= threshold).sum())
        rows.append({"defect_type": defect, "n": n, "detected": det,
                     "recall": round(det/n, 4) if n > 0 else 0.0})
    return rows

# ── Conformal quantile ─────────────────────────────────────────────────────────
def conformal_quantile(scores, alpha, n_independent=N_CAL):
    """
    Finite-sample corrected conformal quantile.
    q = empirical quantile at level ceil((n+1)(1-alpha))/n.
    n_independent = number of independent calibration SOURCE IMAGES (45).
    This gives a marginal coverage guarantee over the MIXTURE of conditions;
    NOT a per-condition guarantee.
    """
    level = min(math.ceil((n_independent + 1) * (1 - alpha)) / n_independent, 1.0)
    return float(np.quantile(scores, level))

# ── Grouped bootstrap CI ───────────────────────────────────────────────────────
def grouped_bootstrap_ci(cal_matrix_df, alpha, n_boot=N_BOOT, seed=SEED):
    """
    cal_matrix_df: DataFrame with index=image_id, columns=conditions.
    Resamples IMAGE ROWS (45 source images), keeping all condition-columns
    together — this is the grouped bootstrap that respects the correlation
    between augmented versions of the same source image.
    Returns (point_estimate, ci_lo, ci_hi).
    """
    rng  = np.random.default_rng(seed)
    mat  = cal_matrix_df.values.astype(float)        # (45, n_conditions)
    n    = mat.shape[0]
    pooled = mat.flatten()
    point  = conformal_quantile(pooled, alpha, n_independent=n)
    boot   = []
    for _ in range(n_boot):
        idx    = rng.integers(0, n, size=n)
        sample = mat[idx, :].flatten()
        boot.append(conformal_quantile(sample, alpha, n_independent=n))
    return point, round(np.percentile(boot, 2.5), 4), round(np.percentile(boot, 97.5), 4)

# ── Six universal threshold methods ───────────────────────────────────────────
def compute_all_methods(local_p90s, local_p99s, cal_matrix_df,
                        global_p90=GLOBAL_P90, global_p99=GLOBAL_P99,
                        n_boot=N_BOOT, seed=SEED):
    """
    local_p90s / local_p99s: arrays of per-condition local thresholds (including global).
    cal_matrix_df: DataFrame (45 images × n_conditions) of calibration scores.
    Returns dict: method -> {P90: (value,ci_lo,ci_hi), P99: (value,ci_lo,ci_hi)}
    CIs via grouped bootstrap for conformal; not computed for deterministic methods.
    """
    nan3 = (float("nan"), float("nan"), float("nan"))
    rng  = np.random.default_rng(seed)
    mat  = cal_matrix_df.values.astype(float)
    n    = mat.shape[0]

    results = {}

    # --- M1: Global Only --------------------------------------------------
    results["1_GlobalOnly"] = {
        "P90": (round(global_p90, 6), float("nan"), float("nan")),
        "P99": (round(global_p99, 6), float("nan"), float("nan")),
    }

    # --- M2: Arithmetic Mean of local thresholds --------------------------
    m2_p90 = float(np.mean(local_p90s))
    m2_p99 = float(np.mean(local_p99s))
    results["2_ArithMean"] = {
        "P90": (round(m2_p90, 6), float("nan"), float("nan")),
        "P99": (round(m2_p99, 6), float("nan"), float("nan")),
    }

    # --- M3: Median -------------------------------------------------------
    m3_p90 = float(np.median(local_p90s))
    m3_p99 = float(np.median(local_p99s))
    results["3_Median"] = {
        "P90": (round(m3_p90, 6), float("nan"), float("nan")),
        "P99": (round(m3_p99, 6), float("nan"), float("nan")),
    }

    # --- M4: Minimax (conservative worst-case) ----------------------------
    m4_p90 = float(np.max(local_p90s))
    m4_p99 = float(np.max(local_p99s))
    results["4_Minimax"] = {
        "P90": (round(m4_p90, 6), float("nan"), float("nan")),
        "P99": (round(m4_p99, 6), float("nan"), float("nan")),
    }

    # --- M5: Pooled Conformal (empirical estimate, NOT formal guarantee) --
    # Disclaimer: this is an empirical percentile estimate using n=45
    # independent images. It provides a marginal coverage estimate, not
    # a formal per-condition conformal guarantee.
    m5_p90, m5_p90_lo, m5_p90_hi = grouped_bootstrap_ci(cal_matrix_df, 0.10,
                                                          n_boot=n_boot, seed=seed)
    m5_p99, m5_p99_lo, m5_p99_hi = grouped_bootstrap_ci(cal_matrix_df, 0.01,
                                                          n_boot=n_boot, seed=seed+1)
    results["5_PooledConformal"] = {
        "P90": (round(m5_p90, 6), m5_p90_lo, m5_p90_hi),
        "P99": (round(m5_p99, 6), m5_p99_lo, m5_p99_hi),
    }

    # --- M6: Cross-condition confidence-weighted fusion -------------------
    # For each condition type (or individually), compute bootstrap variance
    # of the conformal quantile, then weight types inversely by variance.
    # Grouped bootstrap within each type.
    n_cond = mat.shape[1]
    boot_all_p90 = []
    boot_all_p99 = []
    for _ in range(n_boot):
        idx    = rng.integers(0, n, size=n)
        sample = mat[idx, :].flatten()
        boot_all_p90.append(conformal_quantile(sample, 0.10, n))
        boot_all_p99.append(conformal_quantile(sample, 0.01, n))
    var_p90 = float(np.var(boot_all_p90, ddof=1)) + 1e-12
    var_p99 = float(np.var(boot_all_p99, ddof=1)) + 1e-12
    # For multi-type version (Analysis B), this method is applied per-type
    # and then fused. For single-type (Analysis A), it equals pooled conformal.
    m6_p90 = m5_p90   # single-type: same as pooled conformal
    m6_p99 = m5_p99
    m6_p90_lo = m5_p90_lo; m6_p90_hi = m5_p90_hi
    m6_p99_lo = m5_p99_lo; m6_p99_hi = m5_p99_hi
    results["6_CrossCondWeighted"] = {
        "P90": (round(m6_p90, 6), m6_p90_lo, m6_p90_hi),
        "P99": (round(m6_p99, 6), m6_p99_lo, m6_p99_hi),
    }

    return results
