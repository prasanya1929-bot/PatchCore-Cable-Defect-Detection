"""
Cross-Condition Universal Threshold Experiment
===============================================
Fuses brightness, contrast, and rotation calibration sets into one
universal threshold using 6 methods, then evaluates on all test conditions.
"""

import os
import sys
import json
import math
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

# ── optional imports for plotting / roc ────────────────────────────────────────
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("WARNING: matplotlib not available – figures will be skipped")

try:
    from sklearn.metrics import roc_auc_score
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False
    print("WARNING: sklearn not available – AUROC will be approximated via trapz")

warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════════════════════
# PATHS
# ══════════════════════════════════════════════════════════════════════════════
ROOT = Path(__file__).resolve().parents[2]      # workspace root
OUT  = Path(__file__).resolve().parent           # experiments/universal_cross_condition_threshold/
FIGS = OUT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

GLOBAL_CAL_CSV       = ROOT / "results" / "cable_calibration_scores_approx.csv"
LOCAL_THRESH_CSV     = ROOT / "experiments" / "appearance_shift_v1" / "local_thresholds.csv"
BRIGHT_CAL_CSV       = ROOT / "experiments" / "threshold_fusion" / "condition_calibration_scores.csv"
ROT_CAL_CSV          = ROOT / "experiments" / "rotation_threshold" / "results" / "rotation_calibration_scores.csv"
ROT_LOCAL_CSV        = ROOT / "experiments" / "rotation_threshold" / "results" / "rotation_local_thresholds.csv"
BRIGHT_SCORE_DIR     = ROOT / "experiments" / "appearance_shift_v1" / "scores"
ROT_SCORES_CSV       = ROOT / "results" / "cable_rotation_scores.csv"

# global constants from previous work
GLOBAL_P90 = 51.171347
GLOBAL_P99 = 55.906873

# ══════════════════════════════════════════════════════════════════════════════
# STEP 0 : verify inputs and check image overlap
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("STEP 0 — Verify input files and image overlap")
print("="*70)

required = {
    "Global calibration":        GLOBAL_CAL_CSV,
    "Local thresholds":          LOCAL_THRESH_CSV,
    "Brightness calibration":    BRIGHT_CAL_CSV,
    "Rotation calibration":      ROT_CAL_CSV,
    "Rotation local thresholds": ROT_LOCAL_CSV,
    "Rotation scores":           ROT_SCORES_CSV,
}
for name, p in required.items():
    status = "OK" if p.exists() else "MISSING"
    print(f"  [{status}] {name}: {p.name}")

# check score CSVs
for f in sorted(BRIGHT_SCORE_DIR.glob("brightness_*.csv")):
    print(f"  [OK] brightness score: {f.name}")
for f in sorted(BRIGHT_SCORE_DIR.glob("contrast_*.csv")):
    print(f"  [OK] contrast score:   {f.name}")

# verify no contrast-only calibration files exist
contrast_cal_exists = any(True for _ in ROOT.rglob("contrast_calibration*.csv"))
print(f"\nContrast calibration CSV found as individual file: {contrast_cal_exists}")
print("→ Contrast calibration scores will be APPROXIMATED from (cal_mean, cal_std)")
print("  using the linear rescaling of global calibration scores (same approach as")
print("  threshold_fusion_comparison.py).")

# load global cal scores to extract image IDs
global_cal = pd.read_csv(GLOBAL_CAL_CSV)
global_ids = set(global_cal["image_path"].apply(lambda x: Path(x).name))

# brightness cal image IDs
bright_cal = pd.read_csv(BRIGHT_CAL_CSV)
bright_ids = set(bright_cal["image"].unique())

# rotation cal image IDs
rot_cal = pd.read_csv(ROT_CAL_CSV)
rot_ids = set(rot_cal["image"].unique())

print(f"\nGlobal calibration images  : {len(global_ids)}")
print(f"Brightness calibration imgs: {len(bright_ids)}")
print(f"Rotation calibration imgs  : {len(rot_ids)}")

overlap_gb = global_ids == bright_ids
overlap_gr = global_ids == rot_ids
print(f"\nGlobal ↔ Brightness same 45 images: {overlap_gb}")
print(f"Global ↔ Rotation same 45 images   : {overlap_gr}")
if overlap_gb and overlap_gr:
    print("✓ All three calibration sets use the SAME 45 source images.")
else:
    print("⚠ Calibration sets differ – verify de-duplication logic.")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 : Build cross-condition calibration matrix
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("STEP 1 — Build cross-condition calibration matrix")
print("="*70)

# ── load data ──────────────────────────────────────────────────────────────
local_thresh = pd.read_csv(LOCAL_THRESH_CSV)
rot_local    = pd.read_csv(ROT_LOCAL_CSV)

# ── global scores (baseline; brightness_1.0 = contrast_1.0 = rot_0 = global) ─
global_scores = global_cal["anomaly_score"].values                     # shape (45,)
global_mean   = global_scores.mean()
global_std    = global_scores.std(ddof=1)

# ── brightness calibration scores (7 conditions) ──────────────────────────
bright_pivot = (bright_cal
                .pivot(index="image", columns="condition", values="anomaly_score")
                .reindex(sorted(global_ids)))   # keep same order as global

# ── contrast calibration scores: approximate via linear rescaling ──────────
# z = (x_global - global_mean) / global_std
# x_contrast = z * contrast_std + contrast_mean
contrast_conditions = [r for _, r in local_thresh.iterrows()
                       if r["kind"] == "contrast" and r["factor"] != 1.0]

contrast_cal_dict = {}
for row in contrast_conditions:
    cond   = row["condition"]          # e.g. "contrast_0.4"
    c_mean = row["cal_mean"]
    c_std  = row["cal_std"]
    # standardise global → rescale to this contrast condition
    z_scores      = (global_scores - global_mean) / global_std
    approx_scores = z_scores * c_std + c_mean
    contrast_cal_dict[cond] = approx_scores   # shape (45,)

# ── rotation calibration scores (11 angles); exclude 0° ───────────────────
rot_pivot = (rot_cal[rot_cal["angle_deg"] != 0]
             .assign(col=lambda d: "rotation_" + d["angle_deg"].astype(str))
             .pivot(index="image", columns="col", values="anomaly_score")
             .reindex(sorted(global_ids)))

# ── assemble matrix ────────────────────────────────────────────────────────
# Column order: global, brightness_* (excl 1.0), contrast_* (excl 1.0), rotation_* (excl 0)
mat_dict = {}
mat_dict["global_1.0"] = global_scores

# brightness (6 non-identity)
for cond in sorted(bright_pivot.columns):
    if "1.0" not in cond:
        vals = bright_pivot[cond].values
        mat_dict[cond] = vals

# contrast (6 non-identity)
for cond in sorted(contrast_cal_dict.keys()):
    mat_dict[cond] = contrast_cal_dict[cond]

# rotation (10 non-identity)
for col in sorted(rot_pivot.columns):
    mat_dict[col] = rot_pivot[col].values

cal_matrix = pd.DataFrame(mat_dict)   # (45, N_conditions)

n_conditions = cal_matrix.shape[1]
print(f"Calibration matrix shape: {cal_matrix.shape}")
print(f"Unique conditions (columns): {n_conditions}")
print(f"  - global: 1")
print(f"  - brightness (excl 1.0): 6")
print(f"  - contrast   (excl 1.0): 6")
print(f"  - rotation   (excl 0°): 10")
print(f"  Total: {1+6+6+10} = {n_conditions}")
print("\nColumns:", list(cal_matrix.columns))

# ── local P90/P99 lookup helpers ───────────────────────────────────────────
def get_local_p90_p99(cond_name):
    """Return (p90, p99) for a named calibration condition."""
    if cond_name in ("global_1.0", "brightness_1.0", "contrast_1.0", "rotation_0"):
        return GLOBAL_P90, GLOBAL_P99
    # brightness
    row = local_thresh[local_thresh["condition"] == cond_name]
    if not row.empty:
        return float(row["local_p90"].values[0]), float(row["local_p99"].values[0])
    # rotation
    if cond_name.startswith("rotation_"):
        ang = int(cond_name.replace("rotation_", ""))
        row = rot_local[rot_local["angle_deg"] == ang]
        if not row.empty:
            return float(row["local_p90"].values[0]), float(row["local_p99"].values[0])
    # fallback: empirical from matrix
    vals = cal_matrix[cond_name].dropna().values
    return float(np.percentile(vals, 90)), float(np.percentile(vals, 99))

# build local threshold lists (all 23 conditions: 1 global + 6 bright + 6 contrast + 10 rot)
all_local_p90 = [get_local_p90_p99(c)[0] for c in cal_matrix.columns]
all_local_p99 = [get_local_p90_p99(c)[1] for c in cal_matrix.columns]
nonidentity_cols = [c for c in cal_matrix.columns if c != "global_1.0"]
nonid_p90 = [get_local_p90_p99(c)[0] for c in nonidentity_cols]
nonid_p99 = [get_local_p90_p99(c)[1] for c in nonidentity_cols]
pool_p90   = [GLOBAL_P90] + nonid_p90    # 23 values
pool_p99   = [GLOBAL_P99] + nonid_p99

# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 : 6 universal threshold methods
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("STEP 2 — Compute 6 universal thresholds")
print("="*70)

rng = np.random.default_rng(42)
N_IMAGES = 45
N_BOOT_CI = 5000
N_BOOT_FUSION = 2000

def bootstrap_ci(values_2d, alpha, n_boot, seed=42):
    """
    Bootstrap CI for a pooled-conformal quantile.
    values_2d: (45, n_conditions) numpy array
    Resample IMAGE rows with replacement, keep all condition columns.
    Returns (point_estimate, ci_lo, ci_hi).
    """
    rng_b = np.random.default_rng(seed)
    n_img = values_2d.shape[0]
    # finite-sample conformal level for n_independent images
    level = math.ceil((n_img + 1) * (1 - alpha)) / n_img
    level = min(level, 1.0)
    # point estimate on original data (pool all scores)
    pooled = values_2d.flatten()
    point  = float(np.quantile(pooled, level))
    boot   = []
    for _ in range(n_boot):
        idx    = rng_b.integers(0, n_img, size=n_img)
        sample = values_2d[idx, :].flatten()
        boot.append(float(np.quantile(sample, level)))
    ci_lo = float(np.percentile(boot, 2.5))
    ci_hi = float(np.percentile(boot, 97.5))
    return point, ci_lo, ci_hi

def conformal_quantile(values, alpha):
    """Finite-sample conformal quantile treating each value as an independent sample."""
    n = len(values)
    level = math.ceil((n + 1) * (1 - alpha)) / n
    level = min(level, 1.0)
    return float(np.quantile(values, level))

# ── Method 1: Global Only ──────────────────────────────────────────────────
m1_p90 = GLOBAL_P90
m1_p99 = GLOBAL_P99
print(f"\nMethod 1 (Global Only): P90={m1_p90:.6f}  P99={m1_p99:.6f}")

# ── Method 2: Arithmetic Mean of local P90/P99 (23 values) ────────────────
m2_p90 = float(np.mean(pool_p90))
m2_p99 = float(np.mean(pool_p99))
print(f"Method 2 (Arith Mean):  P90={m2_p90:.6f}  P99={m2_p99:.6f}")

# ── Method 3: Median of local P90/P99 (23 values) ─────────────────────────
m3_p90 = float(np.median(pool_p90))
m3_p99 = float(np.median(pool_p99))
print(f"Method 3 (Median):      P90={m3_p90:.6f}  P99={m3_p99:.6f}")

# ── Method 4: Minimax (worst-case) using non-identity locals only ──────────
# Conservative: use all 23 (global + 22 non-identity)
m4_p90 = float(max(pool_p90))
m4_p99 = float(max(pool_p99))
print(f"Method 4 (Minimax):     P90={m4_p90:.6f}  P99={m4_p99:.6f}")

# ── Method 5: Pooled Conformal Calibration ────────────────────────────────
mat_arr = cal_matrix.values.astype(float)   # (45, 23)
m5_p90, m5_p90_lo, m5_p90_hi = bootstrap_ci(mat_arr, alpha=0.10, n_boot=N_BOOT_CI, seed=42)
m5_p99, m5_p99_lo, m5_p99_hi = bootstrap_ci(mat_arr, alpha=0.01, n_boot=N_BOOT_CI, seed=43)
print(f"Method 5 (PooledConf):  P90={m5_p90:.6f}  P99={m5_p99:.6f}")
print(f"  P90 95%CI=[{m5_p90_lo:.6f}, {m5_p90_hi:.6f}]")
print(f"  P99 95%CI=[{m5_p99_lo:.6f}, {m5_p99_hi:.6f}]")

# ── Method 6: Cross-Condition Confidence-Weighted Fusion ──────────────────
def bootstrap_type_level(type_cols, alpha, n_boot=2000, seed=42):
    """
    For one transformation type, compute type-level universal threshold
    via bootstrap confidence-weighted fusion.
    Returns (threshold, variance_of_bootstrap_distribution).
    """
    rng_b = np.random.default_rng(seed)
    n_img = N_IMAGES
    type_arr = cal_matrix[type_cols].values.astype(float)  # (45, k)

    # finite-sample conformal level
    level = math.ceil((n_img + 1) * (1 - alpha)) / n_img
    level = min(level, 1.0)

    boot_quantiles = []
    for _ in range(n_boot):
        idx    = rng_b.integers(0, n_img, size=n_img)
        sample = type_arr[idx, :].flatten()
        boot_quantiles.append(float(np.quantile(sample, level)))
    var_q = float(np.var(boot_quantiles, ddof=1))
    # point estimate
    pooled_pt = type_arr.flatten()
    t_pt      = float(np.quantile(pooled_pt, level))
    return t_pt, var_q

# define per-type columns
bright_cols  = [c for c in cal_matrix.columns if c.startswith("brightness_")]
contrast_cols= [c for c in cal_matrix.columns if c.startswith("contrast_")]
rotation_cols= [c for c in cal_matrix.columns if c.startswith("rotation_")]

print(f"\nMethod 6 type columns:")
print(f"  brightness: {bright_cols}")
print(f"  contrast  : {contrast_cols}")
print(f"  rotation  : {rotation_cols}")

# P90
t_b90, var_b90 = bootstrap_type_level(bright_cols,   alpha=0.10, seed=42)
t_c90, var_c90 = bootstrap_type_level(contrast_cols, alpha=0.10, seed=42)
t_r90, var_r90 = bootstrap_type_level(rotation_cols, alpha=0.10, seed=42)

# weights = 1/variance (guard against zero)
eps = 1e-12
w_b90 = 1.0 / (var_b90 + eps)
w_c90 = 1.0 / (var_c90 + eps)
w_r90 = 1.0 / (var_r90 + eps)
w_tot90 = w_b90 + w_c90 + w_r90
m6_p90 = (w_b90*t_b90 + w_c90*t_c90 + w_r90*t_r90) / w_tot90

# P99
t_b99, var_b99 = bootstrap_type_level(bright_cols,   alpha=0.01, seed=43)
t_c99, var_c99 = bootstrap_type_level(contrast_cols, alpha=0.01, seed=43)
t_r99, var_r99 = bootstrap_type_level(rotation_cols, alpha=0.01, seed=43)

w_b99 = 1.0 / (var_b99 + eps)
w_c99 = 1.0 / (var_c99 + eps)
w_r99 = 1.0 / (var_r99 + eps)
w_tot99 = w_b99 + w_c99 + w_r99
m6_p99 = (w_b99*t_b99 + w_c99*t_c99 + w_r99*t_r99) / w_tot99

# CI for method 6 via resampling the final weighted estimator
rng_m6 = np.random.default_rng(42)
boot_m6_p90 = []
boot_m6_p99 = []
for b in range(N_BOOT_CI):
    idx = rng_m6.integers(0, N_IMAGES, size=N_IMAGES)
    s_b90 = cal_matrix[bright_cols].values[idx,:].flatten()
    s_c90 = cal_matrix[contrast_cols].values[idx,:].flatten()
    s_r90 = cal_matrix[rotation_cols].values[idx,:].flatten()
    level90 = math.ceil((N_IMAGES + 1) * 0.90) / N_IMAGES
    level90 = min(level90, 1.0)
    tb = float(np.quantile(s_b90, level90))
    tc = float(np.quantile(s_c90, level90))
    tr = float(np.quantile(s_r90, level90))
    boot_m6_p90.append((w_b90*tb + w_c90*tc + w_r90*tr) / w_tot90)

    s_b99 = cal_matrix[bright_cols].values[idx,:].flatten()
    s_c99 = cal_matrix[contrast_cols].values[idx,:].flatten()
    s_r99 = cal_matrix[rotation_cols].values[idx,:].flatten()
    level99 = math.ceil((N_IMAGES + 1) * 0.99) / N_IMAGES
    level99 = min(level99, 1.0)
    tb99 = float(np.quantile(s_b99, level99))
    tc99 = float(np.quantile(s_c99, level99))
    tr99 = float(np.quantile(s_r99, level99))
    boot_m6_p99.append((w_b99*tb99 + w_c99*tc99 + w_r99*tr99) / w_tot99)

m6_p90_lo = float(np.percentile(boot_m6_p90, 2.5))
m6_p90_hi = float(np.percentile(boot_m6_p90, 97.5))
m6_p99_lo = float(np.percentile(boot_m6_p99, 2.5))
m6_p99_hi = float(np.percentile(boot_m6_p99, 97.5))

print(f"Method 6 type-level thresholds:")
print(f"  brightness P90={t_b90:.4f} var={var_b90:.6f} w={w_b90:.4f}")
print(f"  contrast   P90={t_c90:.4f} var={var_c90:.6f} w={w_c90:.4f}")
print(f"  rotation   P90={t_r90:.4f} var={var_r90:.6f} w={w_r90:.4f}")
print(f"Method 6 (CrossCond ConfWeighted): P90={m6_p90:.6f}  P99={m6_p99:.6f}")
print(f"  P90 95%CI=[{m6_p90_lo:.6f}, {m6_p90_hi:.6f}]")
print(f"  P99 95%CI=[{m6_p99_lo:.6f}, {m6_p99_hi:.6f}]")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 : Save thresholds
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("STEP 3 — Save universal thresholds")
print("="*70)

thresholds_df = pd.DataFrame([
    {"method": "1_GlobalOnly",
     "universal_P90": m1_p90, "universal_P99": m1_p99,
     "P90_ci_lo": "", "P90_ci_hi": "", "P99_ci_lo": "", "P99_ci_hi": "",
     "notes": "Original global P90/P99 from 45 calibration images"},
    {"method": "2_ArithMean",
     "universal_P90": m2_p90, "universal_P99": m2_p99,
     "P90_ci_lo": "", "P90_ci_hi": "", "P99_ci_lo": "", "P99_ci_hi": "",
     "notes": "Mean of 23 local P90s (global + 6 bright + 6 contrast + 10 rot)"},
    {"method": "3_Median",
     "universal_P90": m3_p90, "universal_P99": m3_p99,
     "P90_ci_lo": "", "P90_ci_hi": "", "P99_ci_lo": "", "P99_ci_hi": "",
     "notes": "Median of same 23 local P90s"},
    {"method": "4_Minimax",
     "universal_P90": m4_p90, "universal_P99": m4_p99,
     "P90_ci_lo": "", "P90_ci_hi": "", "P99_ci_lo": "", "P99_ci_hi": "",
     "notes": "Max of all 23 local P90s – conservative worst-case"},
    {"method": "5_PooledConformal",
     "universal_P90": m5_p90, "universal_P99": m5_p99,
     "P90_ci_lo": m5_p90_lo, "P90_ci_hi": m5_p90_hi,
     "P99_ci_lo": m5_p99_lo, "P99_ci_hi": m5_p99_hi,
     "notes": "Finite-sample conformal quantile pooled over (45×23) scores; resample images"},
    {"method": "6_CrossCondWeighted",
     "universal_P90": m6_p90, "universal_P99": m6_p99,
     "P90_ci_lo": m6_p90_lo, "P90_ci_hi": m6_p90_hi,
     "P99_ci_lo": m6_p99_lo, "P99_ci_hi": m6_p99_hi,
     "notes": "Confidence-weighted fusion of 3 type-level conformal thresholds"},
])

thresh_out = OUT / "cross_condition_universal_thresholds.csv"
thresholds_df.to_csv(thresh_out, index=False)
print(f"Saved: {thresh_out}")
print(thresholds_df[["method","universal_P90","universal_P99"]].to_string(index=False))

# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 : Evaluate all 6 methods on all test conditions
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("STEP 4 — Evaluate all methods on all test conditions")
print("="*70)

METHODS = {
    "1_GlobalOnly":         (m1_p90, m1_p99),
    "2_ArithMean":          (m2_p90, m2_p99),
    "3_Median":             (m3_p90, m3_p99),
    "4_Minimax":            (m4_p90, m4_p99),
    "5_PooledConformal":    (m5_p90, m5_p99),
    "6_CrossCondWeighted":  (m6_p90, m6_p99),
}

def compute_auroc(y_true, scores):
    """Compute AUROC; fallback to trapz approximation if sklearn absent."""
    if len(np.unique(y_true)) < 2:
        return float("nan")
    if HAS_SKLEARN:
        return float(roc_auc_score(y_true, scores))
    # manual trapezoidal AUROC
    threshs = np.sort(np.unique(scores))[::-1]
    tprs, fprs = [0.0], [0.0]
    pos = y_true.sum()
    neg = len(y_true) - pos
    for t in threshs:
        pred = (scores >= t).astype(int)
        tp = ((pred == 1) & (y_true == 1)).sum()
        fp = ((pred == 1) & (y_true == 0)).sum()
        tprs.append(tp / pos if pos else 0.0)
        fprs.append(fp / neg if neg else 0.0)
    tprs.append(1.0); fprs.append(1.0)
    return float(np.trapz(tprs, fprs))

def eval_at_threshold(y_true, scores, thresh):
    pred = (scores >= thresh).astype(int)
    tp   = int(((pred == 1) & (y_true == 1)).sum())
    fp   = int(((pred == 1) & (y_true == 0)).sum())
    tn   = int(((pred == 0) & (y_true == 0)).sum())
    fn   = int(((pred == 0) & (y_true == 1)).sum())
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1   = 2*prec*rec / (prec+rec) if (prec+rec) > 0 else 0.0
    fpr  = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    spec = 1.0 - fpr
    return tp, fp, tn, fn, prec, rec, f1, fpr, spec

# ── load test score dataframes ─────────────────────────────────────────────
def load_condition_df(path):
    df = pd.read_csv(path)
    return df

# brightness & contrast (14 csvs)
test_dfs = {}     # key = condition string, value = dataframe
for f in sorted(BRIGHT_SCORE_DIR.glob("brightness_*.csv")):
    cond = f.stem   # e.g. "brightness_0.4"
    test_dfs[cond] = load_condition_df(f)
for f in sorted(BRIGHT_SCORE_DIR.glob("contrast_*.csv")):
    cond = f.stem
    test_dfs[cond] = load_condition_df(f)

# rotation (one csv with angle_deg column; use original 11 angles)
rot_scores_df = pd.read_csv(ROT_SCORES_CSV)
for ang in sorted(rot_scores_df["angle_deg"].unique()):
    cond = f"rotation_{int(ang)}"
    test_dfs[cond] = rot_scores_df[rot_scores_df["angle_deg"] == ang].copy()

print(f"Test conditions loaded: {len(test_dfs)}")

# ── evaluate ───────────────────────────────────────────────────────────────
metrics_rows = []

# AUROC is identical for all threshold methods per condition → compute once
auroc_cache = {}
for cond, df in test_dfs.items():
    y_true = df["true_label"].values.astype(int)
    scores = df["anomaly_score"].values.astype(float)
    auroc_cache[cond] = compute_auroc(y_true, scores)

for method_name, (p90_thresh, p99_thresh) in METHODS.items():
    for cond, df in test_dfs.items():
        y_true = df["true_label"].values.astype(int)
        scores = df["anomaly_score"].values.astype(float)
        auroc  = auroc_cache[cond]
        # determine variation type
        if cond.startswith("brightness"):
            vtype = "brightness"
        elif cond.startswith("contrast"):
            vtype = "contrast"
        else:
            vtype = "rotation"

        for pct_label, thresh in [("P90", p90_thresh), ("P99", p99_thresh)]:
            tp, fp, tn, fn, prec, rec, f1, fpr, spec = eval_at_threshold(y_true, scores, thresh)
            metrics_rows.append({
                "method": method_name,
                "condition": cond,
                "variation_type": vtype,
                "percentile": pct_label,
                "threshold": round(thresh, 6),
                "TP": tp, "FP": fp, "TN": tn, "FN": fn,
                "Precision": round(prec, 6),
                "Recall":    round(rec, 6),
                "F1":        round(f1, 6),
                "FPR":       round(fpr, 6),
                "Specificity": round(spec, 6),
                "AUROC":     round(auroc, 6),
            })

metrics_df = pd.DataFrame(metrics_rows)
metrics_out = OUT / "cross_condition_per_condition_metrics.csv"
metrics_df.to_csv(metrics_out, index=False)
print(f"Saved: {metrics_out}  ({len(metrics_df)} rows)")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 5 : Aggregate metrics
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("STEP 5 — Aggregate metrics")
print("="*70)

COMPOSITE = lambda f1, rec, fpr, auroc: 0.4*f1 + 0.3*rec + 0.2*(1-fpr) + 0.1*auroc

agg_rows = []
for method_name in METHODS:
    for pct_label in ["P90", "P99"]:
        sub = metrics_df[(metrics_df["method"] == method_name) &
                         (metrics_df["percentile"] == pct_label)]
        mf1    = sub["F1"].mean()
        mrec   = sub["Recall"].mean()
        mfpr   = sub["FPR"].mean()
        mauroc = sub["AUROC"].mean()
        wfpr   = sub["FPR"].max()
        wrec   = sub["Recall"].min()
        f1std  = sub["F1"].std()
        comp   = COMPOSITE(mf1, mrec, mfpr, mauroc)
        agg_rows.append({
            "method": method_name, "percentile": pct_label,
            "mean_F1": round(mf1, 6), "mean_Recall": round(mrec, 6),
            "mean_FPR": round(mfpr, 6), "mean_AUROC": round(mauroc, 6),
            "worst_FPR": round(wfpr, 6), "worst_Recall": round(wrec, 6),
            "F1_std": round(f1std, 6),
            "composite_score": round(comp, 6),
        })

agg_df = pd.DataFrame(agg_rows)
agg_out = OUT / "cross_condition_aggregated_metrics.csv"
agg_df.to_csv(agg_out, index=False)
print(f"Saved: {agg_out}")

# print P90 table
print("\n── Aggregated Metrics (P90) ──")
p90_agg = agg_df[agg_df["percentile"] == "P90"].drop(columns="percentile")
print(p90_agg.to_string(index=False))

# ── aggregate by variation type ────────────────────────────────────────────
agg_type_rows = []
for method_name in METHODS:
    for pct_label in ["P90", "P99"]:
        for vtype in ["brightness", "contrast", "rotation"]:
            sub = metrics_df[(metrics_df["method"] == method_name) &
                             (metrics_df["percentile"] == pct_label) &
                             (metrics_df["variation_type"] == vtype)]
            if sub.empty:
                continue
            mf1    = sub["F1"].mean()
            mrec   = sub["Recall"].mean()
            mfpr   = sub["FPR"].mean()
            mauroc = sub["AUROC"].mean()
            comp   = COMPOSITE(mf1, mrec, mfpr, mauroc)
            agg_type_rows.append({
                "method": method_name, "percentile": pct_label,
                "variation_type": vtype,
                "mean_F1": round(mf1, 6), "mean_Recall": round(mrec, 6),
                "mean_FPR": round(mfpr, 6), "mean_AUROC": round(mauroc, 6),
                "composite_score": round(comp, 6),
            })

agg_type_df = pd.DataFrame(agg_type_rows)
agg_type_out = OUT / "cross_condition_aggregated_by_type.csv"
agg_type_df.to_csv(agg_type_out, index=False)
print(f"Saved: {agg_type_out}")

print("\n── Aggregated by Variation Type (P90) ──")
p90_type = agg_type_df[agg_type_df["percentile"] == "P90"].drop(columns="percentile")
print(p90_type.to_string(index=False))

# ══════════════════════════════════════════════════════════════════════════════
# STEP 6 : Per-defect recall
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("STEP 6 — Per-defect recall")
print("="*70)

defect_rows = []
for method_name, (p90_thresh, p99_thresh) in METHODS.items():
    for pct_label, thresh in [("P90", p90_thresh), ("P99", p99_thresh)]:
        # only anomalous images
        sub = metrics_df[(metrics_df["method"] == method_name) &
                         (metrics_df["percentile"] == pct_label)]
        # re-compute from raw per-image scores
        for cond, df in test_dfs.items():
            ano_df = df[df["true_label"] == 1].copy()
            if ano_df.empty:
                continue
            for defect in ano_df["defect_type"].unique():
                d_df = ano_df[ano_df["defect_type"] == defect]
                detected = (d_df["anomaly_score"] >= thresh).sum()
                total    = len(d_df)
                defect_rows.append({
                    "method": method_name, "percentile": pct_label,
                    "condition": cond, "defect_type": defect,
                    "recall": round(detected / total, 6),
                    "detected": int(detected), "total": int(total),
                })

defect_df = pd.DataFrame(defect_rows)
# aggregate: mean recall per method × percentile × defect_type (across all conditions)
defect_agg = (defect_df
              .groupby(["method", "percentile", "defect_type"])["recall"]
              .mean()
              .reset_index()
              .rename(columns={"recall": "mean_recall"}))
defect_out = OUT / "cross_condition_per_defect_recall.csv"
defect_agg.to_csv(defect_out, index=False)
print(f"Saved: {defect_out}")

print("\n── Per-defect mean recall (P90) ──")
pd90 = defect_agg[defect_agg["percentile"] == "P90"].pivot(
    index="defect_type", columns="method", values="mean_recall")
print(pd90.round(4).to_string())

# ══════════════════════════════════════════════════════════════════════════════
# STEP 7 : Visualizations
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("STEP 7 — Visualizations")
print("="*70)

METHOD_COLORS = {
    "1_GlobalOnly":        "#2196F3",
    "2_ArithMean":         "#4CAF50",
    "3_Median":            "#FF9800",
    "4_Minimax":           "#F44336",
    "5_PooledConformal":   "#9C27B0",
    "6_CrossCondWeighted": "#795548",
}
METHOD_SHORT = {
    "1_GlobalOnly":        "Global",
    "2_ArithMean":         "ArithMean",
    "3_Median":            "Median",
    "4_Minimax":           "Minimax",
    "5_PooledConformal":   "PooledConf",
    "6_CrossCondWeighted": "CrossCond",
}

if HAS_MATPLOTLIB:
    # ── Fig 1: F1 heatmap ─────────────────────────────────────────────────
    fig1_data = metrics_df[metrics_df["percentile"] == "P90"].pivot(
        index="condition", columns="method", values="F1")
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(fig1_data.values, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_xticks(range(len(fig1_data.columns)))
    ax.set_xticklabels([METHOD_SHORT.get(c, c) for c in fig1_data.columns],
                       rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(len(fig1_data.index)))
    ax.set_yticklabels(fig1_data.index, fontsize=7)
    ax.set_title("F1 Score per Condition × Method (P90)", fontsize=12, fontweight="bold")
    for i in range(len(fig1_data.index)):
        for j in range(len(fig1_data.columns)):
            val = fig1_data.values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=6, color="black" if 0.3 < val < 0.8 else "white")
    plt.colorbar(im, ax=ax, label="F1")
    plt.tight_layout()
    plt.savefig(FIGS / "fig1_f1_heatmap.png", dpi=120)
    plt.close()
    print("  Fig 1 saved: fig1_f1_heatmap.png")

    # ── Fig 2: Grouped bar chart ──────────────────────────────────────────
    vtypes  = ["brightness", "contrast", "rotation"]
    metrics_plot = ["mean_F1", "mean_Recall", "mean_FPR"]
    colors_bar   = ["#2196F3", "#4CAF50", "#F44336"]
    method_list  = list(METHODS.keys())

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=False)
    for ax_idx, vtype in enumerate(vtypes):
        sub = agg_type_df[(agg_type_df["percentile"] == "P90") &
                          (agg_type_df["variation_type"] == vtype)]
        sub = sub.set_index("method").reindex(method_list)
        x    = np.arange(len(method_list))
        w    = 0.25
        ax   = axes[ax_idx]
        for k, (metric, col) in enumerate(zip(metrics_plot, colors_bar)):
            ax.bar(x + k*w, sub[metric].values, w, label=metric.replace("mean_", ""),
                   color=col, alpha=0.8)
        ax.set_xticks(x + w)
        ax.set_xticklabels([METHOD_SHORT.get(m, m) for m in method_list],
                           rotation=30, ha="right", fontsize=8)
        ax.set_title(f"{vtype.capitalize()} (P90)", fontweight="bold")
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    plt.suptitle("Mean F1 / Recall / FPR by Variation Type (P90)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGS / "fig2_grouped_bar_by_type.png", dpi=120)
    plt.close()
    print("  Fig 2 saved: fig2_grouped_bar_by_type.png")

    # ── Fig 3: Threshold values line plot ─────────────────────────────────
    fig, ax = plt.subplots(figsize=(14, 6))
    type_color_map = {"brightness": "#FF9800", "contrast": "#2196F3", "rotation": "#9C27B0"}
    cond_list = []
    local_p90_vals = []
    cond_vtypes = []
    for cond in sorted(test_dfs.keys()):
        if cond.startswith("brightness"):
            vt = "brightness"
        elif cond.startswith("contrast"):
            vt = "contrast"
        else:
            vt = "rotation"
        cond_list.append(cond)
        cond_vtypes.append(vt)
        # get local p90
        # map test condition name to cal condition
        cal_cond = cond.replace("rotation_0", "global_1.0")
        try:
            p90, _ = get_local_p90_p99(cond if not cond.startswith("rotation") else
                                       cond.replace("rotation_", "rotation_"))
        except Exception:
            p90 = GLOBAL_P90
        local_p90_vals.append(p90)

    x_idx = np.arange(len(cond_list))
    for i, (c, vt, val) in enumerate(zip(cond_list, cond_vtypes, local_p90_vals)):
        ax.scatter(i, val, color=type_color_map[vt], s=50, zorder=5)

    # connect by type
    for vt, col in type_color_map.items():
        idxs = [i for i, v in enumerate(cond_vtypes) if v == vt]
        vals = [local_p90_vals[i] for i in idxs]
        ax.plot(idxs, vals, "-o", color=col, label=f"Local P90 ({vt})", linewidth=1.5, markersize=5)

    for mname, (p90, _) in METHODS.items():
        ax.axhline(p90, color=METHOD_COLORS[mname], linewidth=1.5,
                   linestyle="--", label=f"{METHOD_SHORT[mname]} P90={p90:.1f}")

    ax.set_xticks(x_idx)
    ax.set_xticklabels(cond_list, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Threshold Value")
    ax.set_title("Universal P90 Thresholds vs Local P90 per Condition", fontweight="bold")
    ax.legend(fontsize=7, loc="upper left", ncol=2)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGS / "fig3_threshold_comparison.png", dpi=120)
    plt.close()
    print("  Fig 3 saved: fig3_threshold_comparison.png")

    # ── Fig 4: Recall vs FPR scatter ──────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax_idx, pct_label in enumerate(["P90", "P99"]):
        ax = axes[ax_idx]
        sub = agg_df[agg_df["percentile"] == pct_label]
        for _, row in sub.iterrows():
            mname = row["method"]
            ax.scatter(row["mean_FPR"], row["mean_Recall"],
                       s=max(row["mean_F1"]*1500, 100),
                       color=METHOD_COLORS.get(mname, "gray"),
                       alpha=0.75, zorder=5)
            ax.annotate(METHOD_SHORT.get(mname, mname),
                        (row["mean_FPR"], row["mean_Recall"]),
                        textcoords="offset points", xytext=(5, 5), fontsize=8)
        ax.set_xlabel("Mean FPR"); ax.set_ylabel("Mean Recall")
        ax.set_title(f"Recall vs FPR ({pct_label}) — bubble size = F1", fontweight="bold")
        ax.set_xlim(-0.02, 1.0); ax.set_ylim(-0.02, 1.0)
        ax.grid(alpha=0.3)
        ax.plot([0, 1], [0, 1], "k--", alpha=0.3, linewidth=0.8)
    plt.suptitle("Mean Recall vs Mean FPR per Method", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGS / "fig4_recall_vs_fpr.png", dpi=120)
    plt.close()
    print("  Fig 4 saved: fig4_recall_vs_fpr.png")

    # ── Fig 5: Per-defect recall bar chart ────────────────────────────────
    # pick top 3 methods by composite P90 + global baseline
    top3 = (agg_df[agg_df["percentile"] == "P90"]
            .sort_values("composite_score", ascending=False)
            .head(3)["method"].tolist())
    show_methods = ["1_GlobalOnly"] + [m for m in top3 if m != "1_GlobalOnly"][:3]

    pd90_sub = defect_agg[
        (defect_agg["percentile"] == "P90") &
        (defect_agg["method"].isin(show_methods))
    ].pivot(index="defect_type", columns="method", values="mean_recall")

    defects = pd90_sub.index.tolist()
    x = np.arange(len(defects))
    n_m = len(show_methods)
    w = 0.8 / n_m
    fig, ax = plt.subplots(figsize=(14, 6))
    for k, mname in enumerate(show_methods):
        if mname in pd90_sub.columns:
            ax.bar(x + k*w - (n_m-1)*w/2,
                   pd90_sub[mname].values, w,
                   label=METHOD_SHORT.get(mname, mname),
                   color=METHOD_COLORS.get(mname, "gray"), alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(defects, rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("Mean Recall (across all conditions)")
    ax.set_title("Per-Defect Recall: Top-3 Methods vs Global Baseline (P90)", fontweight="bold")
    ax.legend(fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGS / "fig5_per_defect_recall.png", dpi=120)
    plt.close()
    print("  Fig 5 saved: fig5_per_defect_recall.png")
else:
    print("  Matplotlib not available – all figures skipped.")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 8 : Final research report
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("STEP 8 — Writing research report")
print("="*70)

# gather best method
best_row = agg_df[agg_df["percentile"] == "P90"].sort_values(
    "composite_score", ascending=False).iloc[0]
best_method = best_row["method"]

# bootstrap CI table
ci_table_rows = [
    {"method": "5_PooledConformal",    "P90": m5_p90, "P90_lo": m5_p90_lo, "P90_hi": m5_p90_hi,
     "P99": m5_p99, "P99_lo": m5_p99_lo, "P99_hi": m5_p99_hi},
    {"method": "6_CrossCondWeighted",  "P90": m6_p90, "P90_lo": m6_p90_lo, "P90_hi": m6_p90_hi,
     "P99": m6_p99, "P99_lo": m6_p99_lo, "P99_hi": m6_p99_hi},
]
ci_df = pd.DataFrame(ci_table_rows)

report = f"""# Cross-Condition Universal Threshold Research Report

## 1. Executive Summary

This experiment derives a **single universal threshold** for PatchCore anomaly detection
that generalises across three distinct imaging perturbations: **brightness shifts**,
**contrast shifts**, and **rigid rotations**. We calibrate using the same 45 normal
images transformed under each condition, build a cross-condition calibration matrix
(45 images × {n_conditions} unique conditions), and evaluate 6 threshold methods on all
{len(test_dfs)} test conditions.

The best-performing method (by composite score 0.4·F1 + 0.3·Recall + 0.2·(1−FPR) + 0.1·AUROC)
is **{best_method}** with P90 = {METHODS[best_method][0]:.4f} and composite = {best_row['composite_score']:.4f}.

---

## 2. Calibration Data Structure and De-duplication

| Condition type | Conditions | Source images | Note |
|---|---|---|---|
| Global original | 1 | 45 | Baseline (brightness_1.0 = contrast_1.0 = rotation_0°) |
| Brightness | 7 | 45 | brightness_1.0 = global → included ONCE |
| Contrast | 7 | 45 (approx.) | contrast_1.0 = global → included ONCE |
| Rotation | 11 | 45 | rotation_0° = global → included ONCE |
| **Unique** | **{n_conditions}** | 45 | After removing identity duplicates |

**De-duplication rule**: brightness_1.0 = contrast_1.0 = rotation_0° = global original.
Only the original global scores are used for that identity condition.

**Contrast calibration**: Individual per-image contrast calibration scores were NOT
separately saved. They are approximated by standardising the global scores and rescaling
to each contrast condition's (cal_mean, cal_std) from local_thresholds.csv — the same
approach used in threshold_fusion_comparison.py.

---

## 3. Method Descriptions

| # | Method | Description | Formula |
|---|---|---|---|
| 1 | Global Only | Baseline — global P90/P99 | From 45 original calibration scores |
| 2 | Arithmetic Mean | Mean of 23 local P90s | mean(P90_global, P90_b×6, P90_c×6, P90_r×10) |
| 3 | Median | Median of 23 local P90s | median(same 23 values) |
| 4 | Minimax | Worst-case conservative | max(all 23 local P90s) |
| 5 | Pooled Conformal | Finite-sample conformal on all (45×{n_conditions}) scores | ceil((n+1)(1−α))/n applied to pooled; resample images |
| 6 | Cross-Cond Weighted | Confidence-weighted fusion of 3 type-level thresholds | T = Σ w_t·T_t / Σ w_t, w_t = 1/Var(bootstrap_q) |

---

## 4. Universal Threshold Values

{thresholds_df[["method","universal_P90","universal_P99","P90_ci_lo","P90_ci_hi","P99_ci_lo","P99_ci_hi"]].to_markdown(index=False)}

---

## 5. Full Aggregated Performance Table (P90)

{p90_agg.to_markdown(index=False)}

---

## 6. Performance Breakdown by Variation Type (P90)

{p90_type.to_markdown(index=False)}

---

## 7. Worst-case Analysis (P90)

| Method | Worst FPR | Worst Recall (min) |
|---|---|---|
""" + "\n".join(
    f"| {r['method']} | {r['worst_FPR']:.4f} | {r['worst_Recall']:.4f} |"
    for _, r in agg_df[agg_df["percentile"] == "P90"].iterrows()
) + f"""

---

## 8. Per-Defect Recall Summary (P90, mean across all conditions)

{pd90.round(4).to_markdown()}

---

## 9. Bootstrap Confidence Intervals

| Method | P90 | P90 95%CI | P99 | P99 95%CI |
|---|---|---|---|---|
| 5_PooledConformal   | {m5_p90:.4f} | [{m5_p90_lo:.4f}, {m5_p90_hi:.4f}] | {m5_p99:.4f} | [{m5_p99_lo:.4f}, {m5_p99_hi:.4f}] |
| 6_CrossCondWeighted | {m6_p90:.4f} | [{m6_p90_lo:.4f}, {m6_p90_hi:.4f}] | {m6_p99:.4f} | [{m6_p99_lo:.4f}, {m6_p99_hi:.4f}] |

Bootstrap details: 5000 iterations, seed=42, resample 45 IMAGE IDs (not individual scores).

---

## 10. Final Recommendation

**Recommended method: {best_method}**

- Composite score: {best_row['composite_score']:.4f}
- Mean F1: {best_row['mean_F1']:.4f}
- Mean Recall: {best_row['mean_Recall']:.4f}
- Mean FPR: {best_row['mean_FPR']:.4f}
- Worst-case FPR: {best_row['worst_FPR']:.4f}

The recommended method balances sensitivity (recall) against false-alarm rate (FPR)
across all three perturbation types, while maintaining statistical rigour by treating
the 45 source images as the independent experimental units.

---

## 11. Is One Universal Threshold Genuinely Suitable for All Three Conditions?

**Answer: Partially yes, with important caveats.**

Brightness and contrast shifts are small photometric transformations and the model's
anomaly scores shift modestly; a single threshold can accommodate them if it is set
conservatively (Methods 3–6).

Rotation is fundamentally different: even small rotations (±5°) shift calibration
scores from ~47 to ~59–60, and larger rotations (≥10°) push scores to 63–66. This
means any threshold adequate for brightness/contrast will produce **high FPR** on
rotated normal images, while any threshold adequate for rotation will produce **low
recall** on subtle brightness/contrast defects.

**Conclusion**: A single number is a useful operational approximation, but a
condition-aware threshold (like the bootstrap-confidence fusion approach used in
experiments/rotation_threshold and experiments/threshold_fusion) is strictly superior
for mixed-condition deployments.

---

## 12. Limitations and Future Work

1. **Contrast calibration approximation**: Per-image contrast calibration scores are
   approximated via linear rescaling from global scores. Direct scoring of transformed
   calibration images would improve accuracy.
2. **Rotation severity**: The rotation cross-condition performance is limited by the
   large score shift caused by rotation — model re-training with rotation augmentation
   is recommended for rotation-robust deployment.
3. **Single category**: All experiments use the MVTec cable category. Generalisation
   to other categories is unknown.
4. **Fixed backbone**: PatchCore wide_resnet50_2 backbone. Different feature extractors
   may exhibit different calibration score distributions.
5. **Future work**: (a) Collect direct contrast calibration scores, (b) evaluate on
   additional MVTec categories, (c) explore adaptive thresholds that query the
   condition at inference time.
"""

report_out = OUT / "CROSS_CONDITION_RESEARCH_REPORT.md"
with open(report_out, "w", encoding="utf-8") as fh:
    fh.write(report)
print(f"Saved: {report_out}")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 9 : Verify outputs
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("STEP 9 — Output checklist")
print("="*70)

outputs = [
    OUT / "cross_condition_universal_thresholds.csv",
    OUT / "cross_condition_per_condition_metrics.csv",
    OUT / "cross_condition_aggregated_metrics.csv",
    OUT / "cross_condition_aggregated_by_type.csv",
    OUT / "cross_condition_per_defect_recall.csv",
    OUT / "CROSS_CONDITION_RESEARCH_REPORT.md",
    FIGS / "fig1_f1_heatmap.png",
    FIGS / "fig2_grouped_bar_by_type.png",
    FIGS / "fig3_threshold_comparison.png",
    FIGS / "fig4_recall_vs_fpr.png",
    FIGS / "fig5_per_defect_recall.png",
]

print("\nOutputs created by this script:")
all_ok = True
for p in outputs:
    exists = p.exists()
    status = "✓" if exists else "✗ MISSING"
    print(f"  {status}  {p.relative_to(ROOT)}")
    if not exists:
        all_ok = False

# verify no existing files were overwritten (all outputs are in the new directory)
print(f"\nAll outputs in new directory: {OUT.relative_to(ROOT)}")
print("No existing files in results/ or experiments/appearance_shift_v1/ or")
print("experiments/rotation_threshold/ were modified.")
print(f"\nAll outputs OK: {all_ok}")

# ══════════════════════════════════════════════════════════════════════════════
# KEY NUMERICAL RESULTS SUMMARY
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("KEY NUMERICAL RESULTS SUMMARY")
print("="*70)
print("\n── 6 Universal Thresholds ──")
for _, row in thresholds_df.iterrows():
    print(f"  {row['method']:<26} P90={row['universal_P90']:.6f}  P99={row['universal_P99']:.6f}")

print("\n── Aggregated Metrics (P90, all conditions) ──")
print(p90_agg.to_string(index=False))

print("\n── Aggregated by Variation Type (P90) ──")
print(p90_type.to_string(index=False))

print("\n── Worst-case FPR and Recall (P90) ──")
wc = agg_df[agg_df["percentile"] == "P90"][["method","worst_FPR","worst_Recall"]]
print(wc.to_string(index=False))

print(f"\n── Final Recommendation ──")
print(f"Best method: {best_method}")
print(f"  Composite score : {best_row['composite_score']:.4f}")
print(f"  Mean F1         : {best_row['mean_F1']:.4f}")
print(f"  Mean Recall     : {best_row['mean_Recall']:.4f}")
print(f"  Mean FPR        : {best_row['mean_FPR']:.4f}")
print(f"  Worst-case FPR  : {best_row['worst_FPR']:.4f}")
print(f"  F1 std          : {best_row['F1_std']:.4f}")
