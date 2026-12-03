"""
ROTATION THRESHOLD PIPELINE
=============================
Steps 1-7 as requested.

Step 1: Score 45 normal calibration images at 11 rotation angles → 495 scores
Step 2: Angle-specific local P90/P99 thresholds
Step 3: Angle-specific combined thresholds (Bootstrap Confidence-Weighted,
        exact same method as brightness/contrast experiment:
        T = (conf_G * G + conf_L * L) / (conf_G + conf_L)
        where conf = 1 / std(bootstrap percentile), 2000 iterations, seed=42)
Step 4: Evaluate existing rotation test scores (global / local / combined)
Step 5: Universal thresholds — statistically appropriate for 45 correlated images
Step 6: Evaluate universal thresholds across all 11 angles
Step 7: Save all output CSVs

No test labels used for threshold derivation.
No existing files overwritten.
Model, checkpoint, memory bank unchanged.
"""

import warnings; warnings.filterwarnings("ignore")
import torch, numpy as np, pandas as pd
from pathlib import Path
from PIL import Image
from sklearn.metrics import roc_auc_score
from scipy.stats import gaussian_kde
from scipy.stats import binom as sp_binom

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT      = Path(__file__).parent.parent.parent
CKPT      = ROOT / "cable_patchcore_approx.ckpt"
CAL_CSV   = ROOT / "results" / "cable_calibration_scores_approx.csv"
TRAIN_DIR = ROOT / "cable" / "train" / "good"
ROT_SCORES= ROOT / "results" / "cable_rotation_scores.csv"
GLOBAL_CAL= pd.read_csv(CAL_CSV)["anomaly_score"].values.astype(float)

OUT_DIR   = Path(__file__).parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Output files
ROT_CAL_OUT      = OUT_DIR / "rotation_calibration_scores.csv"
ROT_LOCAL_OUT    = OUT_DIR / "rotation_local_thresholds.csv"
ROT_COMBINED_OUT = OUT_DIR / "rotation_combined_thresholds.csv"
ROT_UNIV_OUT     = OUT_DIR / "rotation_universal_thresholds.csv"
ROT_SUMMARY_OUT  = OUT_DIR / "rotation_summary.csv"
ROT_PERDEF_OUT   = OUT_DIR / "rotation_per_defect.csv"
ROT_COMPARE_OUT  = OUT_DIR / "rotation_threshold_comparison.csv"

# Check no conflicts
for p in [ROT_CAL_OUT, ROT_LOCAL_OUT, ROT_COMBINED_OUT,
          ROT_UNIV_OUT, ROT_SUMMARY_OUT, ROT_PERDEF_OUT, ROT_COMPARE_OUT]:
    assert not p.exists(), f"CONFLICT: {p} already exists. Move it first."

# ── Constants ─────────────────────────────────────────────────────────────────
ANGLES        = [-30, -20, -15, -10, -5, 0, 5, 10, 15, 20, 30]
G_P90         = float(np.percentile(GLOBAL_CAL, 90))   # 51.1713
G_P99         = float(np.percentile(GLOBAL_CAL, 99))   # 55.9069
N_CAL         = len(GLOBAL_CAL)                         # 45
G_STD         = float(GLOBAL_CAL.std(ddof=1))           # sample std
FILL_COLOR    = (0, 0, 0)
INTERP        = Image.BILINEAR
EXPAND        = False
N_BOOT        = 2000
BOOT_SEED     = 42

print(f"Global P90={G_P90:.4f}  P99={G_P99:.4f}  n_cal={N_CAL}  std={G_STD:.4f}")

# ── Load calibration image paths (same 45 as all previous experiments) ────────
cal_df    = pd.read_csv(CAL_CSV)
cal_paths = []
for img_path in cal_df["image_path"]:
    fname = Path(img_path).name
    local = TRAIN_DIR / fname
    assert local.exists(), f"Missing: {local}"
    cal_paths.append(local)
assert len(cal_paths) == 45
print(f"Calibration images confirmed: {len(cal_paths)}")

# ════════════════════════════════════════════════════════════════════════════
# STEP 1: Score calibration images at every rotation angle
# ════════════════════════════════════════════════════════════════════════════
print("\n--- STEP 1: Calibration scoring ---")

print("Loading PatchCore model...")
ckpt_data = torch.load(CKPT, map_location="cpu", weights_only=False)
from anomalib.models import Patchcore
model = Patchcore(backbone="wide_resnet50_2", layers=["layer2","layer3"],
                  pre_trained=False, coreset_sampling_ratio=0.1, num_neighbors=9)
model.load_state_dict(ckpt_data, strict=True)
model.eval()
print("Model ready.")

def score_image(pil_img: Image.Image) -> float:
    """Exact pipeline from experiment_rotation.py — no normalization, no resize."""
    arr    = np.asarray(pil_img.convert("RGB"), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(np.ascontiguousarray(arr.transpose(2,0,1))).float().unsqueeze(0)
    with torch.inference_mode():
        out = model.model(tensor)
    return float(out.pred_score.detach().cpu().reshape(-1)[0])

cal_rows = []
for angle in ANGLES:
    angle_scores = []
    for p in cal_paths:
        with Image.open(p) as img:
            img.load()
            if angle != 0:
                rotated = img.rotate(angle, resample=INTERP,
                                     expand=EXPAND, fillcolor=FILL_COLOR)
            else:
                rotated = img.copy()
            s = score_image(rotated)
        angle_scores.append(s)
        cal_rows.append({
            "angle_deg": angle,
            "image":     p.name,
            "anomaly_score": s,
        })
    arr = np.array(angle_scores)
    print(f"  angle={angle:+4d}°  mean={arr.mean():.3f}  std={arr.std():.3f}  "
          f"p90={np.percentile(arr,90):.3f}  p99={np.percentile(arr,99):.3f}")

cal_df_out = pd.DataFrame(cal_rows)
cal_df_out.to_csv(ROT_CAL_OUT, index=False)
print(f"Saved: {ROT_CAL_OUT}  ({len(cal_df_out)} rows)")

# Build pivot: 45 images × 11 angles
cal_pivot = cal_df_out.pivot(index="image", columns="angle_deg", values="anomaly_score")
image_names = cal_pivot.index.tolist()  # 45 image filenames

# ════════════════════════════════════════════════════════════════════════════
# STEP 2: Angle-specific local thresholds
# ════════════════════════════════════════════════════════════════════════════
print("\n--- STEP 2: Local thresholds per angle ---")

local_rows = []
for angle in ANGLES:
    arr = cal_pivot[angle].values.astype(float)
    local_rows.append({
        "angle_deg":    angle,
        "n_cal":        len(arr),
        "cal_mean":     round(float(arr.mean()), 4),
        "cal_std":      round(float(arr.std(ddof=1)), 4),
        "cal_min":      round(float(arr.min()), 4),
        "cal_max":      round(float(arr.max()), 4),
        "local_p90":    round(float(np.percentile(arr, 90)), 6),
        "local_p99":    round(float(np.percentile(arr, 99)), 6),
    })
    print(f"  angle={angle:+4d}°  local_p90={local_rows[-1]['local_p90']:.4f}  "
          f"local_p99={local_rows[-1]['local_p99']:.4f}  "
          f"mean={local_rows[-1]['cal_mean']:.3f}  std={local_rows[-1]['cal_std']:.3f}")

local_df = pd.DataFrame(local_rows)
local_df.to_csv(ROT_LOCAL_OUT, index=False)
print(f"Saved: {ROT_LOCAL_OUT}  ({len(local_df)} rows)")

# ════════════════════════════════════════════════════════════════════════════
# STEP 3: Angle-specific combined thresholds
# (Bootstrap Confidence-Weighted — exact formula from brightness experiment)
# T = (conf_G * G + conf_L * L) / (conf_G + conf_L)
# conf = 1 / std(bootstrap percentile distribution)
# 2000 iterations, seed=42, independent bootstrap of each cal set
# ════════════════════════════════════════════════════════════════════════════
print("\n--- STEP 3: Combined thresholds (Bootstrap Confidence-Weighted) ---")

def bootstrap_confidence_weighted(G, L, cal_global, cal_local, pct,
                                   n_boot=N_BOOT, seed=BOOT_SEED):
    """
    Exact replica of method_3_bootstrap_confidence_weighted from
    threshold_fusion_comparison.py.
    conf = 1 / (std of bootstrapped percentile + 1e-9)
    T = (conf_G * G + conf_L * L) / (conf_G + conf_L)
    """
    rng = np.random.default_rng(seed)
    boot_G = np.array([
        np.percentile(rng.choice(cal_global, size=len(cal_global), replace=True), pct)
        for _ in range(n_boot)])
    boot_L = np.array([
        np.percentile(rng.choice(cal_local, size=len(cal_local), replace=True), pct)
        for _ in range(n_boot)])
    std_G  = boot_G.std() + 1e-9
    std_L  = boot_L.std() + 1e-9
    conf_G = 1.0 / std_G
    conf_L = 1.0 / std_L
    T      = (conf_G * G + conf_L * L) / (conf_G + conf_L)
    return float(T), float(conf_G), float(conf_L), float(std_G), float(std_L)

combined_rows = []
for _, row in local_df.iterrows():
    angle      = int(row["angle_deg"])
    cal_local  = cal_pivot[angle].values.astype(float)

    for pct_val, pct_label, G, L in [
        (90, "P90", G_P90, float(row["local_p90"])),
        (99, "P99", G_P99, float(row["local_p99"])),
    ]:
        T, cG, cL, sG, sL = bootstrap_confidence_weighted(
            G, L, GLOBAL_CAL, cal_local, pct=pct_val)
        w_G = cG / (cG + cL)
        w_L = cL / (cG + cL)
        combined_rows.append({
            "angle_deg":        angle,
            "percentile":       pct_label,
            "global_threshold": round(G, 6),
            "local_threshold":  round(L, 6),
            "combined_threshold": round(T, 6),
            "conf_G":           round(cG, 4),
            "conf_L":           round(cL, 4),
            "weight_G":         round(w_G, 4),
            "weight_L":         round(w_L, 4),
            "std_G":            round(sG, 4),
            "std_L":            round(sL, 4),
        })
        print(f"  angle={angle:+4d}°  {pct_label}  G={G:.4f}  L={L:.4f}  "
              f"T={T:.4f}  wG={w_G:.3f}  wL={w_L:.3f}")

combined_df = pd.DataFrame(combined_rows)
combined_df.to_csv(ROT_COMBINED_OUT, index=False)
print(f"Saved: {ROT_COMBINED_OUT}  ({len(combined_df)} rows)")

# ════════════════════════════════════════════════════════════════════════════
# STEP 5: Universal thresholds (done before Step 4 so we can evaluate together)
#
# Two statistically justified methods:
#
# A. Pooled Conformal Calibration (image-cluster-aware)
#    - Pool all 45×11 = 495 calibration scores into one distribution
#    - Apply finite-sample conformal quantile with n_independent=45
#      (images are the independent units; angles are dependent copies)
#    - Bootstrap CI resamples IMAGE IDs (not individual scores) so all
#      11 angle-copies of each image move together — preserves correlation
#
# B. Minimax (conservative upper bound)
#    - max(local P90 across all 11 angles)
#    - Guarantees: for any angle in the calibration set, the P90 normal
#      score is at or below this threshold. Worst-case FPR controlled.
#    - Cost: recall drops at easy angles (0°) where normal scores are low
#
# We also include the corrected Median Fusion (13-unique-condition pool)
# and Arithmetic Mean as reference points.
# ════════════════════════════════════════════════════════════════════════════
print("\n--- STEP 5: Universal thresholds ---")

all_local_p90 = local_df["local_p90"].values.astype(float)
all_local_p99 = local_df["local_p99"].values.astype(float)

# ── 5A: Pooled conformal calibration ─────────────────────────────────────────
# Pool: all 45×11 = 495 scores.
# angle=0 is the original; we include it (not a duplicate — it IS
# the original unaugmented calibration, same as global_cal at angle=0).
# We do NOT separately add global_cal because angle=0 calibration
# IS already the original images at 0° rotation — identical to global_cal.
pooled = cal_pivot.values.flatten().astype(float)  # 495 scores

# Verify: angle=0 scores should match global_cal exactly
angle0_scores = cal_pivot[0].values
global_match  = np.allclose(angle0_scores, GLOBAL_CAL, atol=1e-3)
print(f"  angle=0 cal scores match global_cal: {global_match}")
if not global_match:
    # small floating point diff acceptable; check max delta
    max_delta = np.abs(angle0_scores - GLOBAL_CAL).max()
    print(f"  max delta = {max_delta:.6f} (floating point; acceptable if <0.01)")

def conformal_quantile(scores, alpha, n_independent):
    """
    Finite-sample corrected conformal quantile.
    q_hat = empirical quantile at level ceil((n+1)*(1-alpha))/n
    n_independent = number of truly independent calibration images (45)
    not the number of augmented copies.
    """
    level = np.ceil((n_independent + 1) * (1 - alpha)) / n_independent
    level = min(level, 1.0)
    return float(np.quantile(scores, level))

UNIV_CONFORMAL_P90 = conformal_quantile(pooled, alpha=0.10, n_independent=N_CAL)
UNIV_CONFORMAL_P99 = conformal_quantile(pooled, alpha=0.01, n_independent=N_CAL)
print(f"  Pooled Conformal  P90={UNIV_CONFORMAL_P90:.4f}  P99={UNIV_CONFORMAL_P99:.4f}")

# Cluster-robust bootstrap CI: resample 45 image IDs, keeping all 11 angles together
rng_ci  = np.random.default_rng(BOOT_SEED)
n_imgs  = len(image_names)
img_idx = np.arange(n_imgs)
boot_p90_conf, boot_p99_conf = [], []
for _ in range(5000):
    idx    = rng_ci.choice(img_idx, size=n_imgs, replace=True)
    bs_scr = cal_pivot.values[idx].flatten()
    boot_p90_conf.append(conformal_quantile(bs_scr, 0.10, N_CAL))
    boot_p99_conf.append(conformal_quantile(bs_scr, 0.01, N_CAL))
CONF_P90_CI = (round(np.percentile(boot_p90_conf, 2.5),4),
               round(np.percentile(boot_p90_conf, 97.5),4))
CONF_P99_CI = (round(np.percentile(boot_p99_conf, 2.5),4),
               round(np.percentile(boot_p99_conf, 97.5),4))
print(f"  Cluster-robust 95% CI  P90: {CONF_P90_CI}  "
      f"width={CONF_P90_CI[1]-CONF_P90_CI[0]:.4f}")
print(f"  Cluster-robust 95% CI  P99: {CONF_P99_CI}  "
      f"width={CONF_P99_CI[1]-CONF_P99_CI[0]:.4f}")

# ── 5B: Minimax ───────────────────────────────────────────────────────────────
UNIV_MINIMAX_P90 = float(np.max(all_local_p90))
UNIV_MINIMAX_P99 = float(np.max(all_local_p99))
minimax_ang_p90  = int(local_df.loc[local_df["local_p90"].idxmax(), "angle_deg"])
minimax_ang_p99  = int(local_df.loc[local_df["local_p99"].idxmax(), "angle_deg"])
print(f"  Minimax           P90={UNIV_MINIMAX_P90:.4f} (from {minimax_ang_p90}°)  "
      f"P99={UNIV_MINIMAX_P99:.4f} (from {minimax_ang_p99}°)")

# ── 5C: Corrected Median (deduplicate angle=0 — it appears only once here
#         since we have 11 unique angles, none duplicated) ──────────────────
# For rotation: all 11 angles are unique — no identity duplication issue.
# Pool = global (which IS angle=0) + 10 non-zero-angle locals.
# This gives 11 values; global == local[0], so exclude local[0] to avoid
# double-counting the identity angle. Pool = global + 10 non-zero locals.
local_nonzero_p90  = local_df[local_df["angle_deg"]!=0]["local_p90"].values
local_nonzero_p99  = local_df[local_df["angle_deg"]!=0]["local_p99"].values
pool_median_p90    = np.concatenate([[G_P90], local_nonzero_p90])  # 11 values
pool_median_p99    = np.concatenate([[G_P99], local_nonzero_p99])
UNIV_MEDIAN_P90    = float(np.median(pool_median_p90))
UNIV_MEDIAN_P99    = float(np.median(pool_median_p99))
print(f"  Median Fusion     P90={UNIV_MEDIAN_P90:.4f}  P99={UNIV_MEDIAN_P99:.4f}  "
      f"(pool size={len(pool_median_p90)}: 1 global + 10 non-zero-angle locals)")

# ── 5D: Arithmetic Mean ────────────────────────────────────────────────────────
pool_mean_p90    = np.concatenate([[G_P90], local_nonzero_p90])
pool_mean_p99    = np.concatenate([[G_P99], local_nonzero_p99])
UNIV_MEAN_P90    = float(np.mean(pool_mean_p90))
UNIV_MEAN_P99    = float(np.mean(pool_mean_p99))
print(f"  Arith Mean        P90={UNIV_MEAN_P90:.4f}  P99={UNIV_MEAN_P99:.4f}")

# Save universal thresholds
univ_rows = [
    {"method": "Global_Only",       "universal_P90": round(G_P90,6),
     "universal_P99": round(G_P99,6),
     "P90_ci_lo": None, "P90_ci_hi": None, "P99_ci_lo": None, "P99_ci_hi": None},
    {"method": "1_ArithMean",        "universal_P90": round(UNIV_MEAN_P90,6),
     "universal_P99": round(UNIV_MEAN_P99,6),
     "P90_ci_lo": None, "P90_ci_hi": None, "P99_ci_lo": None, "P99_ci_hi": None},
    {"method": "2_Median",           "universal_P90": round(UNIV_MEDIAN_P90,6),
     "universal_P99": round(UNIV_MEDIAN_P99,6),
     "P90_ci_lo": None, "P90_ci_hi": None, "P99_ci_lo": None, "P99_ci_hi": None},
    {"method": "3_Minimax",          "universal_P90": round(UNIV_MINIMAX_P90,6),
     "universal_P99": round(UNIV_MINIMAX_P99,6),
     "P90_ci_lo": None, "P90_ci_hi": None, "P99_ci_lo": None, "P99_ci_hi": None},
    {"method": "4_PooledConformal",  "universal_P90": round(UNIV_CONFORMAL_P90,6),
     "universal_P99": round(UNIV_CONFORMAL_P99,6),
     "P90_ci_lo": CONF_P90_CI[0], "P90_ci_hi": CONF_P90_CI[1],
     "P99_ci_lo": CONF_P99_CI[0], "P99_ci_hi": CONF_P99_CI[1]},
]
pd.DataFrame(univ_rows).to_csv(ROT_UNIV_OUT, index=False)
print(f"Saved: {ROT_UNIV_OUT}")

# ════════════════════════════════════════════════════════════════════════════
# STEPS 4 + 6: Evaluate all threshold strategies
# ════════════════════════════════════════════════════════════════════════════
print("\n--- STEPS 4+6: Evaluation ---")

test_df = pd.read_csv(ROT_SCORES)
angles_in_test = sorted(test_df["angle_deg"].unique().tolist())
assert set(angles_in_test) == set(ANGLES), "Angle mismatch in test CSV"

def evaluate(scores, labels, threshold):
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    preds  = (scores >= threshold).astype(int)
    TP = int(((preds==1)&(labels==1)).sum())
    FP = int(((preds==1)&(labels==0)).sum())
    TN = int(((preds==0)&(labels==0)).sum())
    FN = int(((preds==0)&(labels==1)).sum())
    n_pos = TP + FN; n_neg = FP + TN
    recall    = TP/n_pos if n_pos>0 else 0.0
    fpr       = FP/n_neg if n_neg>0 else 0.0
    precision = TP/(TP+FP) if (TP+FP)>0 else 0.0
    f1        = 2*precision*recall/(precision+recall) if (precision+recall)>0 else 0.0
    try:    auroc = float(roc_auc_score(labels, scores))
    except: auroc = float("nan")
    return dict(auroc=round(auroc,4), recall=round(recall,4), fpr=round(fpr,4),
                f1=round(f1,4), precision=round(precision,4),
                TP=TP, FP=FP, TN=TN, FN=FN)

def per_defect_recall(df_angle, threshold):
    rows = []
    for defect, grp in df_angle.groupby("defect_type"):
        if grp["true_label"].iloc[0] == 0:
            continue
        n = len(grp)
        det = int((grp["anomaly_score"] >= threshold).sum())
        rows.append({"defect_type": defect, "n": n, "detected": det,
                     "recall": round(det/n, 4) if n>0 else 0.0})
    return rows

# Build threshold lookup for every strategy × angle × percentile
# Strategies: Global, Local, Combined, Global_Only_univ, 1_ArithMean_univ,
#             2_Median_univ, 3_Minimax_univ, 4_PooledConformal_univ
strategies = {}
for pct_label, G in [("P90", G_P90), ("P99", G_P99)]:
    for angle in ANGLES:
        # Global
        strategies[(angle, pct_label, "Global")]      = G
        # Local
        L = float(local_df[local_df["angle_deg"]==angle][f"local_{pct_label.lower()}"])
        strategies[(angle, pct_label, "Local")]       = L
        # Combined (Bootstrap)
        C = float(combined_df[(combined_df["angle_deg"]==angle) &
                              (combined_df["percentile"]==pct_label)]["combined_threshold"])
        strategies[(angle, pct_label, "Combined_Bootstrap")] = C
        # Universal methods (same for every angle)
        strategies[(angle, pct_label, "Univ_Global_Only")]   = G_P90 if pct_label=="P90" else G_P99
        strategies[(angle, pct_label, "Univ_ArithMean")]     = UNIV_MEAN_P90 if pct_label=="P90" else UNIV_MEAN_P99
        strategies[(angle, pct_label, "Univ_Median")]        = UNIV_MEDIAN_P90 if pct_label=="P90" else UNIV_MEDIAN_P99
        strategies[(angle, pct_label, "Univ_Minimax")]       = UNIV_MINIMAX_P90 if pct_label=="P90" else UNIV_MINIMAX_P99
        strategies[(angle, pct_label, "Univ_PooledConformal")] = UNIV_CONFORMAL_P90 if pct_label=="P90" else UNIV_CONFORMAL_P99

summary_rows  = []
per_def_rows  = []
method_names  = ["Global","Local","Combined_Bootstrap",
                 "Univ_Global_Only","Univ_ArithMean","Univ_Median",
                 "Univ_Minimax","Univ_PooledConformal"]

for angle in ANGLES:
    df_ang = test_df[test_df["angle_deg"] == angle].copy()
    scores = df_ang["anomaly_score"].values.astype(float)
    labels = df_ang["true_label"].values.astype(int)
    cond   = df_ang["condition"].iloc[0]

    for pct_label in ["P90","P99"]:
        for mname in method_names:
            T = strategies[(angle, pct_label, mname)]
            m = evaluate(scores, labels, T)
            m.update({
                "angle_deg":   angle,
                "condition":   cond,
                "percentile":  pct_label,
                "method":      mname,
                "threshold":   round(T, 6),
            })
            summary_rows.append(m)

            for pdr in per_defect_recall(df_ang, T):
                pdr.update({"angle_deg": angle, "condition": cond,
                            "percentile": pct_label, "method": mname,
                            "threshold": round(T,6)})
                per_def_rows.append(pdr)

summary_df = pd.DataFrame(summary_rows)
per_def_df = pd.DataFrame(per_def_rows)
summary_df.to_csv(ROT_SUMMARY_OUT, index=False)
per_def_df.to_csv(ROT_PERDEF_OUT,  index=False)
print(f"Saved: {ROT_SUMMARY_OUT}  ({len(summary_df)} rows)")
print(f"Saved: {ROT_PERDEF_OUT}   ({len(per_def_df)} rows)")

# ════════════════════════════════════════════════════════════════════════════
# Comparison table: aggregate across all 11 angles
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*72)
print("AGGREGATED COMPARISON — mean across all 11 rotation angles")
print("composite = 0.4*F1 + 0.3*Recall + 0.2*(1-FPR) + 0.1*AUROC")
print("="*72)

compare_rows = []
for pct_label in ["P90","P99"]:
    sub = summary_df[summary_df["percentile"]==pct_label]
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
    agg["percentile"] = pct_label
    agg["universal_threshold"] = agg["method"].map({
        "Global":               G_P90 if pct_label=="P90" else G_P99,
        "Local":                float("nan"),  # varies per angle
        "Combined_Bootstrap":   float("nan"),
        "Univ_Global_Only":     G_P90 if pct_label=="P90" else G_P99,
        "Univ_ArithMean":       UNIV_MEAN_P90 if pct_label=="P90" else UNIV_MEAN_P99,
        "Univ_Median":          UNIV_MEDIAN_P90 if pct_label=="P90" else UNIV_MEDIAN_P99,
        "Univ_Minimax":         UNIV_MINIMAX_P90 if pct_label=="P90" else UNIV_MINIMAX_P99,
        "Univ_PooledConformal": UNIV_CONFORMAL_P90 if pct_label=="P90" else UNIV_CONFORMAL_P99,
    })
    agg = agg.sort_values("composite", ascending=False)
    compare_rows.append(agg)

    print(f"\n--- {pct_label} ---")
    print(f"{'Method':<24} {'Thresh':>8} {'Comp':>6} {'F1':>6} "
          f"{'Recall':>7} {'FPR':>6} {'W-FPR':>7} {'W-Rec':>7} {'AUROC':>7} {'F1std':>6}")
    print("-"*82)
    for _, r in agg.iterrows():
        t_str = f"{r['universal_threshold']:.4f}" if not np.isnan(r['universal_threshold']) else " varies"
        print(f"{r['method']:<24} {t_str:>8} {r['composite']:>6.4f} {r['mean_f1']:>6.4f} "
              f"{r['mean_recall']:>7.4f} {r['mean_fpr']:>6.4f} {r['worst_fpr']:>7.4f} "
              f"{r['worst_recall']:>7.4f} {r['mean_auroc']:>7.4f} {r['std_f1']:>6.4f}")

compare_df = pd.concat(compare_rows, ignore_index=True)
compare_df.to_csv(ROT_COMPARE_OUT, index=False)
print(f"\nSaved: {ROT_COMPARE_OUT}")

# ════════════════════════════════════════════════════════════════════════════
# Per-condition detail — P90 FPR and Recall (all strategies)
# ════════════════════════════════════════════════════════════════════════════
print("\n--- PER-ANGLE FPR (P90) ---")
sub90 = summary_df[summary_df["percentile"]=="P90"]
fpr_piv = sub90.pivot_table(index="angle_deg", columns="method", values="fpr").round(4)
print(fpr_piv[["Global","Local","Combined_Bootstrap",
               "Univ_Median","Univ_PooledConformal","Univ_Minimax"]].to_string())

print("\n--- PER-ANGLE RECALL (P90) ---")
rec_piv = sub90.pivot_table(index="angle_deg", columns="method", values="recall").round(4)
print(rec_piv[["Global","Local","Combined_Bootstrap",
               "Univ_Median","Univ_PooledConformal","Univ_Minimax"]].to_string())

print("\n--- PER-ANGLE F1 (P90) ---")
f1_piv = sub90.pivot_table(index="angle_deg", columns="method", values="f1").round(4)
print(f1_piv[["Global","Local","Combined_Bootstrap",
               "Univ_Median","Univ_PooledConformal","Univ_Minimax"]].to_string())

# ════════════════════════════════════════════════════════════════════════════
# Per-defect recall (P90, mean across angles, best universal vs local)
# ════════════════════════════════════════════════════════════════════════════
print("\n--- PER-DEFECT RECALL (P90, mean across 11 angles) ---")
pd90 = per_def_df[per_def_df["percentile"]=="P90"]
pd_agg = pd90.groupby(["method","defect_type"])["recall"].mean().round(4).reset_index()
pd_piv = pd_agg.pivot(index="defect_type", columns="method", values="recall")
show_cols = ["Global","Local","Combined_Bootstrap","Univ_Median","Univ_PooledConformal"]
print(pd_piv[[c for c in show_cols if c in pd_piv.columns]].to_string())

# ════════════════════════════════════════════════════════════════════════════
# Final summary
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*72)
print("UNIVERSAL THRESHOLD SUMMARY")
print("="*72)
for row in univ_rows:
    ci_p90 = (f"  CI=[{row['P90_ci_lo']},{row['P90_ci_hi']}]"
              if row["P90_ci_lo"] is not None else "")
    ci_p99 = (f"  CI=[{row['P99_ci_lo']},{row['P99_ci_hi']}]"
              if row["P99_ci_lo"] is not None else "")
    print(f"  {row['method']:<22}  P90={row['universal_P90']:.4f}{ci_p90}  "
          f"P99={row['universal_P99']:.4f}{ci_p99}")

print("\n--- RECOMMENDATION ---")
sub = compare_df[compare_df["percentile"]=="P90"].sort_values("composite", ascending=False)
best = sub.iloc[0]
print(f"  Best method (P90): {best['method']}  "
      f"composite={best['composite']:.4f}  F1={best['mean_f1']:.4f}  "
      f"Recall={best['mean_recall']:.4f}  FPR={best['mean_fpr']:.4f}  "
      f"Worst-FPR={best['worst_fpr']:.4f}  Worst-Recall={best['worst_recall']:.4f}")
print("\nAll done.")
