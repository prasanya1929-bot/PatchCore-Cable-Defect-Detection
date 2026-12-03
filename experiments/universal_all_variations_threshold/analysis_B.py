"""
ANALYSIS B — Universal Threshold Across All Variations
========================================================
Brightness (7) + Contrast (7) + Rotation-crop (11) = 25 conditions.
Identity deduplication: brightness_1.0 = contrast_1.0 = rotation_0° = global.
  → Pool: global(1) + 6 brightness + 6 contrast + 10 rotation = 23 unique conditions.

CONTRAST CALIBRATION DISCLAIMER:
  Exact contrast calibration scores are NOT available as individual measurements.
  They are approximated by linear rescaling of global calibration scores to
  match the documented (cal_mean, cal_std) from local_thresholds.csv.
  Formula: z = (x_global - global_mean) / global_std; x_contrast = z*contrast_std + contrast_mean.
  This approximation is consistent with the method used in previous audited experiments
  and is documented throughout. All contrast-approximated values are tagged 'approx=True'.

Run from workspace root:
  python experiments/universal_all_variations_threshold/analysis_B.py
"""
import sys, warnings; warnings.filterwarnings("ignore")
import math
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

ROOT    = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).parent
OUT_DIR.mkdir(exist_ok=True)
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

sys.path.insert(0, str(ROOT / "experiments"))
from universal_threshold_core import (
    evaluate, per_defect_recall, conformal_quantile,
    grouped_bootstrap_ci, compute_all_methods,
    GLOBAL_P90, GLOBAL_P99, N_CAL, N_BOOT, SEED
)

for f in ["B_universal_thresholds.csv","B_per_condition_metrics.csv",
          "B_aggregated_metrics.csv","B_aggregated_by_type.csv",
          "B_per_defect.csv","B_report.md"]:
    p = OUT_DIR / f
    assert not p.exists(), f"CONFLICT: {p}"

# ── Load all data ──────────────────────────────────────────────────────────────
cal_csv      = pd.read_csv(ROOT / "results/cable_calibration_scores_approx.csv")
local_thresh = pd.read_csv(ROOT / "experiments/appearance_shift_v1/local_thresholds.csv")
bc_cal       = pd.read_csv(ROOT / "experiments/border_crop_experiment/results/border_crop_cal_scores.csv")
bc_test      = pd.read_csv(ROOT / "experiments/border_crop_experiment/results/border_crop_scores.csv")
bc_scores_dir= ROOT / "experiments/appearance_shift_v1/scores"

global_cal_scores = cal_csv["anomaly_score"].values.astype(float)
global_mean = float(global_cal_scores.mean())
global_std  = float(global_cal_scores.std(ddof=1))
image_ids   = [Path(r).name for r in cal_csv["image_path"]]   # 45 image IDs, in order

print(f"Global cal: n={len(global_cal_scores)}  mean={global_mean:.4f}  std={global_std:.4f}")

# ── Build calibration matrix (45 × 23 unique conditions) ──────────────────────
# Column order: global | 6 brightness | 6 contrast (approx) | 10 rotation (non-zero)
cal_dict = {}
cal_meta = {}   # condition_id -> {type, approx, factor/angle}

# Global (identity)
cal_dict["global_original"] = global_cal_scores.copy()
cal_meta["global_original"] = {"type":"global","approx":False,"value":1.0}

# Brightness (actual scores from condition_calibration_scores.csv)
bright_cal_path = ROOT / "experiments/threshold_fusion/condition_calibration_scores.csv"
if bright_cal_path.exists():
    bc_all = pd.read_csv(bright_cal_path)
    for factor in [0.4, 0.6, 0.8, 1.2, 1.4, 1.6]:  # exclude 1.0 (identity)
        cname = f"brightness_{factor:.1f}"
        sub   = bc_all[bc_all["condition"] == cname].set_index("image")
        # align to same image order as cal_csv
        vals  = np.array([sub.loc[n, "anomaly_score"] if n in sub.index else float("nan")
                          for n in image_ids])
        cal_dict[cname] = vals
        cal_meta[cname] = {"type":"brightness","approx":False,"value":factor}
    print(f"Brightness calibration: 6 conditions loaded (actual measurements)")
else:
    # Fallback: approximate brightness from global (should not reach here)
    for factor in [0.4, 0.6, 0.8, 1.2, 1.4, 1.6]:
        cname = f"brightness_{factor:.1f}"
        row   = local_thresh[local_thresh["condition"]==cname].iloc[0]
        z     = (global_cal_scores - global_mean) / global_std
        cal_dict[cname] = z * row["cal_std"] + row["cal_mean"]
        cal_meta[cname] = {"type":"brightness","approx":True,"value":factor}
    print("Brightness calibration: APPROXIMATED (threshold_fusion CSV not found)")

# Contrast (approximated — no exact per-image contrast scores available)
for factor in [0.4, 0.6, 0.8, 1.2, 1.4, 1.6]:  # exclude 1.0
    cname = f"contrast_{factor:.1f}"
    row   = local_thresh[local_thresh["condition"]==cname].iloc[0]
    z     = (global_cal_scores - global_mean) / global_std
    approx_scores = z * float(row["cal_std"]) + float(row["cal_mean"])
    cal_dict[cname] = approx_scores
    cal_meta[cname] = {"type":"contrast","approx":True,"value":factor}
print(f"Contrast calibration: 6 conditions APPROXIMATED "
      f"(linear rescaling of global scores to documented cal_mean/cal_std)")

# Rotation (crop pipeline, actual scores)
cal_pivot_rot = bc_cal.pivot(index="image", columns="angle_deg", values="score_crop")
for ang in [-30,-20,-15,-10,-5,5,10,15,20,30]:  # exclude 0 (identity)
    cname = f"rotation_{ang:+d}"
    vals  = cal_pivot_rot[ang].reindex(image_ids).values
    cal_dict[cname] = vals
    cal_meta[cname] = {"type":"rotation","approx":False,"value":ang}
print(f"Rotation calibration: 10 conditions loaded (crop pipeline, actual measurements)")

cal_matrix = pd.DataFrame(cal_dict, index=image_ids)
print(f"\nCalibration matrix: {cal_matrix.shape}  "
      f"(1 global + 6 brightness + 6 contrast_approx + 10 rotation)")
assert cal_matrix.shape == (45, 23), f"Expected (45,23), got {cal_matrix.shape}"
assert not cal_matrix.isnull().any().any(), "NaN in calibration matrix"

# ── Local P90/P99 per condition ────────────────────────────────────────────────
local_p90s = {c: float(np.percentile(cal_matrix[c].values, 90)) for c in cal_matrix.columns}
local_p99s = {c: float(np.percentile(cal_matrix[c].values, 99)) for c in cal_matrix.columns}

# Pool: global + 22 non-identity locals (identity already in global)
pool_p90 = [GLOBAL_P90] + [local_p90s[c] for c in cal_matrix.columns if c != "global_original"]
pool_p99 = [GLOBAL_P99] + [local_p99s[c] for c in cal_matrix.columns if c != "global_original"]
print(f"Pool size: {len(pool_p90)}  (1 global + 22 non-identity locals)")

# ── Method 6 special: cross-condition weighted (per type) ─────────────────────
# For Analysis B, Method 6 fuses 3 type-level conformal thresholds weighted
# by inverse bootstrap variance of each type's pooled distribution.
def type_level_conformal(type_cols, alpha, n_boot=N_BOOT, seed=SEED):
    rng   = np.random.default_rng(seed)
    mat   = cal_matrix[type_cols].values.astype(float)
    n     = mat.shape[0]
    level = min(math.ceil((n+1)*(1-alpha))/n, 1.0)
    point = float(np.quantile(mat.flatten(), level))
    boot  = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot.append(float(np.quantile(mat[idx,:].flatten(), level)))
    return point, float(np.var(boot, ddof=1))

bright_cols = [c for c in cal_matrix.columns if cal_matrix.columns.get_loc(c) > 0
               and "brightness" in c]
contr_cols  = [c for c in cal_matrix.columns if "contrast"  in c]
rot_cols    = [c for c in cal_matrix.columns if "rotation"  in c]

eps = 1e-12
tb90, vb90 = type_level_conformal(bright_cols, 0.10, seed=SEED)
tc90, vc90 = type_level_conformal(contr_cols,  0.10, seed=SEED+1)
tr90, vr90 = type_level_conformal(rot_cols,    0.10, seed=SEED+2)
wb90 = 1/(vb90+eps); wc90 = 1/(vc90+eps); wr90 = 1/(vr90+eps)
wt90 = wb90+wc90+wr90
m6_p90 = (wb90*tb90+wc90*tc90+wr90*tr90)/wt90

tb99, vb99 = type_level_conformal(bright_cols, 0.01, seed=SEED+3)
tc99, vc99 = type_level_conformal(contr_cols,  0.01, seed=SEED+4)
tr99, vr99 = type_level_conformal(rot_cols,    0.01, seed=SEED+5)
wb99 = 1/(vb99+eps); wc99 = 1/(vc99+eps); wr99 = 1/(vr99+eps)
wt99 = wb99+wc99+wr99
m6_p99 = (wb99*tb99+wc99*tc99+wr99*tr99)/wt99

print(f"\nMethod 6 type-level (P90): bright={tb90:.4f}(w={wb90/wt90:.3f}) "
      f"contr={tc90:.4f}(w={wc90/wt90:.3f}) rot={tr90:.4f}(w={wr90/wt90:.3f})")
print(f"Method 6 fused P90={m6_p90:.4f}  P99={m6_p99:.4f}")

# Bootstrap CI for Method 6
rng_m6 = np.random.default_rng(SEED)
boot_m6_p90, boot_m6_p99 = [], []
for _ in range(N_BOOT):
    idx = rng_m6.integers(0, 45, size=45)
    level90 = min(math.ceil(46*0.90)/45, 1.0)
    level99 = min(math.ceil(46*0.99)/45, 1.0)
    sb = cal_matrix[bright_cols].values[idx,:].flatten()
    sc = cal_matrix[contr_cols].values[idx,:].flatten()
    sr = cal_matrix[rot_cols].values[idx,:].flatten()
    tb_ = float(np.quantile(sb, level90)); tc_ = float(np.quantile(sc, level90))
    tr_ = float(np.quantile(sr, level90))
    boot_m6_p90.append((wb90*tb_+wc90*tc_+wr90*tr_)/wt90)
    tb_9 = float(np.quantile(sb, level99)); tc_9 = float(np.quantile(sc, level99))
    tr_9 = float(np.quantile(sr, level99))
    boot_m6_p99.append((wb99*tb_9+wc99*tc_9+wr99*tr_9)/wt99)
m6_p90_lo = round(np.percentile(boot_m6_p90, 2.5),4)
m6_p90_hi = round(np.percentile(boot_m6_p90, 97.5),4)
m6_p99_lo = round(np.percentile(boot_m6_p99, 2.5),4)
m6_p99_hi = round(np.percentile(boot_m6_p99, 97.5),4)

# ── Compute all methods ────────────────────────────────────────────────────────
print("\nComputing six universal threshold methods...")
methods = compute_all_methods(
    local_p90s=np.array(pool_p90), local_p99s=np.array(pool_p99),
    cal_matrix_df=cal_matrix, global_p90=GLOBAL_P90, global_p99=GLOBAL_P99,
    n_boot=N_BOOT, seed=SEED)

# Override Method 6 with per-type version
methods["6_CrossCondWeighted"]["P90"] = (round(m6_p90,6), m6_p90_lo, m6_p90_hi)
methods["6_CrossCondWeighted"]["P99"] = (round(m6_p99,6), m6_p99_lo, m6_p99_hi)

thresh_rows = []
for mname, vals in methods.items():
    for pct in ["P90","P99"]:
        v, lo, hi = vals[pct]
        thresh_rows.append({
            "method": mname, "percentile": pct, "threshold": round(v,6),
            "bootstrap_ci_lo": lo, "bootstrap_ci_hi": hi,
            "analysis": "B_all_variations",
            "n_cal_images": N_CAL, "n_conditions": 23,
            "contrast_approx": "YES — contrast cal scores approximated by linear rescaling",
            "conformal_disclaimer": (
                "EMPIRICAL ESTIMATE — marginal over 23 conditions, n=45 source images. "
                "Not a per-condition conformal guarantee."
                if "Conformal" in mname or "CrossCond" in mname else ""),
        })
thresh_df = pd.DataFrame(thresh_rows)
thresh_df.to_csv(OUT_DIR / "B_universal_thresholds.csv", index=False)

print("\nUniversal thresholds (Analysis B):")
for _, r in thresh_df.iterrows():
    ci = f"  CI=[{r['bootstrap_ci_lo']},{r['bootstrap_ci_hi']}]" if not pd.isna(r["bootstrap_ci_lo"]) else ""
    print(f"  {r['method']:<24} {r['percentile']}  T={r['threshold']:.4f}{ci}")

# ── Load all test scores ───────────────────────────────────────────────────────
test_dfs = {}
for f in sorted(bc_scores_dir.glob("*.csv")):
    df = pd.read_csv(f)
    df["variation_type"] = "brightness" if "brightness" in f.stem else "contrast"
    df["condition"] = f.stem
    df["score_col"] = "anomaly_score"
    test_dfs[f.stem] = df

for ang in sorted(bc_test["angle_deg"].unique()):
    sub = bc_test[bc_test["angle_deg"]==ang].copy()
    sub["variation_type"] = "rotation"
    sub["condition"]  = f"rotation_{int(ang):+d}"
    sub["score_col"]  = "score_crop"  # ONLY use score_crop
    sub["anomaly_score"] = sub["score_crop"]
    test_dfs[f"rotation_{int(ang):+d}"] = sub

print(f"\nTest conditions: {len(test_dfs)}  "
      f"(7 brightness + 7 contrast + 11 rotation = 25)")

# ── Evaluate ───────────────────────────────────────────────────────────────────
print("Evaluating on test set...")
eval_rows = []; per_def_rows = []
for mname, vals in methods.items():
    for pct in ["P90","P99"]:
        T = vals[pct][0]
        for cname, df in test_dfs.items():
            scores = df["anomaly_score"].values.astype(float)
            labels = df["true_label"].values.astype(int)
            vtype  = df["variation_type"].iloc[0]
            m = evaluate(scores, labels, T)
            m.update({
                "method": mname, "percentile": pct, "condition": cname,
                "variation_type": vtype, "threshold": round(T,6),
                "norm_mean": round(scores[labels==0].mean(),4),
                "norm_std":  round(scores[labels==0].std(), 4),
                "def_mean":  round(scores[labels==1].mean(),4),
                "def_std":   round(scores[labels==1].std(), 4),
                "separation":round(scores[labels==1].mean()-scores[labels==0].mean(),4),
            })
            eval_rows.append(m)
            for pd_row in per_defect_recall(df, T, score_col="anomaly_score"):
                pd_row.update({"method":mname,"percentile":pct,
                               "condition":cname,"variation_type":vtype})
                per_def_rows.append(pd_row)

eval_df    = pd.DataFrame(eval_rows)
per_def_df = pd.DataFrame(per_def_rows)
eval_df.to_csv(OUT_DIR / "B_per_condition_metrics.csv", index=False)
per_def_df.to_csv(OUT_DIR / "B_per_defect.csv", index=False)

# ── Aggregate overall + by type ────────────────────────────────────────────────
agg_rows = []
for mname in methods:
    for pct in ["P90","P99"]:
        sub = eval_df[(eval_df["method"]==mname)&(eval_df["percentile"]==pct)]
        T   = methods[mname][pct][0]
        agg_rows.append({
            "method":mname,"percentile":pct,"threshold":round(T,6),
            "mean_auroc":round(sub["auroc"].mean(),4),
            "mean_recall":round(sub["recall"].mean(),4),
            "mean_fpr":round(sub["fpr"].mean(),4),
            "mean_f1":round(sub["f1"].mean(),4),
            "std_f1":round(sub["f1"].std(),4),
            "worst_auroc":round(sub["auroc"].min(),4),
            "worst_recall":round(sub["recall"].min(),4),
            "worst_fpr":round(sub["fpr"].max(),4),
            "composite":round(0.4*sub["f1"].mean()+0.3*sub["recall"].mean()
                              +0.2*(1-sub["fpr"].mean())+0.1*sub["auroc"].mean(),4),
        })
agg_df = pd.DataFrame(agg_rows)
agg_df.to_csv(OUT_DIR / "B_aggregated_metrics.csv", index=False)

agg_type_rows = []
for mname in methods:
    for pct in ["P90","P99"]:
        for vtype in ["brightness","contrast","rotation"]:
            sub = eval_df[(eval_df["method"]==mname)&(eval_df["percentile"]==pct)
                          &(eval_df["variation_type"]==vtype)]
            T   = methods[mname][pct][0]
            agg_type_rows.append({
                "method":mname,"percentile":pct,"variation_type":vtype,
                "threshold":round(T,6),
                "mean_auroc":round(sub["auroc"].mean(),4),
                "mean_recall":round(sub["recall"].mean(),4),
                "mean_fpr":round(sub["fpr"].mean(),4),
                "mean_f1":round(sub["f1"].mean(),4),
                "worst_auroc":round(sub["auroc"].min(),4),
                "worst_recall":round(sub["recall"].min(),4),
                "worst_fpr":round(sub["fpr"].max(),4),
                "composite":round(0.4*sub["f1"].mean()+0.3*sub["recall"].mean()
                                  +0.2*(1-sub["fpr"].mean())+0.1*sub["auroc"].mean(),4),
            })
agg_type_df = pd.DataFrame(agg_type_rows)
agg_type_df.to_csv(OUT_DIR / "B_aggregated_by_type.csv", index=False)

# ── Print results ──────────────────────────────────────────────────────────────
SEP = "="*72
print(f"\n{SEP}")
print("ANALYSIS B — AGGREGATED (25 conditions, P90)")
print(SEP)
p90 = agg_df[agg_df["percentile"]=="P90"].sort_values("composite",ascending=False)
print(f"{'Method':<24} {'Thresh':>8} {'Comp':>6} {'F1':>6} {'Recall':>7} "
      f"{'FPR':>6} {'W-AUROC':>8} {'W-Recall':>9} {'W-FPR':>7}")
print("-"*80)
for _,r in p90.iterrows():
    print(f"{r['method']:<24} {r['threshold']:>8.4f} {r['composite']:>6.4f} "
          f"{r['mean_f1']:>6.4f} {r['mean_recall']:>7.4f} {r['mean_fpr']:>6.4f} "
          f"{r['worst_auroc']:>8.4f} {r['worst_recall']:>9.4f} {r['worst_fpr']:>7.4f}")

print(f"\n{SEP}")
print("ANALYSIS B — BY VARIATION TYPE (P90)")
print(SEP)
for vtype in ["brightness","contrast","rotation"]:
    sub = agg_type_df[(agg_type_df["percentile"]=="P90")&
                      (agg_type_df["variation_type"]==vtype)].sort_values("composite",ascending=False)
    print(f"\n  {vtype.upper()}:")
    for _,r in sub.iterrows():
        print(f"    {r['method']:<24} T={r['threshold']:.4f}  "
              f"F1={r['mean_f1']:.4f}  Recall={r['mean_recall']:.4f}  "
              f"FPR={r['mean_fpr']:.4f}  W-AUROC={r['worst_auroc']:.4f}")

# ── Figures ────────────────────────────────────────────────────────────────────
COLORS={"1_GlobalOnly":"#2196F3","2_ArithMean":"#4CAF50","3_Median":"#FF9800",
        "4_Minimax":"#F44336","5_PooledConformal":"#9C27B0","6_CrossCondWeighted":"#795548"}

# Fig 1: Composite bar by method
fig, ax = plt.subplots(figsize=(9,4))
p90_s = p90.sort_values("composite")
ax.barh(p90_s["method"], p90_s["composite"],
        color=[COLORS.get(m,"gray") for m in p90_s["method"]], alpha=0.85)
for _,r in p90_s.iterrows():
    ax.text(r["composite"]+0.002, list(p90_s["method"]).index(r["method"]),
            f"{r['composite']:.4f}", va="center", fontsize=8)
ax.set_xlabel("Composite"); ax.set_title("Analysis B: Composite score (P90, 25 conditions)")
ax.grid(alpha=0.2,axis="x"); plt.tight_layout()
plt.savefig(FIG_DIR/"B_fig1_composite.png",dpi=130); plt.close()

# Fig 2: F1 by variation type
fig, axes = plt.subplots(1,3,figsize=(15,5),sharey=False)
for ax, vtype in zip(axes,["brightness","contrast","rotation"]):
    sub = agg_type_df[(agg_type_df["percentile"]=="P90")&
                      (agg_type_df["variation_type"]==vtype)].sort_values("mean_f1",ascending=True)
    ax.barh(sub["method"],sub["mean_f1"],
            color=[COLORS.get(m,"gray") for m in sub["method"]],alpha=0.85)
    ax.set_title(f"{vtype} — mean F1 (P90)"); ax.set_xlabel("F1"); ax.grid(alpha=0.2,axis="x")
plt.suptitle("Analysis B: Mean F1 by variation type (P90)",fontsize=12)
plt.tight_layout(); plt.savefig(FIG_DIR/"B_fig2_f1_by_type.png",dpi=130); plt.close()

# Fig 3: Recall vs FPR scatter
fig, ax = plt.subplots(figsize=(8,6))
p90_data = agg_df[agg_df["percentile"]=="P90"]
for _,r in p90_data.iterrows():
    ax.scatter(r["mean_fpr"],r["mean_recall"],s=r["mean_f1"]*400,
               color=COLORS.get(r["method"],"gray"),alpha=0.75,edgecolors="black",lw=0.5)
    ax.annotate(r["method"],(r["mean_fpr"],r["mean_recall"]),fontsize=7,
                xytext=(4,2),textcoords="offset points")
ax.set_xlabel("Mean FPR"); ax.set_ylabel("Mean Recall")
ax.set_title("Analysis B: Recall vs FPR (P90, bubble=F1)")
ax.grid(alpha=0.3); plt.tight_layout()
plt.savefig(FIG_DIR/"B_fig3_recall_fpr.png",dpi=130); plt.close()
print("\nFigures saved.")

# ── Report ─────────────────────────────────────────────────────────────────────
best_p90 = p90.iloc[0]; best_p99 = agg_df[agg_df["percentile"]=="P99"].sort_values("composite",ascending=False).iloc[0]
report = f"""# Analysis B — Universal Threshold Across All Variations

## Methodology
- **Model:** cable_patchcore_approx.ckpt (original, unchanged)
- **Conditions:** 7 brightness + 7 contrast + 11 rotation (crop) = 25 total
- **Identity deduplication:** brightness_1.0 = contrast_1.0 = rotation_0° = global; counted once
- **Calibration:** 45 normal source images × 23 unique non-identity conditions
- **Contrast calibration disclaimer:** APPROXIMATED by linear rescaling (see module docstring). NOT exact measurements.
- **Grouped bootstrap:** 5,000 resamples of 45 image IDs; all condition-scores per image travel together
- **Test scores:** brightness/contrast from appearance_shift_v1/scores/; rotation from border_crop_scores.csv (score_crop only)

## Universal Threshold Values (P90)
{thresh_df[thresh_df["percentile"]=="P90"][["method","threshold","bootstrap_ci_lo","bootstrap_ci_hi"]].to_string(index=False)}

## Universal Threshold Values (P99)
{thresh_df[thresh_df["percentile"]=="P99"][["method","threshold","bootstrap_ci_lo","bootstrap_ci_hi"]].to_string(index=False)}

## Aggregated Performance — All 25 conditions (P90)
{p90[["method","threshold","composite","mean_f1","mean_recall","mean_fpr","worst_auroc","worst_recall","worst_fpr"]].to_string(index=False)}

## Best method P90: {best_p90["method"]}
Composite={best_p90["composite"]:.4f}  F1={best_p90["mean_f1"]:.4f}  Recall={best_p90["mean_recall"]:.4f}  FPR={best_p90["mean_fpr"]:.4f}
"""
(OUT_DIR/"B_report.md").write_text(report, encoding="utf-8")
print("Analysis B complete.")
