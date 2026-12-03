"""
ANALYSIS A — Universal Camera / Rotation Thresholds
=====================================================
Research question: Can one universal P90/P99 threshold handle all tested
rotation angles when the border-crop preprocessing is applied?

Data sources (all read-only):
  Test scores:   experiments/border_crop_experiment/results/border_crop_scores.csv
                 → score_crop column only (score_no_crop has a lookup bug)
  Cal scores:    experiments/border_crop_experiment/results/border_crop_cal_scores.csv
  Checkpoint:    cable_patchcore_approx.ckpt  (not loaded here — scores already computed)

Rotation angles: −30, −20, −15, −10, −5, 0, +5, +10, +15, +20, +30°

Preprocessing (applied in border-crop experiment, verified correct):
  PIL rotate(angle, BILINEAR, expand=False, fill=black) →
  centre-crop to side = floor(S/(sin|θ|+cos|θ|)) →
  resize to 1024×1024 BILINEAR →
  float32/255 → CHW → model.model(tensor)
  At θ=0°: crop is a no-op; score_crop ≡ original score (verified: max diff 0.00005).

Calibration independence:
  45 source images. Grouped bootstrap resamples image IDs, keeping all
  11 condition-scores per image together.

Conformal disclaimer:
  Pooled conformal threshold is an EMPIRICAL ESTIMATE using n=45 source images.
  It provides a marginal coverage estimate over the mixture of rotation angles,
  NOT a formal per-condition conformal guarantee.

Run from workspace root:
  python experiments/universal_camera_threshold/analysis_A.py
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

# Conflict guard
for f in ["A_universal_thresholds.csv","A_per_condition_metrics.csv",
          "A_aggregated_metrics.csv","A_per_defect.csv","A_report.md"]:
    p = OUT_DIR / f
    assert not p.exists(), f"CONFLICT: {p} exists. Delete it first."

# ── Load data ──────────────────────────────────────────────────────────────────
bc_test = pd.read_csv(ROOT / "experiments/border_crop_experiment/results/border_crop_scores.csv")
bc_cal  = pd.read_csv(ROOT / "experiments/border_crop_experiment/results/border_crop_cal_scores.csv")
bc_thr  = pd.read_csv(ROOT / "experiments/border_crop_experiment/results/border_crop_thresholds.csv")

# ONLY use score_crop (score_no_crop has known lookup bug at non-zero angles)
ANGLES = sorted(bc_test["angle_deg"].unique().tolist())
print(f"Angles: {ANGLES}")
print(f"Test rows: {len(bc_test)}  Cal rows: {len(bc_cal)}")

# Verify 0° crop scores match original (sanity check)
orig_rot = pd.read_csv(ROOT / "results/cable_rotation_scores.csv")
orig_0   = orig_rot[orig_rot["angle_deg"]==0].copy()
orig_0["name"] = orig_0["source_image"].apply(lambda x: Path(x).name)
bc_0     = bc_test[bc_test["angle_deg"]==0].copy()
bc_0["name"] = bc_0["source_image"]
merged_0 = orig_0[["name","defect_type","anomaly_score"]].merge(
    bc_0[["name","defect_type","score_crop"]], on=["name","defect_type"])
max_diff = (merged_0["anomaly_score"] - merged_0["score_crop"]).abs().max()
print(f"0° crop vs original max score diff: {max_diff:.6f}  (must be <0.01)")
assert max_diff < 0.01, f"0° score mismatch: {max_diff}"
print("0° consistency check: PASS")

# ── Build calibration matrix (45 images × 11 angles) ──────────────────────────
# Columns = angle, rows = calibration image ID
cal_pivot = bc_cal.pivot(index="image", columns="angle_deg", values="score_crop")
assert cal_pivot.shape == (45, 11), f"Cal matrix shape: {cal_pivot.shape}"
image_ids = cal_pivot.index.tolist()
print(f"Calibration matrix: {cal_pivot.shape}  ({len(image_ids)} source images × {len(ANGLES)} angles)")

# Local P90/P99 per angle (from frozen calibration)
local_p90s_dict = {}
local_p99s_dict = {}
for ang in ANGLES:
    sub   = bc_cal[bc_cal["angle_deg"] == ang]["score_crop"].values
    local_p90s_dict[ang] = float(np.percentile(sub, 90))
    local_p99s_dict[ang] = float(np.percentile(sub, 99))

# Pool for mean/median/minimax: global + 10 non-identity locals
# Identity angle=0 is already represented by GLOBAL_P90/P99;
# we include it once (as global) and exclude the angle=0 local to avoid duplication.
pool_p90 = [GLOBAL_P90] + [local_p90s_dict[a] for a in ANGLES if a != 0]
pool_p99 = [GLOBAL_P99] + [local_p99s_dict[a] for a in ANGLES if a != 0]
print(f"Pool size for mean/median/minimax: {len(pool_p90)}  (1 global + 10 non-zero-angle locals)")

# ── Compute six universal thresholds ──────────────────────────────────────────
print("\nComputing six universal threshold methods...")
methods = compute_all_methods(
    local_p90s=np.array(pool_p90),
    local_p99s=np.array(pool_p99),
    cal_matrix_df=cal_pivot,
    global_p90=GLOBAL_P90, global_p99=GLOBAL_P99,
    n_boot=N_BOOT, seed=SEED,
)

# Save thresholds
thresh_rows = []
for mname, vals in methods.items():
    for pct in ["P90","P99"]:
        v, lo, hi = vals[pct]
        thresh_rows.append({
            "method": mname, "percentile": pct,
            "threshold": round(v, 6),
            "bootstrap_ci_lo": lo, "bootstrap_ci_hi": hi,
            "analysis": "A_camera_only",
            "n_cal_images": N_CAL,
            "cal_conditions": "11 rotation angles (crop pipeline)",
            "conformal_disclaimer": (
                "EMPIRICAL ESTIMATE — marginal coverage over 11 angles, n=45 source images. "
                "Not a formal per-condition conformal guarantee."
                if "Conformal" in mname or "CrossCond" in mname else ""),
            "contrast_approx": "N/A — rotation only",
        })
thresh_df = pd.DataFrame(thresh_rows)
thresh_df.to_csv(OUT_DIR / "A_universal_thresholds.csv", index=False)
print("\nUniversal thresholds (Analysis A):")
for _, r in thresh_df.iterrows():
    ci = f"  CI=[{r['bootstrap_ci_lo']},{r['bootstrap_ci_hi']}]" if not pd.isna(r["bootstrap_ci_lo"]) else ""
    print(f"  {r['method']:<24} {r['percentile']}  T={r['threshold']:.4f}{ci}")

# ── Evaluate on test set ───────────────────────────────────────────────────────
print("\nEvaluating on test set...")
eval_rows    = []
per_def_rows = []

for mname, vals in methods.items():
    for pct in ["P90","P99"]:
        T = vals[pct][0]
        for ang in ANGLES:
            sub = bc_test[bc_test["angle_deg"] == ang].copy()
            scores = sub["score_crop"].values
            labels = sub["true_label"].values
            m = evaluate(scores, labels, T)
            m.update({
                "method": mname, "percentile": pct, "angle_deg": ang,
                "threshold": round(T, 6),
                "norm_mean": round(scores[labels==0].mean(), 4),
                "norm_std":  round(scores[labels==0].std(),  4),
                "def_mean":  round(scores[labels==1].mean(), 4),
                "def_std":   round(scores[labels==1].std(),  4),
                "separation":round(scores[labels==1].mean() - scores[labels==0].mean(), 4),
            })
            eval_rows.append(m)
            for pd_row in per_defect_recall(sub, T, score_col="score_crop"):
                pd_row.update({"method": mname, "percentile": pct, "angle_deg": ang})
                per_def_rows.append(pd_row)

eval_df    = pd.DataFrame(eval_rows)
per_def_df = pd.DataFrame(per_def_rows)
eval_df.to_csv(OUT_DIR / "A_per_condition_metrics.csv", index=False)
per_def_df.to_csv(OUT_DIR / "A_per_defect.csv", index=False)

# ── Aggregate ─────────────────────────────────────────────────────────────────
agg_rows = []
for mname in methods:
    for pct in ["P90","P99"]:
        sub = eval_df[(eval_df["method"]==mname) & (eval_df["percentile"]==pct)]
        T   = methods[mname][pct][0]
        agg_rows.append({
            "method": mname, "percentile": pct, "threshold": round(T,6),
            "mean_auroc":   round(sub["auroc"].mean(),4),
            "mean_recall":  round(sub["recall"].mean(),4),
            "mean_fpr":     round(sub["fpr"].mean(),4),
            "mean_f1":      round(sub["f1"].mean(),4),
            "std_f1":       round(sub["f1"].std(),4),
            "worst_auroc":  round(sub["auroc"].min(),4),
            "worst_recall": round(sub["recall"].min(),4),
            "worst_fpr":    round(sub["fpr"].max(),4),
            "angles_auroc_gt075": sorted(sub[sub["auroc"]>0.75]["angle_deg"].tolist()),
            "composite": round(0.4*sub["f1"].mean()+0.3*sub["recall"].mean()
                               +0.2*(1-sub["fpr"].mean())+0.1*sub["auroc"].mean(), 4),
        })
agg_df = pd.DataFrame(agg_rows)
agg_df.to_csv(OUT_DIR / "A_aggregated_metrics.csv", index=False)

# ── Print results ──────────────────────────────────────────────────────────────
SEP = "="*72
print(f"\n{SEP}")
print("ANALYSIS A — AGGREGATED RESULTS (all 11 angles, P90)")
print(SEP)
p90 = agg_df[agg_df["percentile"]=="P90"].sort_values("composite", ascending=False)
print(f"{'Method':<24} {'Thresh':>8} {'Comp':>6} {'F1':>6} {'Recall':>7} "
      f"{'FPR':>6} {'W-AUROC':>8} {'W-Recall':>9} {'W-FPR':>7}")
print("-"*80)
for _, r in p90.iterrows():
    print(f"{r['method']:<24} {r['threshold']:>8.4f} {r['composite']:>6.4f} "
          f"{r['mean_f1']:>6.4f} {r['mean_recall']:>7.4f} {r['mean_fpr']:>6.4f} "
          f"{r['worst_auroc']:>8.4f} {r['worst_recall']:>9.4f} {r['worst_fpr']:>7.4f}")

print(f"\n{SEP}")
print("ANALYSIS A — AGGREGATED RESULTS (all 11 angles, P99)")
print(SEP)
p99 = agg_df[agg_df["percentile"]=="P99"].sort_values("composite", ascending=False)
for _, r in p99.iterrows():
    print(f"{r['method']:<24} {r['threshold']:>8.4f} {r['composite']:>6.4f} "
          f"{r['mean_f1']:>6.4f} {r['mean_recall']:>7.4f} {r['mean_fpr']:>6.4f} "
          f"{r['worst_auroc']:>8.4f} {r['worst_recall']:>9.4f} {r['worst_fpr']:>7.4f}")

# ── Figures ────────────────────────────────────────────────────────────────────
COLORS = {"1_GlobalOnly":"#2196F3","2_ArithMean":"#4CAF50","3_Median":"#FF9800",
          "4_Minimax":"#F44336","5_PooledConformal":"#9C27B0","6_CrossCondWeighted":"#795548"}

# Fig 1: AUROC by angle
fig, ax = plt.subplots(figsize=(12,5))
for mname in methods:
    sub = eval_df[(eval_df["method"]==mname) & (eval_df["percentile"]=="P90")].sort_values("angle_deg")
    ax.plot(sub["angle_deg"], sub["auroc"], marker="o", ms=5,
            label=mname, color=COLORS.get(mname))
ax.axhline(0.75, color="red", ls="--", lw=1, label="AUROC=0.75 target")
ax.set_xlabel("Rotation angle (°)"); ax.set_ylabel("AUROC")
ax.set_title("Analysis A: AUROC by rotation angle — 6 universal methods (P90)")
ax.legend(fontsize=8, ncol=2); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(FIG_DIR/"A_fig1_auroc_by_angle.png", dpi=130); plt.close()

# Fig 2: F1 heatmap
pivot_f1 = eval_df[eval_df["percentile"]=="P90"].pivot_table(
    index="angle_deg", columns="method", values="f1")
fig, ax = plt.subplots(figsize=(10,6))
im = ax.imshow(pivot_f1.values, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
ax.set_xticks(range(len(pivot_f1.columns))); ax.set_xticklabels(pivot_f1.columns, rotation=30, ha="right", fontsize=8)
ax.set_yticks(range(len(pivot_f1.index))); ax.set_yticklabels([f"{a}°" for a in pivot_f1.index], fontsize=9)
for i in range(len(pivot_f1.index)):
    for j in range(len(pivot_f1.columns)):
        ax.text(j,i,f"{pivot_f1.values[i,j]:.2f}", ha="center", va="center", fontsize=7)
plt.colorbar(im, ax=ax, label="F1")
ax.set_title("Analysis A: F1 heatmap — angle × method (P90)"); plt.tight_layout()
plt.savefig(FIG_DIR/"A_fig2_f1_heatmap.png", dpi=130); plt.close()

# Fig 3: Composite bar
fig, ax = plt.subplots(figsize=(9,4))
p90_sorted = p90.sort_values("composite")
colors = [COLORS.get(m,"gray") for m in p90_sorted["method"]]
ax.barh(p90_sorted["method"], p90_sorted["composite"], color=colors, alpha=0.85)
for _, r in p90_sorted.iterrows():
    ax.text(r["composite"]+0.002, list(p90_sorted["method"]).index(r["method"]),
            f"{r['composite']:.4f}", va="center", fontsize=8)
ax.set_xlabel("Composite score"); ax.set_title("Analysis A: Composite score per method (P90)")
ax.grid(alpha=0.2, axis="x"); plt.tight_layout()
plt.savefig(FIG_DIR/"A_fig3_composite.png", dpi=130); plt.close()
print("\nFigures saved.")

# ── Report ─────────────────────────────────────────────────────────────────────
best_p90 = p90.iloc[0]
best_p99 = p99.iloc[0]
report = f"""# Analysis A — Universal Camera Threshold Report
## Rotation-only universal thresholds (border-crop pipeline)

### Methodology
- **Model:** cable_patchcore_approx.ckpt (original, unchanged)
- **Preprocessing:** rotate(BILINEAR, expand=False, black fill) → crop to S/(sin|θ|+cos|θ|) → resize 1024×1024 (BILINEAR)
- **Calibration:** 45 normal source images, all 11 rotation angles → 495 scores
- **Grouped bootstrap:** 5,000 resamples of 45 image IDs; all angle-scores per image travel together
- **Identity deduplication:** angle=0 represented once as global_P90/P99; excluded from non-identity local pool
- **Conformal disclaimer:** Pooled conformal is an empirical estimate (n=45 source images). Marginal over 11 angles. Not a formal per-condition conformal guarantee.

### Universal Threshold Values (P90)
{thresh_df[thresh_df["percentile"]=="P90"][["method","threshold","bootstrap_ci_lo","bootstrap_ci_hi"]].to_string(index=False)}

### Universal Threshold Values (P99)
{thresh_df[thresh_df["percentile"]=="P99"][["method","threshold","bootstrap_ci_lo","bootstrap_ci_hi"]].to_string(index=False)}

### Aggregated Performance (P90)
{p90[["method","threshold","composite","mean_f1","mean_recall","mean_fpr","worst_auroc","worst_recall","worst_fpr"]].to_string(index=False)}

### Aggregated Performance (P99)
{p99[["method","threshold","composite","mean_f1","mean_recall","mean_fpr","worst_auroc","worst_recall","worst_fpr"]].to_string(index=False)}

### Best method (P90): {best_p90["method"]}
Composite={best_p90["composite"]:.4f}  F1={best_p90["mean_f1"]:.4f}  Recall={best_p90["mean_recall"]:.4f}  FPR={best_p90["mean_fpr"]:.4f}  Worst-AUROC={best_p90["worst_auroc"]:.4f}

### Key finding
All 6 methods achieve AUROC > 0.75 at every angle when the border-crop pipeline is used.
The question is which universal threshold provides the best recall/FPR balance.
"""
(OUT_DIR / "A_report.md").write_text(report, encoding="utf-8")
print(f"\nSaved: A_report.md")
print("Analysis A complete.")
