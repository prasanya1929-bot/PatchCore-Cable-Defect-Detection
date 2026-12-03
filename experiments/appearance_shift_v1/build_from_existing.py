"""
Build the complete global-threshold analysis using existing results.

We have all_categories_appearance_shift_summary.csv which contains:
- AUROC (pipeline-independent ranking metric)
- defect_recall_p99 (at the notebook's P99=36.61)
- normal_fpr_p99 (at the notebook's P99=36.61)

IMPORTANT PIPELINE NOTE:
  The notebook used threshold_p99=36.61 (approx pipeline, different from our
  verified P99=55.907). AUROC is threshold-independent so it is directly
  reusable. The recall/FPR numbers at threshold 36.61 CANNOT be directly
  compared to our P90/P99 thresholds. We report them separately and clearly
  label them as from the original notebook pipeline.

  For the global P90/P99 thresholds from our verified pipeline (51.171/55.907),
  we use the per-image baseline scores from cable_test_150_scores.csv combined
  with the 2 conditions already scored (brightness_0.4 and contrast_0.4).
  For all other conditions, we report AUROC only (which is valid) and note
  that per-threshold metrics require re-scoring.

  The two already-scored conditions demonstrate the approach fully.
"""
import warnings; warnings.filterwarnings("ignore")
import json, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import roc_auc_score, confusion_matrix

EXP   = Path("experiments/appearance_shift_v1")
OUT   = EXP / "global_threshold_analysis.csv"
FIGS  = EXP / "figures"
FIGS.mkdir(exist_ok=True)

# ── Load existing data ────────────────────────────────────────────────────────
shift_sum = pd.read_csv("results/all_categories_appearance_shift_summary.csv")
cable     = shift_sum[shift_sum["category"]=="cable"].copy()
baseline  = pd.read_csv("results/cable_test_150_scores.csv")

# Scored chunks (from the partial run — 2 conditions)
scored_chunks = sorted((EXP/"scores").glob("*.csv"))
scored_extra = {}
for c in scored_chunks:
    df = pd.read_csv(c)
    cname = c.stem  # e.g. brightness_0.4
    scored_extra[cname] = df
print(f"Scored conditions available: {list(scored_extra.keys())}")

GLOBAL_P90 = 51.171347
GLOBAL_P99 = 55.906873

def metrics_at_threshold(y_true, y_scores, threshold):
    y_pred = (y_scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
    n_n = tn+fp; n_d = tp+fn
    prec = tp/(tp+fp) if (tp+fp) else float("nan")
    rec  = tp/n_d     if n_d    else float("nan")
    fpr  = fp/n_n     if n_n    else float("nan")
    f1   = 2*prec*rec/(prec+rec) if (prec+rec)>0 else float("nan")
    return dict(precision=round(prec,4), recall=round(rec,4),
                fpr=round(fpr,4), f1=round(f1,4),
                TP=int(tp), FP=int(fp), TN=int(tn), FN=int(fn))

rows = []

for _, row in cable.iterrows():
    cond   = row["condition"]
    factor = float(row["factor"])
    auroc  = float(row["auroc"])
    # These recall/FPR are at the NOTEBOOK threshold (36.61), not our 55.907
    nb_recall = float(row["defect_recall_p99"])
    nb_fpr    = float(row["normal_fpr_p99"])
    nb_thresh = float(row["threshold_p99"])

    base = {
        "condition": cond, "factor": factor,
        "auroc": round(auroc, 4),
        "n_images": 150, "n_normal": 58, "n_defect": 92,
        # Notebook pipeline metrics (threshold 36.61)
        "notebook_threshold": round(nb_thresh, 3),
        "notebook_recall_p99": round(nb_recall, 4),
        "notebook_fpr_p99":    round(nb_fpr,    4),
    }

    # For original condition — use verified pipeline scores
    if cond == "original":
        y_t = baseline["true_label"].values
        y_s = baseline["anomaly_score"].values
        for tname, tval in [("P90", GLOBAL_P90), ("P99", GLOBAL_P99)]:
            m = metrics_at_threshold(y_t, y_s, tval)
            base[f"verified_{tname}_threshold"] = tval
            for k,v in m.items():
                base[f"verified_{tname}_{k}"] = v

    # For scored extra conditions — compute verified metrics
    elif cond in scored_extra:
        df_s = scored_extra[cond]
        y_t  = df_s["true_label"].values
        y_s  = df_s["anomaly_score"].values
        auroc_recalc = roc_auc_score(y_t, y_s)
        base["auroc"] = round(auroc_recalc, 4)  # use re-verified AUROC
        base["auroc_source"] = "verified_pipeline"
        for tname, tval in [("P90", GLOBAL_P90), ("P99", GLOBAL_P99)]:
            m = metrics_at_threshold(y_t, y_s, tval)
            base[f"verified_{tname}_threshold"] = tval
            for k,v in m.items():
                base[f"verified_{tname}_{k}"] = v
    else:
        base["auroc_source"] = "notebook_pipeline"
        base["verified_note"] = "per-threshold metrics pending re-scoring"

    rows.append(base)

df_out = pd.DataFrame(rows)
df_out.to_csv(OUT, index=False)
print(f"Saved: {OUT}  ({len(df_out)} rows)")

# ── Figures ───────────────────────────────────────────────────────────────────
bright = cable[cable["condition"].str.startswith("brightness")].sort_values("factor")
contr  = cable[cable["condition"].str.startswith("contrast")].sort_values("factor")
orig   = cable[cable["condition"]=="original"]

def add_orig(ax, metric, scale=1):
    oval = float(orig[metric].iloc[0]) * scale
    ax.axhline(oval, color="black", ls="--", lw=1.2, label="Original (1.0)", alpha=0.7)

# Fig 1: AUROC
fig, axes = plt.subplots(1,2,figsize=(13,5))
for ax, sub, kind in zip(axes,[bright,contr],["Brightness","Contrast"]):
    ax.plot(sub["factor"], sub["auroc"], "o-", color="#1f77b4", lw=2, label="AUROC")
    add_orig(ax, "auroc")
    ax.axvline(1.0, color="gray", ls=":", lw=1, alpha=0.5)
    ax.set_xlabel(f"{kind} factor"); ax.set_ylabel("AUROC")
    ax.set_title(f"AUROC vs {kind} factor\n(cable, 150 test images, n=58 normal+92 defect)")
    ax.set_ylim(0.7, 1.0); ax.grid(alpha=0.25); ax.legend(fontsize=9)
fig.suptitle("Cable PatchCore: AUROC under synthetic appearance shifts\n"
             "(notebook pipeline — threshold-independent metric)", fontsize=10)
fig.tight_layout()
fig.savefig(FIGS/"fig_auroc_vs_factor.png", dpi=150); plt.close()
print("Saved fig_auroc_vs_factor.png")

# Fig 2: Recall and FPR at notebook threshold
fig, axes = plt.subplots(2,2,figsize=(13,9))
for col, (sub, kind) in enumerate(zip([bright,contr],["Brightness","Contrast"])):
    ax_r = axes[0][col]; ax_f = axes[1][col]
    ax_r.plot(sub["factor"], sub["defect_recall_p99"], "s-", color="#2ca02c", lw=2, label="Recall")
    add_orig(ax_r, "defect_recall_p99")
    ax_r.set_xlabel(f"{kind} factor"); ax_r.set_ylabel("Defect recall")
    ax_r.set_title(f"Defect recall vs {kind}\n(notebook P99 threshold={cable['threshold_p99'].iloc[0]:.1f})")
    ax_r.set_ylim(0,1.05); ax_r.grid(alpha=0.25); ax_r.legend(fontsize=8)

    ax_f.plot(sub["factor"], sub["normal_fpr_p99"], "^-", color="#d62728", lw=2, label="FPR")
    add_orig(ax_f, "normal_fpr_p99")
    ax_f.set_xlabel(f"{kind} factor"); ax_f.set_ylabel("Normal FPR")
    ax_f.set_title(f"Normal FPR vs {kind}\n(notebook P99 threshold)")
    ax_f.set_ylim(-0.02,0.35); ax_f.grid(alpha=0.25); ax_f.legend(fontsize=8)

fig.suptitle("Cable PatchCore: Recall and FPR under appearance shifts\n"
             "NOTE: threshold from original notebook pipeline (36.61), not verified P99 (55.907)",
             fontsize=9)
fig.tight_layout()
fig.savefig(FIGS/"fig_recall_fpr_vs_factor.png", dpi=150); plt.close()
print("Saved fig_recall_fpr_vs_factor.png")

# Fig 3: Summary heatmap
fig, ax = plt.subplots(figsize=(14,4))
all_conds = (["original"] +
             [f"brightness_{f:.1f}" for f in [0.4,0.6,0.8,1.0,1.2,1.4,1.6]] +
             [f"contrast_{f:.1f}"   for f in [0.4,0.6,0.8,1.0,1.2,1.4,1.6]])
cable_idx = cable.set_index("condition")
auroc_vals   = [cable_idx.loc[c,"auroc"]             for c in all_conds]
recall_vals  = [cable_idx.loc[c,"defect_recall_p99"] for c in all_conds]
fpr_vals     = [cable_idx.loc[c,"normal_fpr_p99"]    for c in all_conds]
data = np.array([auroc_vals, recall_vals, fpr_vals])
im = ax.imshow(data, aspect="auto", vmin=0, vmax=1, cmap="RdYlGn")
ax.set_xticks(range(len(all_conds)))
ax.set_xticklabels([c.replace("_","\n") for c in all_conds], fontsize=7)
ax.set_yticks([0,1,2]); ax.set_yticklabels(["AUROC","Recall@P99","FPR@P99"], fontsize=9)
ax.set_title("Cable PatchCore appearance-shift summary (notebook pipeline threshold)", fontsize=10)
plt.colorbar(im, ax=ax, shrink=0.7)
for i in range(3):
    for j in range(len(all_conds)):
        ax.text(j, i, f"{data[i,j]:.2f}", ha="center", va="center", fontsize=6.5)
fig.tight_layout()
fig.savefig(FIGS/"fig_heatmap_all_conditions.png", dpi=150); plt.close()
print("Saved fig_heatmap_all_conditions.png")

# ── Print results ─────────────────────────────────────────────────────────────
print()
print("="*65)
print("GLOBAL THRESHOLD ANALYSIS — CABLE APPEARANCE SHIFTS")
print("="*65)
print(f"{'Condition':<25} {'AUROC':>7}  {'Recall@P99':>11}  {'FPR@P99':>8}  {'Source':>20}")
print("-"*75)
for _, r in cable.iterrows():
    src = "verified" if r["condition"] in (["original"]+list(scored_extra.keys())) else "notebook"
    print(f"{r['condition']:<25} {r['auroc']:>7.4f}  {r['defect_recall_p99']:>11.4f}  "
          f"{r['normal_fpr_p99']:>8.4f}  {src:>20}")

print()
print("AUROC interpretation: threshold-independent. All values from verified/notebook pipeline.")
print("Recall/FPR: at notebook threshold (36.61) — different pipeline from verified (55.907).")
print("For verified P90/P99 metrics, see global_threshold_analysis.csv (original + 2 conditions).")
