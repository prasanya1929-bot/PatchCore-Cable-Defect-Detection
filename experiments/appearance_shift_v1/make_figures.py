"""Generate all publication-quality figures for the appearance-shift experiment."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

EXP   = Path("experiments/appearance_shift_v1")
SUM   = EXP / "shift_summary.csv"
DEF   = EXP / "shift_per_defect.csv"
FIGS  = EXP / "figures"
FIGS.mkdir(exist_ok=True)

assert SUM.exists(), f"Run compute_metrics.py first: {SUM}"
assert DEF.exists(), f"Run compute_metrics.py first: {DEF}"

df  = pd.read_csv(SUM)
dfd = pd.read_csv(DEF)

METHODS = ["global","local","combined_union","combined_intersection"]
METHOD_LABELS = {"global":"Global","local":"Local (condition-specific)",
                 "combined_union":"Combined (union)","combined_intersection":"Combined (intersection)"}
COLORS  = {"global":"#1f77b4","local":"#d62728",
           "combined_union":"#2ca02c","combined_intersection":"#ff7f0e"}
MARKERS = {"global":"o","local":"s","combined_union":"^","combined_intersection":"D"}

def get_series(df, kind, threshold_name, method, metric):
    sub = df[(df["kind"]==kind)&(df["threshold_name"]==threshold_name)&
             (df["method"]==method)].sort_values("factor")
    return sub["factor"].values, sub[metric].values

def axis_vs_factor(ax, kind, tn, metric, ylabel, title_suffix, ylim=(0,1.05)):
    for m in METHODS:
        x, y = get_series(df, kind, tn, m, metric)
        ax.plot(x, y, marker=MARKERS[m], color=COLORS[m], lw=2,
                label=METHOD_LABELS[m])
    ax.axvline(1.0, color="gray", ls=":", lw=1, alpha=0.6)
    ax.set_xlabel(f"{kind.capitalize()} factor"); ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} vs {kind} factor\n({tn} threshold, {title_suffix})")
    ax.set_ylim(*ylim); ax.grid(alpha=0.25); ax.legend(fontsize=8)

# ── Fig 1: AUROC vs brightness/contrast (P99) ────────────────────────────────
fig, axes = plt.subplots(1,2,figsize=(13,5))
for ax, kind in zip(axes,["brightness","contrast"]):
    axis_vs_factor(ax, kind, "P99", "auroc", "AUROC", "cable test set, n=150")
fig.suptitle("AUROC vs appearance factor — Global / Local / Combined (P99)", fontsize=11)
fig.tight_layout()
fig.savefig(FIGS/"fig1_auroc_vs_factor_p99.png", dpi=150); plt.close()
print("Saved fig1")

# ── Fig 2: Recall vs brightness/contrast (P99) ───────────────────────────────
fig, axes = plt.subplots(1,2,figsize=(13,5))
for ax, kind in zip(axes,["brightness","contrast"]):
    axis_vs_factor(ax, kind, "P99", "recall", "Defect recall", "cable test set", (0,1.05))
fig.suptitle("Defect recall vs appearance factor — Global / Local / Combined (P99)", fontsize=11)
fig.tight_layout()
fig.savefig(FIGS/"fig2_recall_vs_factor_p99.png", dpi=150); plt.close()
print("Saved fig2")

# ── Fig 3: FPR vs brightness/contrast (P99) ──────────────────────────────────
fig, axes = plt.subplots(1,2,figsize=(13,5))
for ax, kind in zip(axes,["brightness","contrast"]):
    axis_vs_factor(ax, kind, "P99", "fpr", "Normal FPR", "cable test set", (-0.02,1.05))
fig.suptitle("Normal FPR vs appearance factor — Global / Local / Combined (P99)", fontsize=11)
fig.tight_layout()
fig.savefig(FIGS/"fig3_fpr_vs_factor_p99.png", dpi=150); plt.close()
print("Saved fig3")

# ── Fig 4: F1 vs brightness/contrast (P99) ───────────────────────────────────
fig, axes = plt.subplots(1,2,figsize=(13,5))
for ax, kind in zip(axes,["brightness","contrast"]):
    axis_vs_factor(ax, kind, "P99", "f1", "F1 score", "cable test set", (0,1.05))
fig.suptitle("F1 score vs appearance factor — Global / Local / Combined (P99)", fontsize=11)
fig.tight_layout()
fig.savefig(FIGS/"fig4_f1_vs_factor_p99.png", dpi=150); plt.close()
print("Saved fig4")

# ── Fig 5: P90 counterpart summary ───────────────────────────────────────────
fig, axes = plt.subplots(2,2,figsize=(13,10))
metric_pairs = [("auroc","AUROC"),("recall","Recall"),("fpr","FPR"),("f1","F1")]
for idx,(metric,label) in enumerate(metric_pairs):
    ax = axes[idx//2][idx%2]
    for m in METHODS:
        sub = df[(df["threshold_name"]=="P90")&(df["method"]==m)&(df["kind"]=="brightness")].sort_values("factor")
        ax.plot(sub["factor"], sub[metric], marker=MARKERS[m], color=COLORS[m],
                ls="-", lw=1.5, label=f"{METHOD_LABELS[m]} (bright)")
        sub2 = df[(df["threshold_name"]=="P90")&(df["method"]==m)&(df["kind"]=="contrast")].sort_values("factor")
        ax.plot(sub2["factor"], sub2[metric], marker=MARKERS[m], color=COLORS[m],
                ls="--", lw=1.5, alpha=0.6, label=f"{METHOD_LABELS[m]} (contrast)")
    ax.axvline(1.0, color="gray",ls=":",lw=1,alpha=0.5)
    ax.set_xlabel("Factor"); ax.set_ylabel(label); ax.set_title(f"{label} (P90)")
    ax.set_ylim(-0.02,1.05); ax.grid(alpha=0.2)
axes[0][0].legend(fontsize=6, ncol=2)
fig.suptitle("P90 threshold — all metrics vs appearance factor\n(solid=brightness, dashed=contrast)", fontsize=10)
fig.tight_layout()
fig.savefig(FIGS/"fig5_p90_all_metrics.png", dpi=150); plt.close()
print("Saved fig5")

# ── Fig 6: Per-defect recall at original vs extreme conditions ────────────────
DEFECT_TYPES = ["bent_wire","cable_swap","combined","cut_inner_insulation",
                "cut_outer_insulation","missing_cable","missing_wire","poke_insulation"]
CONDITIONS_SHOW = ["original","brightness_0.4","brightness_1.6","contrast_0.4","contrast_1.6"]
fig, axes = plt.subplots(1,len(CONDITIONS_SHOW),figsize=(18,5),sharey=True)
for ax, cond in zip(axes,CONDITIONS_SHOW):
    sub = dfd[(dfd["condition"]==cond)&(dfd["threshold_name"]=="P99")&(dfd["method"]=="global")]
    sub = sub.set_index("defect_type").reindex(DEFECT_TYPES)
    recall = sub["recall"].fillna(0).values
    x = np.arange(len(DEFECT_TYPES))
    ax.barh(x, recall, color="#1f77b4", alpha=0.8)
    ax.set_yticks(x); ax.set_yticklabels([d.replace("_","\n") for d in DEFECT_TYPES], fontsize=7)
    ax.set_xlim(0,1.05); ax.set_xlabel("Recall"); ax.set_title(cond.replace("_"," "), fontsize=9)
    ax.axvline(0.5,color="red",ls=":",lw=0.8,alpha=0.6)
    ax.grid(axis="x",alpha=0.2)
fig.suptitle("Per-defect recall at P99 global threshold\n(selected conditions)", fontsize=10)
fig.tight_layout()
fig.savefig(FIGS/"fig6_per_defect_recall.png", dpi=150); plt.close()
print("Saved fig6")

# ── Fig 7: Method comparison heatmap at P99 ──────────────────────────────────
all_conds = sorted(df["condition"].unique(),
                   key=lambda c: (0 if c=="original" else (1 if "brightness" in c else 2),
                                  float(c.split("_")[-1]) if c!="original" else 0))
fig, axes = plt.subplots(1,2,figsize=(16,7))
for ax_i, metric in enumerate(["recall","fpr"]):
    data = []
    for m in METHODS:
        row_data = []
        for cond in all_conds:
            val = df[(df["condition"]==cond)&(df["method"]==m)&
                     (df["threshold_name"]=="P99")][metric]
            row_data.append(float(val.iloc[0]) if len(val) else float("nan"))
        data.append(row_data)
    ax = axes[ax_i]
    im = ax.imshow(data, aspect="auto", vmin=0, vmax=1,
                   cmap="RdYlGn" if metric=="recall" else "RdYlGn_r")
    ax.set_xticks(range(len(all_conds)))
    ax.set_xticklabels([c.replace("_","\n") for c in all_conds], fontsize=7, rotation=45, ha="right")
    ax.set_yticks(range(len(METHODS)))
    ax.set_yticklabels([METHOD_LABELS[m] for m in METHODS], fontsize=9)
    ax.set_title(f"{'Defect Recall' if metric=='recall' else 'Normal FPR'} at P99", fontsize=10)
    plt.colorbar(im, ax=ax, shrink=0.8)
    for i in range(len(METHODS)):
        for j in range(len(all_conds)):
            ax.text(j, i, f"{data[i][j]:.2f}", ha="center", va="center", fontsize=6)
fig.suptitle("Method comparison heatmap — P99 threshold", fontsize=11)
fig.tight_layout()
fig.savefig(FIGS/"fig7_method_heatmap_p99.png", dpi=150); plt.close()
print("Saved fig7")

print("\nAll figures saved to", FIGS)
