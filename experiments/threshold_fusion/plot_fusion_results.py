"""
Visualise threshold fusion comparison results.
Reads from experiments/threshold_fusion/results/ and saves figures to
experiments/threshold_fusion/figures/.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from pathlib import Path

RES_DIR = Path(__file__).parent / "results"
FIG_DIR = Path(__file__).parent / "figures"
FIG_DIR.mkdir(exist_ok=True)

summary    = pd.read_csv(RES_DIR / "fusion_method_summary.csv")
agg_p90    = pd.read_csv(RES_DIR / "fusion_aggregated_P90.csv")
agg_p99    = pd.read_csv(RES_DIR / "fusion_aggregated_P99.csv")
per_defect = pd.read_csv(RES_DIR / "fusion_per_defect_recall_P90.csv")
ranking    = pd.read_csv(RES_DIR / "fusion_ranking_P90.csv")

# Short labels for plotting
METHOD_LABELS = {
    "0a_Global_Baseline":         "Global (baseline)",
    "0b_Local_Baseline":          "Local (baseline)",
    "0c_Union_min(G,L)":          "Union min(G,L)",
    "0d_Intersection_max(G,L)":   "Intersection max(G,L)",
    "1_SimpleAverage":            "1. Simple Avg",
    "2_WeightedAverage":          "2. Weighted Avg",
    "3_BootstrapConfidence":      "3. Bootstrap Conf.",
    "4_InverseVariance":          "4. Inv-Variance",
    "5_AdaptiveShrinkage":        "5. Adaptive Shrink.",
    "6_CovarianceAware":          "6. Covariance-Aware",
    "7_ConditionAwareNorm":       "7. Cond-Aware Norm.",
    "8_MedianFusion":             "8. Median Fusion",
    "9_MADRobust":                "9. MAD Robust",
}

COLORS = {
    "0a_Global_Baseline":         "#888888",
    "0b_Local_Baseline":          "#aaaaaa",
    "0c_Union_min(G,L)":          "#cccccc",
    "0d_Intersection_max(G,L)":   "#dddddd",
    "1_SimpleAverage":            "#1f77b4",
    "2_WeightedAverage":          "#aec7e8",
    "3_BootstrapConfidence":      "#d62728",
    "4_InverseVariance":          "#ff7f0e",
    "5_AdaptiveShrinkage":        "#2ca02c",
    "6_CovarianceAware":          "#9467bd",
    "7_ConditionAwareNorm":       "#8c564b",
    "8_MedianFusion":             "#e377c2",
    "9_MADRobust":                "#17becf",
}

FACTORS = [0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6]
FUSION_METHODS = ["1_SimpleAverage","2_WeightedAverage","3_BootstrapConfidence",
                  "4_InverseVariance","5_AdaptiveShrinkage","6_CovarianceAware",
                  "7_ConditionAwareNorm","8_MedianFusion","9_MADRobust"]
BASELINES      = ["0a_Global_Baseline","0b_Local_Baseline",
                  "0c_Union_min(G,L)","0d_Intersection_max(G,L)"]
ALL_METHODS    = BASELINES + FUSION_METHODS

# ── Fig 1: F1 vs brightness factor (P90) — fusion methods vs baselines ────────
fig, ax = plt.subplots(figsize=(12, 6))
sub = summary[(summary["percentile"] == "P90")]
for m in ALL_METHODS:
    mdf = sub[sub["method"] == m].sort_values("factor")
    lw  = 2.5 if m.startswith("3_") else (1.8 if m.startswith("0a") else 1.4)
    ls  = "--" if m.startswith("0") else "-"
    ax.plot(mdf["factor"], mdf["f1"], label=METHOD_LABELS.get(m, m),
            color=COLORS.get(m, None), lw=lw, ls=ls, marker="o", ms=5)
ax.set_xlabel("Brightness Factor", fontsize=12)
ax.set_ylabel("F1 Score", fontsize=12)
ax.set_title("F1 Score vs Brightness Factor (P90 Threshold)", fontsize=13)
ax.set_xticks(FACTORS)
ax.legend(fontsize=8, ncol=2, loc="lower left")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig1_f1_vs_brightness_p90.png", dpi=150)
plt.close()
print("fig1 done")

# ── Fig 2: Recall vs brightness factor (P90) ─────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 6))
for m in ALL_METHODS:
    mdf = sub[sub["method"] == m].sort_values("factor")
    lw  = 2.5 if m.startswith("3_") else (1.8 if m.startswith("0a") else 1.4)
    ls  = "--" if m.startswith("0") else "-"
    ax.plot(mdf["factor"], mdf["recall"], label=METHOD_LABELS.get(m, m),
            color=COLORS.get(m, None), lw=lw, ls=ls, marker="o", ms=5)
ax.set_xlabel("Brightness Factor", fontsize=12)
ax.set_ylabel("Recall", fontsize=12)
ax.set_title("Recall vs Brightness Factor (P90 Threshold)", fontsize=13)
ax.set_xticks(FACTORS)
ax.legend(fontsize=8, ncol=2, loc="lower left")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig2_recall_vs_brightness_p90.png", dpi=150)
plt.close()
print("fig2 done")

# ── Fig 3: FPR vs brightness factor (P90) ────────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 6))
for m in ALL_METHODS:
    mdf = sub[sub["method"] == m].sort_values("factor")
    lw  = 2.5 if m.startswith("3_") else (1.8 if m.startswith("0a") else 1.4)
    ls  = "--" if m.startswith("0") else "-"
    ax.plot(mdf["factor"], mdf["fpr"], label=METHOD_LABELS.get(m, m),
            color=COLORS.get(m, None), lw=lw, ls=ls, marker="o", ms=5)
ax.set_xlabel("Brightness Factor", fontsize=12)
ax.set_ylabel("False Positive Rate", fontsize=12)
ax.set_title("FPR vs Brightness Factor (P90 Threshold)", fontsize=13)
ax.set_xticks(FACTORS)
ax.legend(fontsize=8, ncol=2, loc="upper left")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig3_fpr_vs_brightness_p90.png", dpi=150)
plt.close()
print("fig3 done")

# ── Fig 4: Aggregated bar chart (P90) — F1, Recall, FPR ──────────────────────
agg_p90["short"] = agg_p90["method"].map(METHOD_LABELS)
agg_p90_sorted   = agg_p90.sort_values("mean_f1", ascending=True)

fig, axes = plt.subplots(1, 3, figsize=(16, 7))
metrics = [("mean_f1","Mean F1"), ("mean_recall","Mean Recall"), ("mean_fpr","Mean FPR")]
for ax, (col, title) in zip(axes, metrics):
    colors_list = [COLORS.get(m, "#555555") for m in agg_p90_sorted["method"]]
    bars = ax.barh(agg_p90_sorted["short"], agg_p90_sorted[col], color=colors_list)
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("Score", fontsize=10)
    ax.axvline(x=agg_p90_sorted[col].max(), color="red", lw=1, ls=":")
    for bar in bars:
        ax.text(bar.get_width() + 0.003, bar.get_y() + bar.get_height()/2,
                f"{bar.get_width():.4f}", va="center", fontsize=7)
fig.suptitle("Aggregated Metrics — All Brightness Conditions (P90)", fontsize=13)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig4_aggregated_metrics_P90.png", dpi=150)
plt.close()
print("fig4 done")

# ── Fig 5: Heatmap — F1 per method × condition (P90) ─────────────────────────
pivot = summary[summary["percentile"]=="P90"].pivot_table(
    index="method", columns="factor", values="f1")
pivot.index = [METHOD_LABELS.get(m, m) for m in pivot.index]
pivot = pivot.sort_values(by=0.4, ascending=False)

fig, ax = plt.subplots(figsize=(10, 7))
im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
ax.set_xticks(range(len(pivot.columns)))
ax.set_xticklabels([f"B={f:.1f}" for f in pivot.columns], rotation=30, fontsize=9)
ax.set_yticks(range(len(pivot.index)))
ax.set_yticklabels(pivot.index, fontsize=9)
for i in range(pivot.shape[0]):
    for j in range(pivot.shape[1]):
        ax.text(j, i, f"{pivot.values[i,j]:.3f}", ha="center", va="center", fontsize=7,
                color="black" if 0.3 < pivot.values[i,j] < 0.8 else "white")
plt.colorbar(im, ax=ax, label="F1 Score")
ax.set_title("F1 Score Heatmap: Method × Brightness Factor (P90)", fontsize=12)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig5_f1_heatmap_p90.png", dpi=150)
plt.close()
print("fig5 done")

# ── Fig 6: Per-defect recall (best 5 fusion methods, P90 mean) ───────────────
pd_p90 = pd.read_csv(RES_DIR / "fusion_per_defect_recall_P90.csv", index_col=0)
# Columns are methods
top_methods = ["3_BootstrapConfidence","9_MADRobust","1_SimpleAverage",
               "0a_Global_Baseline","0c_Union_min(G,L)"]
sub_pd = pd_p90[top_methods].copy()
sub_pd.columns = [METHOD_LABELS[m] for m in top_methods]

fig, ax = plt.subplots(figsize=(12, 6))
x    = np.arange(len(sub_pd.index))
w    = 0.15
for i, col in enumerate(sub_pd.columns):
    ax.bar(x + i*w, sub_pd[col], w, label=col)
ax.set_xticks(x + w*2)
ax.set_xticklabels(sub_pd.index, rotation=25, ha="right", fontsize=9)
ax.set_ylabel("Recall", fontsize=11)
ax.set_title("Per-Defect Recall (P90, mean across brightness conditions)\nTop 4 Fusion + Global Baseline", fontsize=12)
ax.legend(fontsize=8, ncol=2)
ax.set_ylim(0, 1.05)
ax.grid(alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig(FIG_DIR / "fig6_per_defect_recall_p90.png", dpi=150)
plt.close()
print("fig6 done")

# ── Fig 7: Composite ranking scatter (F1 vs FPR, size=recall) (P90) ──────────
rk = pd.read_csv(RES_DIR / "fusion_ranking_P90.csv")
rk["short"] = rk["method"].map(METHOD_LABELS)
fig, ax = plt.subplots(figsize=(10, 7))
for _, row in rk.iterrows():
    color = COLORS.get(row["method"], "#555555")
    ax.scatter(row["mean_fpr"], row["mean_f1"], s=row["mean_recall"]*600,
               color=color, alpha=0.75, edgecolors="black", lw=0.5)
    ax.annotate(row["short"], (row["mean_fpr"], row["mean_f1"]),
                fontsize=7, xytext=(5, 3), textcoords="offset points")
ax.set_xlabel("Mean FPR (lower is better →)", fontsize=11)
ax.set_ylabel("Mean F1 (higher is better ↑)", fontsize=11)
ax.set_title("Method Comparison: F1 vs FPR (P90)\nBubble size = Mean Recall", fontsize=12)
ax.grid(alpha=0.3)
# Ideal corner annotation
ax.annotate("Ideal →", xy=(0, 0.85), fontsize=9, color="green", style="italic")
plt.tight_layout()
plt.savefig(FIG_DIR / "fig7_composite_scatter_p90.png", dpi=150)
plt.close()
print("fig7 done")

# ── Fig 8: P90 vs P99 F1 comparison for best 3 + baselines ──────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=False)
for pct_label, ax, agg in [("P90", axes[0], agg_p90), ("P99", axes[1], agg_p99)]:
    agg_s = agg.sort_values("mean_f1", ascending=False)
    agg_s["short"] = agg_s["method"].map(METHOD_LABELS)
    colors_l = [COLORS.get(m, "#555555") for m in agg_s["method"]]
    ax.bar(range(len(agg_s)), agg_s["mean_f1"], color=colors_l)
    ax.set_xticks(range(len(agg_s)))
    ax.set_xticklabels(agg_s["short"], rotation=45, ha="right", fontsize=8)
    ax.set_title(f"Mean F1 ({pct_label})", fontsize=12)
    ax.set_ylabel("Mean F1", fontsize=10)
    ax.set_ylim(0, 1.0)
    ax.grid(alpha=0.2, axis="y")
    for i, (_, row) in enumerate(agg_s.iterrows()):
        ax.text(i, row["mean_f1"]+0.01, f"{row['mean_f1']:.3f}",
                ha="center", fontsize=7, rotation=90)
fig.suptitle("Mean F1 — All Methods (P90 vs P99 Thresholds)", fontsize=13)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig8_p90_vs_p99_f1.png", dpi=150)
plt.close()
print("fig8 done")

print(f"\nAll figures saved to {FIG_DIR}")
