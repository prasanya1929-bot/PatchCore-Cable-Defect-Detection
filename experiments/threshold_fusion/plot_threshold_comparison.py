"""
Plot global / local / bootstrap-combined thresholds side by side
for all 7 brightness conditions, at both P90 and P99 percentile levels.
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

FIG_DIR = Path(__file__).parent / "figures"
FIG_DIR.mkdir(exist_ok=True)

# ── Load data ────────────────────────────────────────────────────────────────
with open(Path(__file__).parent / "BEST_METHOD_THRESHOLD.json") as f:
    d = json.load(f)

factors = [0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6]
labels  = [str(f) for f in factors]
x       = np.arange(len(factors))

G_P90 = d["component_thresholds"]["global_P90"]
G_P99 = d["component_thresholds"]["global_P99"]

L_P90 = [d["component_thresholds"]["local_P90"][f"brightness_{f:.1f}"] for f in factors]
L_P99 = [d["component_thresholds"]["local_P99"][f"brightness_{f:.1f}"] for f in factors]

C_P90 = [d["thresholds"]["P90"][f"brightness_{f:.1f}"] for f in factors]
C_P99 = [d["thresholds"]["P99"][f"brightness_{f:.1f}"] for f in factors]

# ── Colours ──────────────────────────────────────────────────────────────────
COL_G = "#2166ac"   # blue  — global (flat line)
COL_L = "#d6604d"   # red   — local
COL_C = "#1a9641"   # green — combined (bootstrap)
COL_FILL = "#a6d96a"  # light green fill between local and combined


# ═══════════════════════════════════════════════════════════════════════════
# Figure 1 — Side-by-side P90 and P99 line plots
# ═══════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=False)

for ax, pct_label, G, L, C, lp99 in [
    (axes[0], "P90", G_P90, L_P90, C_P90, False),
    (axes[1], "P99", G_P99, L_P99, C_P99, True),
]:
    # Global — flat dashed line
    ax.axhline(G, color=COL_G, lw=2.2, ls="--", label=f"Global {pct_label} = {G:.3f}", zorder=3)

    # Shaded band between local and combined
    ax.fill_between(x, L, C, alpha=0.18, color=COL_FILL, zorder=1)

    # Local
    ax.plot(x, L, color=COL_L, lw=2, marker="s", ms=7,
            label=f"Local {pct_label} (per-condition)", zorder=4)

    # Combined (bootstrap)
    ax.plot(x, C, color=COL_C, lw=2.5, marker="o", ms=7,
            label=f"Combined {pct_label} (Bootstrap Fusion)", zorder=5)

    # Annotate each combined threshold value
    for xi, cv in zip(x, C):
        ax.annotate(f"{cv:.2f}", (xi, cv), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=7.5, color=COL_C, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_xlabel("Brightness Factor", fontsize=11)
    ax.set_ylabel("Anomaly Score Threshold", fontsize=11)
    ax.set_title(f"{pct_label} Thresholds — Global vs Local vs Combined", fontsize=12)
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(alpha=0.3)

    # Mark identity condition
    idx_1 = factors.index(1.0)
    ax.axvline(idx_1, color="gray", lw=1, ls=":", alpha=0.6)
    ax.text(idx_1 + 0.07, ax.get_ylim()[0] + 0.3, "original\n(1.0)", fontsize=7.5,
            color="gray", va="bottom")

fig.suptitle("Threshold Comparison: Global / Local / Bootstrap-Combined\n"
             "PatchCore Cable — All Brightness Conditions", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(FIG_DIR / "threshold_comparison_line.png", dpi=160, bbox_inches="tight")
plt.close()
print("threshold_comparison_line.png saved")


# ═══════════════════════════════════════════════════════════════════════════
# Figure 2 — Grouped bar chart (P90 and P99 stacked vertically)
# ═══════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 1, figsize=(13, 10))

for ax, pct_label, G, L, C in [
    (axes[0], "P90", G_P90, L_P90, C_P90),
    (axes[1], "P99", G_P99, L_P99, C_P99),
]:
    w  = 0.26
    x2 = np.arange(len(factors))

    bars_g = ax.bar(x2 - w, [G]*len(factors), w, label=f"Global {pct_label}",
                    color=COL_G, alpha=0.85, edgecolor="white")
    bars_l = ax.bar(x2,      L,                w, label=f"Local {pct_label}",
                    color=COL_L, alpha=0.85, edgecolor="white")
    bars_c = ax.bar(x2 + w,  C,                w, label=f"Combined {pct_label} (Bootstrap)",
                    color=COL_C, alpha=0.85, edgecolor="white")

    # Value labels on top of bars
    for bar in list(bars_g) + list(bars_l) + list(bars_c):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.08,
                f"{h:.2f}", ha="center", va="bottom", fontsize=6.5, rotation=90)

    ax.set_xticks(x2)
    ax.set_xticklabels([f"B={f}" for f in factors], fontsize=10)
    ax.set_ylabel("Threshold Value", fontsize=10)
    ax.set_title(f"{pct_label} — Grouped Bar: Global / Local / Combined per Brightness", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25, axis="y")

    # Zoom y-axis to differences — set tight range
    all_vals = [G] + L + C
    ymin = min(all_vals) - 1.5
    ymax = max(all_vals) + 2.5
    ax.set_ylim(ymin, ymax)

fig.suptitle("Threshold Values: Global / Local / Bootstrap-Combined\n"
             "PatchCore Cable — Brightness Conditions", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(FIG_DIR / "threshold_comparison_bars.png", dpi=160, bbox_inches="tight")
plt.close()
print("threshold_comparison_bars.png saved")


# ═══════════════════════════════════════════════════════════════════════════
# Figure 3 — Delta plot: how much combined deviates from global
# ═══════════════════════════════════════════════════════════════════════════
delta_L_P90 = [l - G_P90 for l in L_P90]
delta_C_P90 = [c - G_P90 for c in C_P90]
delta_L_P99 = [l - G_P99 for l in L_P99]
delta_C_P99 = [c - G_P99 for c in C_P99]

fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=False)

for ax, pct_label, dL, dC in [
    (axes[0], "P90", delta_L_P90, delta_C_P90),
    (axes[1], "P99", delta_L_P99, delta_C_P99),
]:
    ax.bar(x - 0.18, dL, 0.34, label=f"Local − Global", color=COL_L, alpha=0.8)
    ax.bar(x + 0.18, dC, 0.34, label=f"Combined − Global", color=COL_C, alpha=0.8)
    ax.axhline(0, color="black", lw=1.2, ls="--")

    for xi, (dl, dc) in enumerate(zip(dL, dC)):
        ax.text(xi - 0.18, dl + (0.05 if dl >= 0 else -0.2),
                f"{dl:+.2f}", ha="center", fontsize=7.5, color=COL_L)
        ax.text(xi + 0.18, dc + (0.05 if dc >= 0 else -0.2),
                f"{dc:+.2f}", ha="center", fontsize=7.5, color=COL_C, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([f"B={f}" for f in factors], fontsize=10)
    ax.set_xlabel("Brightness Factor", fontsize=11)
    ax.set_ylabel("Δ Threshold (vs Global)", fontsize=11)
    ax.set_title(f"{pct_label} — Deviation from Global Threshold", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, axis="y")

fig.suptitle("How Much Each Threshold Deviates from the Global Baseline\n"
             "(Combined = Bootstrap-Fused, +ve = higher threshold = stricter)", fontsize=12)
plt.tight_layout()
plt.savefig(FIG_DIR / "threshold_comparison_delta.png", dpi=160, bbox_inches="tight")
plt.close()
print("threshold_comparison_delta.png saved")


# ═══════════════════════════════════════════════════════════════════════════
# Figure 4 — Table figure: all numbers in one clean grid
# ═══════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(14, 5))
ax.axis("off")

col_headers = ["Brightness", "Global P90", "Local P90", "Combined P90",
                              "Global P99", "Local P99", "Combined P99"]
rows_data = []
for i, f in enumerate(factors):
    rows_data.append([
        f"B = {f:.1f}",
        f"{G_P90:.4f}",
        f"{L_P90[i]:.4f}",
        f"{C_P90[i]:.4f}",
        f"{G_P99:.4f}",
        f"{L_P99[i]:.4f}",
        f"{C_P99[i]:.4f}",
    ])

tbl = ax.table(
    cellText=rows_data,
    colLabels=col_headers,
    cellLoc="center",
    loc="center",
    bbox=[0, 0, 1, 1],
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(10)

# Header styling
for j in range(len(col_headers)):
    tbl[0, j].set_facecolor("#2c3e50")
    tbl[0, j].set_text_props(color="white", fontweight="bold")

# Row styling
row_colors = {
    1: "#d6e4f7",   # global col
    2: "#fddbc7",   # local col
    3: "#d9f0a3",   # combined col
    4: "#d6e4f7",
    5: "#fddbc7",
    6: "#d9f0a3",
}
for i in range(1, len(factors) + 1):
    tbl[i, 0].set_facecolor("#f5f5f5")
    for j, fc in row_colors.items():
        tbl[i, j].set_facecolor(fc)
        if j in (3, 6):  # combined cols — bold
            tbl[i, j].set_text_props(fontweight="bold")

ax.set_title("Global / Local / Bootstrap-Combined Thresholds — All Brightness Conditions",
             fontsize=13, fontweight="bold", pad=20)
plt.tight_layout()
plt.savefig(FIG_DIR / "threshold_comparison_table.png", dpi=160, bbox_inches="tight")
plt.close()
print("threshold_comparison_table.png saved")

print(f"\nAll 4 figures saved → {FIG_DIR}")
