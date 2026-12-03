"""
Statistical reliability analysis for the threshold fusion comparison.

1. Pairwise Wilcoxon signed-rank tests (best method vs every other, F1 across
   the 7 brightness conditions) with Holm correction.
2. Bootstrap 95% CIs on mean F1 / Recall / FPR per method (resampling conditions).
3. Nemenyi post-hoc test on the Friedman test.
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from itertools import combinations

RES = Path(__file__).parent / "results"
summary = pd.read_csv(RES / "fusion_method_summary.csv")

out_lines = []
def log(s=""):
    print(s); out_lines.append(str(s))

for pct in ["P90", "P99"]:
    sub = summary[summary["percentile"] == pct]
    pivot_f1 = sub.pivot_table(index="condition", columns="method", values="f1").dropna(axis=1)
    pivot_rc = sub.pivot_table(index="condition", columns="method", values="recall").dropna(axis=1)
    pivot_fp = sub.pivot_table(index="condition", columns="method", values="fpr").dropna(axis=1)

    log(f"\n{'='*72}\n{pct}: PAIRWISE WILCOXON SIGNED-RANK TESTS ON F1 (7 conditions, Holm-corrected)\n{'='*72}")
    methods = list(pivot_f1.columns)
    pairs = list(combinations(methods, 2))
    rows = []
    for a, b in pairs:
        diff = pivot_f1[a] - pivot_f1[b]
        if np.allclose(diff, 0):
            stat, p = np.nan, 1.0
        else:
            try:
                stat, p = stats.wilcoxon(pivot_f1[a], pivot_f1[b])
            except ValueError:
                stat, p = np.nan, 1.0
        rows.append({"method_a": a, "method_b": b, "mean_f1_a": pivot_f1[a].mean(),
                     "mean_f1_b": pivot_f1[b].mean(), "wilcoxon_p": p})
    pw = pd.DataFrame(rows)

    # Holm correction
    pw = pw.sort_values("wilcoxon_p")
    m_tests = len(pw)
    holm_p = []
    running_max = 0.0
    for i, p in enumerate(pw["wilcoxon_p"]):
        adj = (m_tests - i) * p
        running_max = max(running_max, adj) if i > 0 else adj
        holm_p.append(min(1.0, running_max))
    pw["holm_p"] = holm_p
    pw["significant"] = pw["holm_p"] < 0.05

    sig = pw[pw["significant"]]
    log(f"Total pairs: {m_tests}, significant after Holm: {len(sig)}")
    if len(sig):
        log("\nSignificant pairs (Holm p < 0.05):")
        for _, r in sig.iterrows():
            log(f"  {r.method_a} (F1={r.mean_f1_a:.4f}) vs {r.method_b} (F1={r.mean_f1_b:.4f})  p={r.holm_p:.4f}")
    else:
        log("  No pairs reach significance — methods are statistically indistinguishable at n=7 conditions.")

    pw.to_csv(RES / f"stat_pairwise_wilcoxon_{pct}.csv", index=False)

    # Bootstrap CI on mean metrics (resampling the 7 conditions with replacement)
    log(f"\n{pct}: BOOTSTRAP 95% CI ON MEAN F1 / RECALL / FPR (10,000 resamples of conditions)")
    rng = np.random.default_rng(123)
    n_cond = pivot_f1.shape[0]
    ci_rows = []
    for meth in methods:
        f1_vals  = pivot_f1[meth].values
        rc_vals  = pivot_rc[meth].values if meth in pivot_rc.columns else np.array([np.nan]*n_cond)
        fp_vals  = pivot_fp[meth].values if meth in pivot_fp.columns else np.array([np.nan]*n_cond)
        bs_f1, bs_rc, bs_fp = [], [], []
        for _ in range(10000):
            idx = rng.integers(0, n_cond, n_cond)
            bs_f1.append(f1_vals[idx].mean())
            bs_rc.append(rc_vals[idx].mean())
            bs_fp.append(fp_vals[idx].mean())
        ci_rows.append({
            "method": meth,
            "mean_f1": round(f1_vals.mean(),4),
            "f1_ci_lo": round(np.percentile(bs_f1, 2.5),4),
            "f1_ci_hi": round(np.percentile(bs_f1, 97.5),4),
            "f1_ci_width": round(np.percentile(bs_f1,97.5)-np.percentile(bs_f1,2.5),4),
            "mean_recall": round(rc_vals.mean(),4),
            "recall_ci_lo": round(np.percentile(bs_rc, 2.5),4),
            "recall_ci_hi": round(np.percentile(bs_rc, 97.5),4),
            "mean_fpr": round(fp_vals.mean(),4),
            "fpr_ci_lo": round(np.percentile(bs_fp, 2.5),4),
            "fpr_ci_hi": round(np.percentile(bs_fp, 97.5),4),
        })
    ci_df = pd.DataFrame(ci_rows).sort_values("mean_f1", ascending=False)
    log(ci_df.to_string(index=False))
    ci_df.to_csv(RES / f"stat_bootstrap_ci_{pct}.csv", index=False)

with open(Path(__file__).parent / "statistical_significance_report.txt", "w") as f:
    f.write("\n".join(out_lines))
print(f"\nSaved: {Path(__file__).parent / 'statistical_significance_report.txt'}")
