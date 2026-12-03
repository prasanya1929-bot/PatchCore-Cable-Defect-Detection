"""Extract all verified numbers for the corrected report."""
import pandas as pd, numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT  = Path(__file__).parent

df   = pd.read_csv(OUT / "unified_comparison.csv")
pdr  = pd.read_csv(OUT / "per_defect_recall.csv")
ci_a = pd.read_csv(ROOT / "experiments/threshold_audit/results/audit_ci_analysis_A.csv")
ci_b = pd.read_csv(ROOT / "experiments/threshold_audit/results/audit_ci_analysis_B_exact.csv")

METHODS = ["global","local","bootstrap_combined"]

def agg(sdf):
    rows = {}
    for m in METHODS:
        sub = sdf[sdf["method"]==m]
        rows[m] = {
            "F1":    round(sub["f1"].mean(),4),
            "Recall":round(sub["recall"].mean(),4),
            "FPR":   round(sub["fpr"].mean(),4),
            "Prec":  round(sub["precision"].mean(),4),
            "Spec":  round(sub["specificity"].mean(),4),
            "AUROC": round(sub["auroc"].mean(),4),
            "W_Rec": round(sub["recall"].min(),4),
            "W_FPR": round(sub["fpr"].max(),4),
        }
    return rows

subsets = {
    "Brightness (7)":     df[df["variation_type"]=="brightness"],
    "Contrast (7)":       df[df["variation_type"]=="contrast"],
    "B+C (14)":           df[df["variation_type"].isin(["brightness","contrast"])],
    "Rotation-crop (11)": df[df["variation_type"]=="rotation"],
    "All (25)":           df,
}

print("=== AGGREGATED METRICS (macro-average over conditions) ===")
for sname, sdf in subsets.items():
    r = agg(sdf)
    print(f"\n{sname}:")
    print(f"  {'Method':<22} {'F1':>6} {'Recall':>7} {'FPR':>6} {'Prec':>6} {'Spec':>6} {'AUROC':>7} {'W-Rec':>7} {'W-FPR':>7}")
    print(f"  {'-'*72}")
    for m in METHODS:
        v = r[m]
        print(f"  {m:<22} {v['F1']:>6.4f} {v['Recall']:>7.4f} {v['FPR']:>6.4f} "
              f"{v['Prec']:>6.4f} {v['Spec']:>6.4f} {v['AUROC']:>7.4f} "
              f"{v['W_Rec']:>7.4f} {v['W_FPR']:>7.4f}")

print()
print("=== BOOTSTRAP CIs (Analysis A — rotation only, from audit) ===")
print(ci_a[ci_a["analysis"]=="A_camera"][["method","percentile","threshold","ci_lo_2pct5","ci_hi_97pct5","ci_width"]].to_string(index=False))

print()
print("=== BOOTSTRAP CIs (Analysis B-exact — all 25, from audit) ===")
print(ci_b[["method","percentile","threshold","ci_lo_2pct5","ci_hi_97pct5","ci_width"]].to_string(index=False))

print()
print("=== PER-DEFECT RECALL (mean across all 25 conditions) ===")
pd_agg = pdr.groupby(["method","defect_type"])["recall"].mean().round(4).reset_index()
pd_piv = pd_agg.pivot(index="defect_type", columns="method", values="recall")
print(pd_piv.to_string())

print()
print("=== BOOTSTRAP-COMBINED THRESHOLD VALUES ===")
for vtype, col in [("brightness","brightness"), ("contrast","contrast"), ("rotation","rotation")]:
    sub = df[(df["variation_type"]==vtype) & (df["method"]=="bootstrap_combined")][
        ["condition","threshold","local_P90","combined_P90"]].drop_duplicates().sort_values("condition")
    print(f"\n{vtype}:")
    print(sub.to_string(index=False))
