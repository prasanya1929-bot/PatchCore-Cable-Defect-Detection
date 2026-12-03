"""Verify every numerical table in FINAL_RESEARCH_REPORT_CORRECTED.md against CSVs."""
import pandas as pd, numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT  = Path(__file__).parent

df  = pd.read_csv(OUT / "unified_comparison.csv")
pdr = pd.read_csv(OUT / "per_defect_recall.csv")
ci_a = pd.read_csv(ROOT / "experiments/threshold_audit/results/audit_ci_analysis_A.csv")
ci_b = pd.read_csv(ROOT / "experiments/threshold_audit/results/audit_ci_analysis_B_exact.csv")

METHODS = ["global","local","bootstrap_combined"]
errors = []

def check(label, computed, expected, tol=0.0005):
    diff = abs(computed - expected)
    ok   = diff <= tol
    if not ok:
        errors.append(f"FAIL {label}: computed={computed:.4f} expected={expected:.4f} diff={diff:.4f}")
    return ok

def agg(sdf, method):
    sub = sdf[sdf["method"]==method]
    return {
        "F1":    round(sub["f1"].mean(),4),
        "Recall":round(sub["recall"].mean(),4),
        "FPR":   round(sub["fpr"].mean(),4),
        "Prec":  round(sub["precision"].mean(),4),
        "Spec":  round(sub["specificity"].mean(),4),
        "AUROC": round(sub["auroc"].mean(),4),
        "W_Rec": round(sub["recall"].min(),4),
        "W_FPR": round(sub["fpr"].max(),4),
    }

subsets = {
    "brightness": df[df["variation_type"]=="brightness"],
    "contrast":   df[df["variation_type"]=="contrast"],
    "b+c":        df[df["variation_type"].isin(["brightness","contrast"])],
    "rotation":   df[df["variation_type"]=="rotation"],
    "all25":      df,
}

# Tables from the report — Section 4
tables = {
    # (subset, method): {metric: value_in_report}
    ("brightness","global"):             {"F1":0.8042,"Recall":0.7748,"FPR":0.2414,"Prec":0.8496,"Spec":0.7586,"AUROC":0.8615,"W_Rec":0.7065,"W_FPR":0.5690},
    ("brightness","local"):              {"F1":0.7689,"Recall":0.6739,"FPR":0.1182,"Prec":0.9000,"Spec":0.8818,"AUROC":0.8615,"W_Rec":0.5435,"W_FPR":0.1897},
    ("brightness","bootstrap_combined"): {"F1":0.8008,"Recall":0.7453,"FPR":0.1847,"Prec":0.8698,"Spec":0.8153,"AUROC":0.8615,"W_Rec":0.7065,"W_FPR":0.3448},
    ("contrast","global"):               {"F1":0.8103,"Recall":0.7531,"FPR":0.1625,"Prec":0.8865,"Spec":0.8375,"AUROC":0.8833,"W_Rec":0.6630,"W_FPR":0.3276},
    ("contrast","local"):                {"F1":0.8083,"Recall":0.7251,"FPR":0.1083,"Prec":0.9142,"Spec":0.8917,"AUROC":0.8833,"W_Rec":0.6739,"W_FPR":0.1379},
    ("contrast","bootstrap_combined"):   {"F1":0.8096,"Recall":0.7376,"FPR":0.1330,"Prec":0.8989,"Spec":0.8670,"AUROC":0.8833,"W_Rec":0.6957,"W_FPR":0.1897},
    ("b+c","global"):                    {"F1":0.8073,"Recall":0.7640,"FPR":0.2020,"Prec":0.8681,"Spec":0.7980,"AUROC":0.8724,"W_Rec":0.6630,"W_FPR":0.5690},
    ("b+c","local"):                     {"F1":0.7886,"Recall":0.6995,"FPR":0.1133,"Prec":0.9071,"Spec":0.8867,"AUROC":0.8724,"W_Rec":0.5435,"W_FPR":0.1897},
    ("b+c","bootstrap_combined"):        {"F1":0.8052,"Recall":0.7415,"FPR":0.1589,"Prec":0.8844,"Spec":0.8411,"AUROC":0.8724,"W_Rec":0.6957,"W_FPR":0.3448},
    ("rotation","global"):               {"F1":0.8314,"Recall":0.8212,"FPR":0.2461,"Prec":0.8465,"Spec":0.7539,"AUROC":0.8769,"W_Rec":0.7391,"W_FPR":0.4483},
    ("rotation","local"):                {"F1":0.1860,"Recall":0.1304,"FPR":0.0094,"Prec":0.9017,"Spec":0.9906,"AUROC":0.8769,"W_Rec":0.0000,"W_FPR":0.1034},
    ("rotation","bootstrap_combined"):   {"F1":0.5137,"Recall":0.3626,"FPR":0.0188,"Prec":0.9789,"Spec":0.9812,"AUROC":0.8769,"W_Rec":0.1630,"W_FPR":0.1034},
    ("all25","global"):                  {"F1":0.8179,"Recall":0.7891,"FPR":0.2214,"Prec":0.8586,"Spec":0.7786,"AUROC":0.8744,"W_Rec":0.6630,"W_FPR":0.5690},
    ("all25","local"):                   {"F1":0.5234,"Recall":0.4491,"FPR":0.0676,"Prec":0.9047,"Spec":0.9324,"AUROC":0.8744,"W_Rec":0.0000,"W_FPR":0.1897},
    ("all25","bootstrap_combined"):      {"F1":0.6769,"Recall":0.5748,"FPR":0.0972,"Prec":0.9260,"Spec":0.9028,"AUROC":0.8744,"W_Rec":0.1630,"W_FPR":0.3448},
}

passed = 0; total_checks = 0
for (sname, method), expected in tables.items():
    computed = agg(subsets[sname], method)
    for metric, exp_val in expected.items():
        total_checks += 1
        ok = check(f"Table4_{sname}/{method}/{metric}", computed[metric], exp_val)
        if ok: passed += 1

print(f"Section 4 tables: {passed}/{total_checks} values match within 0.0005")

# Section 5: per-defect recall
report_pd = {
    "global":{"bent_wire":1.000,"cable_swap":0.320,"combined":0.935,"cut_inner_insulation":0.640,
              "cut_outer_insulation":0.748,"missing_cable":0.993,"missing_wire":0.852,"poke_insulation":0.860},
    "local": {"bent_wire":0.674,"cable_swap":0.137,"combined":0.564,"cut_inner_insulation":0.260,
              "cut_outer_insulation":0.428,"missing_cable":0.637,"missing_wire":0.444,"poke_insulation":0.472},
    "bootstrap_combined":{"bent_wire":0.858,"cable_swap":0.180,"combined":0.738,"cut_inner_insulation":0.331,
              "cut_outer_insulation":0.456,"missing_cable":0.970,"missing_wire":0.484,"poke_insulation":0.576},
}
pd_agg = pdr.groupby(["method","defect_type"])["recall"].mean().round(4)
pd_total = 0; pd_pass = 0
for m, defects in report_pd.items():
    for d, rv in defects.items():
        cv = float(pd_agg.loc[(m, d)])
        pd_total += 1
        ok = check(f"Table5_{m}/{d}", cv, rv, tol=0.005)
        if ok: pd_pass += 1
print(f"Section 5 per-defect: {pd_pass}/{pd_total} values match within 0.005")

# Section 6: Bootstrap CIs
ci_checks = [
    # Analysis A
    ("A","2_ArithMean","P90",52.4507,51.9006,53.0477,1.1471),
    ("A","3_Median","P90",52.2494,51.5638,53.0725,1.5087),
    ("A","4_Minimax","P90",54.2393,52.9558,54.2393,1.2835),
    ("A","5_PooledConformal","P90",53.5963,52.6333,54.3470,1.7137),
    # Analysis B-exact
    ("B","2_ArithMean","P90",52.2998,51.7834,52.8577,1.0743),
    ("B","3_Median","P90",52.0512,51.2441,52.9587,1.7146),
    ("B","5_PooledConformal","P90",53.5918,52.6038,54.9878,2.3840),
    ("B","6_CrossCondWeighted","P90",53.6892,52.7173,54.4610,1.7437),
]
ci_pass = 0; ci_total = 0
for analysis, method, pct, thresh, lo, hi, width in ci_checks:
    src = ci_a if analysis=="A" else ci_b
    row = src[(src["method"]==method) & (src["percentile"]==pct)]
    if len(row)==0:
        errors.append(f"CI row missing: {analysis}/{method}/{pct}")
        continue
    r = row.iloc[0]
    for label, rv, cv in [
        (f"CI_thresh", thresh, float(r["threshold"])),
        (f"CI_lo", lo, float(r["ci_lo_2pct5"])),
        (f"CI_hi", hi, float(r["ci_hi_97pct5"])),
        (f"CI_width", width, float(r["ci_width"])),
    ]:
        ci_total += 1
        ok = check(f"Table6_{analysis}/{method}/{label}", cv, rv, tol=0.001)
        if ok: ci_pass += 1
print(f"Section 6 bootstrap CIs: {ci_pass}/{ci_total} values match within 0.001")

# AUROC check
auroc_spread = df.groupby("condition")["auroc"].agg(lambda x: x.max()-x.min()).max()
print(f"AUROC threshold-independence: max spread={auroc_spread:.10f} ({'PASS' if auroc_spread < 1e-6 else 'FAIL'})")

# Summary
print()
grand_total = total_checks + pd_total + ci_total
grand_pass  = passed + pd_pass + ci_pass
print(f"TOTAL: {grand_pass}/{grand_total} checks passed")
if errors:
    print(f"\nFAILURES ({len(errors)}):")
    for e in errors:
        print(f"  {e}")
else:
    print("ALL CHECKS PASSED — corrected report is numerically consistent.")
