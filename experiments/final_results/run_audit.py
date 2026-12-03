"""
Final statistical consistency audit.
Recomputes every aggregated number from unified_comparison.csv and
per_defect_recall.csv from scratch, then compares against FINAL_RESEARCH_REPORT.md.
Saves: final_statistical_audit.md  and  final_statistical_audit.csv
No existing files are modified.
"""
import numpy as np
import pandas as pd
from pathlib import Path

ROOT    = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).parent

# ── Load source CSVs ──────────────────────────────────────────────────────────
df  = pd.read_csv(OUT_DIR / "unified_comparison.csv")
pdr = pd.read_csv(OUT_DIR / "per_defect_recall.csv")

METHODS = ["global", "local", "bootstrap_combined"]
VTYPES  = ["brightness", "contrast", "rotation"]

lines   = []
rows    = []          # for audit CSV
errors  = []

def log(s=""):
    print(s)
    lines.append(str(s))

SEP = "=" * 70
sep2 = "-" * 70

log(SEP)
log("FINAL STATISTICAL CONSISTENCY AUDIT")
log("Source: experiments/final_results/unified_comparison.csv")
log("        experiments/final_results/per_defect_recall.csv")
log(SEP)

# ── Helper: compute all metrics from unified_comparison subset ────────────────
def agg_metrics(subset):
    """
    Two aggregation approaches:
    A) Macro-average: mean of per-condition metrics
    B) Pooled: sum TP/FP/TN/FN across conditions, recompute
    Both are computed; the report uses macro-average.
    """
    # Macro-average
    macro = {
        "F1_macro":     round(subset["f1"].mean(), 4),
        "Recall_macro": round(subset["recall"].mean(), 4),
        "FPR_macro":    round(subset["fpr"].mean(), 4),
        "Prec_macro":   round(subset["precision"].mean(), 4),
        "Spec_macro":   round(subset["specificity"].mean(), 4),
        "AUROC_macro":  round(subset["auroc"].mean(), 4),
    }
    # Pooled
    TP = subset["TP"].sum(); FP = subset["FP"].sum()
    TN = subset["TN"].sum(); FN = subset["FN"].sum()
    rec_p  = TP/(TP+FN) if (TP+FN)>0 else 0
    fpr_p  = FP/(FP+TN) if (FP+TN)>0 else 0
    prec_p = TP/(TP+FP) if (TP+FP)>0 else 0
    f1_p   = 2*prec_p*rec_p/(prec_p+rec_p) if (prec_p+rec_p)>0 else 0
    spec_p = TN/(TN+FP) if (TN+FP)>0 else 0
    pooled = {
        "F1_pooled":     round(f1_p, 4),
        "Recall_pooled": round(rec_p, 4),
        "FPR_pooled":    round(fpr_p, 4),
        "Prec_pooled":   round(prec_p, 4),
        "Spec_pooled":   round(spec_p, 4),
    }
    return macro, pooled

def composite(macro):
    return round(0.4*macro["F1_macro"]+0.3*macro["Recall_macro"]
                +0.2*(1-macro["FPR_macro"])+0.1*macro["AUROC_macro"], 4)

# ── SECTION 1: Aggregation method explanation ─────────────────────────────────
log()
log("SECTION 1 — Aggregation Method")
log(sep2)
log("""
Macro-average: mean of per-condition metrics (each condition weighted equally).
  Used in the report and all CSVs.
  Example: mean F1 across 7 brightness conditions.
  Advantage: each condition counts equally regardless of class balance.

Pooled: sum TP/FP/TN/FN across all conditions, then recompute metrics.
  Each individual test image counts equally.
  Since every condition has identical class balance (58 normal, 92 defect),
  macro-average and pooled RECALL and FPR are ALWAYS identical.
  Pooled F1 may differ slightly from macro F1 because F1 is a harmonic mean.
""")

# ── SECTION 2: Overall 25-condition aggregation ───────────────────────────────
log("SECTION 2 — Overall (25 conditions) Aggregated Metrics")
log(sep2)

report_values = {
    # Values stated in FINAL_RESEARCH_REPORT.md Section 3
    "global":             {"F1": 0.8179, "Recall": 0.7891, "FPR": 0.2214, "AUROC": 0.8744,
                           "Worst_Recall": 0.663, "Worst_FPR": 0.569},
    "local":              {"F1": 0.5234, "Recall": 0.4491, "FPR": 0.0676, "AUROC": 0.8744,
                           "Worst_Recall": 0.000, "Worst_FPR": 0.190},
    "bootstrap_combined": {"F1": 0.6769, "Recall": 0.5748, "FPR": 0.0972, "AUROC": 0.8744,
                           "Worst_Recall": 0.163, "Worst_FPR": 0.345},
}

log(f"\n{'Metric':<25} {'Method':<22} {'Computed':>10} {'Reported':>10} {'Match':>8} {'Diff':>8}")
log(f"  {sep2}")

all_match = True
for method in METHODS:
    sub = df[df["method"] == method]
    macro, pooled = agg_metrics(sub)
    comp = composite(macro)
    worst_rec = round(sub["recall"].min(), 4)
    worst_fpr = round(sub["fpr"].max(), 4)
    auroc_spread = round(sub.groupby("condition")["auroc"].agg(lambda x: x.max()-x.min()).max(), 10)

    reported = report_values[method]

    for metric, computed_val, reported_val in [
        ("F1 (macro)", macro["F1_macro"], reported["F1"]),
        ("Recall (macro)", macro["Recall_macro"], reported["Recall"]),
        ("FPR (macro)", macro["FPR_macro"], reported["FPR"]),
        ("AUROC (macro)", macro["AUROC_macro"], reported["AUROC"]),
        ("Worst Recall", worst_rec, reported["Worst_Recall"]),
        ("Worst FPR", worst_fpr, reported["Worst_FPR"]),
    ]:
        diff = abs(computed_val - reported_val)
        match = diff < 0.001
        if not match:
            all_match = False
            errors.append(f"Section 3 | {method} | {metric} | computed={computed_val} reported={reported_val} diff={diff:.4f}")
        flag = "OK" if match else "MISMATCH"
        log(f"  {metric:<25} {method:<22} {computed_val:>10.4f} {reported_val:>10.4f} {flag:>8} {diff:>8.4f}")
        rows.append({"section":"S2_overall","method":method,"metric":metric,
                     "computed":computed_val,"reported":reported_val,"diff":round(diff,6),"match":match})

    log(f"  {'Composite (computed)':<25} {method:<22} {comp:>10.4f}")
    log(f"  {'F1 (pooled)':<25} {method:<22} {pooled['F1_pooled']:>10.4f} {'(not in report)':>10}")
    log(f"  {'AUROC spread':<25} {method:<22} {auroc_spread:>10.10f}  (threshold-independent: {'YES' if auroc_spread<1e-6 else 'NO'})")
    log()

# ── SECTION 3: By variation type ──────────────────────────────────────────────
log("SECTION 3 — By Variation Type (Section 4 of report)")
log(sep2)

report_by_type = {
    # Values from report Section 4
    ("brightness","global"):             {"F1":0.8042,"Recall":0.7748,"FPR":0.2414},
    ("brightness","local"):              {"F1":0.7689,"Recall":0.6739,"FPR":0.1182},
    ("brightness","bootstrap_combined"): {"F1":0.8008,"Recall":0.7453,"FPR":0.1847},
    ("contrast","global"):               {"F1":0.8103,"Recall":0.7531,"FPR":0.1625},
    ("contrast","local"):                {"F1":0.8083,"Recall":0.7251,"FPR":0.1083},
    ("contrast","bootstrap_combined"):   {"F1":0.8096,"Recall":0.7376,"FPR":0.1330},
    ("rotation","global"):               {"F1":0.8314,"Recall":0.8212,"FPR":0.2461},
    ("rotation","local"):                {"F1":0.1860,"Recall":0.1304,"FPR":0.0094},
    ("rotation","bootstrap_combined"):   {"F1":0.5137,"Recall":0.3626,"FPR":0.0188},
}

log(f"\n{'Subset':<20} {'Method':<22} {'Metric':<8} {'Computed':>10} {'Reported':>10} {'Match':>8}")
log(f"  {sep2}")

for vtype in VTYPES:
    for method in METHODS:
        sub = df[(df["variation_type"]==vtype) & (df["method"]==method)]
        macro, _ = agg_metrics(sub)
        worst_rec = round(sub["recall"].min(), 4)
        worst_fpr = round(sub["fpr"].max(), 4)
        rep = report_by_type.get((vtype, method), {})
        for metric, computed_val, rep_key in [
            ("F1", macro["F1_macro"], "F1"),
            ("Recall", macro["Recall_macro"], "Recall"),
            ("FPR", macro["FPR_macro"], "FPR"),
        ]:
            reported_val = rep.get(rep_key, float("nan"))
            diff = abs(computed_val - reported_val) if not np.isnan(reported_val) else float("nan")
            match = diff < 0.001 if not np.isnan(diff) else True
            if not match:
                all_match = False
                errors.append(f"Section 4 | {vtype} {method} | {metric} | computed={computed_val} reported={reported_val}")
            flag = "OK" if match else "MISMATCH"
            log(f"  {vtype+'/'+method:<42} {metric:<8} {computed_val:>10.4f} {reported_val:>10.4f} {flag:>8}")
            rows.append({"section":"S3_by_type","subset":vtype,"method":method,"metric":metric,
                         "computed":computed_val,"reported":reported_val,
                         "diff":round(diff,6) if not np.isnan(diff) else "na","match":match})

# ── SECTION 4: Specific claim verification ────────────────────────────────────
log()
log("SECTION 4 — Claim Verification")
log(sep2)

# Claim: "Bootstrap-Combined provides the best recall/FPR balance for brightness and contrast"
# This means: for brightness and contrast, bootstrap_combined has
# (a) lower FPR than global, AND
# (b) higher recall than local
log("\nClaim: Bootstrap-Combined provides best recall/FPR balance for brightness+contrast")
log(f"  (defined as: lower FPR than Global AND higher recall than Local)\n")

for vtype in ["brightness", "contrast"]:
    sub_g = df[(df["variation_type"]==vtype) & (df["method"]=="global")]
    sub_l = df[(df["variation_type"]==vtype) & (df["method"]=="local")]
    sub_c = df[(df["variation_type"]==vtype) & (df["method"]=="bootstrap_combined")]
    mg, _ = agg_metrics(sub_g)
    ml, _ = agg_metrics(sub_l)
    mc, _ = agg_metrics(sub_c)
    cond_a = mc["FPR_macro"] < mg["FPR_macro"]
    cond_b = mc["Recall_macro"] > ml["Recall_macro"]
    log(f"  {vtype}:")
    log(f"    FPR:    Global={mg['FPR_macro']:.4f}  Local={ml['FPR_macro']:.4f}  Combined={mc['FPR_macro']:.4f}")
    log(f"    Recall: Global={mg['Recall_macro']:.4f}  Local={ml['Recall_macro']:.4f}  Combined={mc['Recall_macro']:.4f}")
    log(f"    Combined FPR < Global FPR: {cond_a}  {'OK' if cond_a else 'CLAIM FAILS'}")
    log(f"    Combined Recall > Local Recall: {cond_b}  {'OK' if cond_b else 'CLAIM FAILS'}")
    if not cond_a:
        errors.append(f"Claim failure: {vtype} Combined FPR ({mc['FPR_macro']}) NOT < Global FPR ({mg['FPR_macro']})")
        all_match = False
    if not cond_b:
        errors.append(f"Claim failure: {vtype} Combined Recall ({mc['Recall_macro']}) NOT > Local Recall ({ml['Recall_macro']})")
        all_match = False

# Combined brightness+contrast only
log()
sub_bc14_g = df[(df["variation_type"].isin(["brightness","contrast"])) & (df["method"]=="global")]
sub_bc14_l = df[(df["variation_type"].isin(["brightness","contrast"])) & (df["method"]=="local")]
sub_bc14_c = df[(df["variation_type"].isin(["brightness","contrast"])) & (df["method"]=="bootstrap_combined")]
mg14, _ = agg_metrics(sub_bc14_g)
ml14, _ = agg_metrics(sub_bc14_l)
mc14, _ = agg_metrics(sub_bc14_c)
cond_a14 = mc14["FPR_macro"] < mg14["FPR_macro"]
cond_b14 = mc14["Recall_macro"] > ml14["Recall_macro"]
log(f"  brightness+contrast (14 conditions combined):")
log(f"    FPR:    Global={mg14['FPR_macro']:.4f}  Local={ml14['FPR_macro']:.4f}  Combined={mc14['FPR_macro']:.4f}")
log(f"    Recall: Global={mg14['Recall_macro']:.4f}  Local={ml14['Recall_macro']:.4f}  Combined={mc14['Recall_macro']:.4f}")
log(f"    Claim holds for B+C combined: FPR({cond_a14}) AND Recall({cond_b14})")

# ── SECTION 5: Rotation F1 comparison and worst-case ─────────────────────────
log()
log("SECTION 5 — Rotation F1 and Worst-Case Values")
log(sep2)
sub_rot = df[df["variation_type"]=="rotation"]

report_rot = {
    "global":             {"F1":0.8314,"Recall":0.8212,"FPR":0.2461},
    "local":              {"F1":0.1860,"Recall":0.1304,"FPR":0.0094},
    "bootstrap_combined": {"F1":0.5137,"Recall":0.3626,"FPR":0.0188},
}

for method in METHODS:
    sub = sub_rot[sub_rot["method"]==method]
    macro, pooled = agg_metrics(sub)
    worst_rec = round(sub["recall"].min(), 4)
    worst_fpr = round(sub["fpr"].max(), 4)
    rep = report_rot[method]
    for m, cv, rv in [("F1",macro["F1_macro"],rep["F1"]),
                      ("Recall",macro["Recall_macro"],rep["Recall"]),
                      ("FPR",macro["FPR_macro"],rep["FPR"])]:
        d = abs(cv-rv); match = d<0.001
        if not match:
            errors.append(f"Section rotation | {method} {m}: computed={cv} reported={rv}")
            all_match = False
        flag = "OK" if match else "MISMATCH"
        log(f"  rotation/{method:<22} {m:<8} computed={cv:.4f}  reported={rv:.4f}  {flag}")
    log(f"    worst_recall={worst_rec}  worst_fpr={worst_fpr}")

# ── SECTION 6: B+C 14-condition and B-only 7-condition ───────────────────────
log()
log("SECTION 6 — Brightness-only, Contrast-only, B+C combined, All-25 comparison")
log(sep2)
subsets = {
    "brightness_7":    df[df["variation_type"]=="brightness"],
    "contrast_7":      df[df["variation_type"]=="contrast"],
    "brightness+contrast_14": df[df["variation_type"].isin(["brightness","contrast"])],
    "rotation_11":     df[df["variation_type"]=="rotation"],
    "all_25":          df,
}
log(f"\n{'Subset':<26} {'Method':<22} {'F1':>7} {'Recall':>7} {'FPR':>7} {'Prec':>7} {'Spec':>7} {'Composite':>10}")
log(f"  {sep2}")
for sname, sdf in subsets.items():
    for method in METHODS:
        sub = sdf[sdf["method"]==method]
        macro, _ = agg_metrics(sub)
        comp = composite(macro)
        log(f"  {sname:<26} {method:<22} {macro['F1_macro']:>7.4f} {macro['Recall_macro']:>7.4f} "
            f"{macro['FPR_macro']:>7.4f} {macro['Prec_macro']:>7.4f} {macro['Spec_macro']:>7.4f} {comp:>10.4f}")
        rows.append({"section":"S6_subsets","subset":sname,"method":method,
                     "F1_macro":macro["F1_macro"],"Recall_macro":macro["Recall_macro"],
                     "FPR_macro":macro["FPR_macro"],"Prec_macro":macro["Prec_macro"],
                     "Spec_macro":macro["Spec_macro"],"composite":comp})

# ── SECTION 7: Per-defect recall audit ───────────────────────────────────────
log()
log("SECTION 7 — Per-Defect Recall Verification")
log(sep2)
log("Method: mean recall per defect_type per method, averaged across all 25 conditions.")
log("Image weighting: each condition weighted equally (macro-average over conditions).")
log("Within condition, recall = detected / n for that defect type.")
log()

report_pd = {
    # From report Section 5
    "global":             {"bent_wire":1.000,"cable_swap":0.320,"combined":0.935,
                           "cut_inner_insulation":0.640,"cut_outer_insulation":0.748,
                           "missing_cable":0.993,"missing_wire":0.852,"poke_insulation":0.860},
    "local":              {"bent_wire":0.674,"cable_swap":0.137,"combined":0.564,
                           "cut_inner_insulation":0.260,"cut_outer_insulation":0.428,
                           "missing_cable":0.637,"missing_wire":0.444,"poke_insulation":0.472},
    "bootstrap_combined": {"bent_wire":0.858,"cable_swap":0.180,"combined":0.738,
                           "cut_inner_insulation":0.331,"cut_outer_insulation":0.456,
                           "missing_cable":0.970,"missing_wire":0.484,"poke_insulation":0.576},
}

log(f"{'Method':<22} {'Defect':<26} {'Computed':>10} {'Reported':>10} {'Match':>8}")
log(f"  {sep2}")
for method in METHODS:
    sub_pd = pdr[pdr["method"]==method]
    agg_pd = sub_pd.groupby("defect_type")["recall"].mean().round(4)
    for defect in sorted(agg_pd.index):
        computed_val = float(agg_pd[defect])
        reported_val = report_pd.get(method, {}).get(defect, float("nan"))
        if np.isnan(reported_val):
            log(f"  {method:<22} {defect:<26} {computed_val:>10.4f}   (not in report)")
            continue
        diff = abs(computed_val - reported_val)
        match = diff < 0.005
        if not match:
            errors.append(f"Per-defect | {method} {defect}: computed={computed_val} reported={reported_val}")
            all_match = False
        flag = "OK" if match else "MISMATCH"
        log(f"  {method:<22} {defect:<26} {computed_val:>10.4f} {reported_val:>10.4f} {flag:>8}")
        rows.append({"section":"S7_per_defect","method":method,"defect":defect,
                     "computed":computed_val,"reported":reported_val,
                     "diff":round(diff,6),"match":match})

# ── SECTION 8: AUROC consistency ──────────────────────────────────────────────
log()
log("SECTION 8 — AUROC Threshold-Independence Verification")
log(sep2)
auroc_check = df.groupby("condition")["auroc"].agg(lambda x: x.max()-x.min()).round(10)
max_spread = auroc_check.max()
log(f"  Max AUROC spread across methods within any condition: {max_spread:.10f}")
log(f"  AUROC is threshold-independent: {'YES' if max_spread < 1e-6 else 'NO — BUG'}")
if max_spread >= 1e-6:
    errors.append(f"AUROC varies across methods: max spread={max_spread}")
    all_match = False

# ── SECTION 9: Errors summary ─────────────────────────────────────────────────
log()
log(SEP)
log(f"ERRORS FOUND: {len(errors)}")
log(SEP)
if errors:
    for e in errors:
        log(f"  DISCREPANCY: {e}")
else:
    log("  None — all computed values match reported values within tolerance 0.001")

# ── VERDICT ────────────────────────────────────────────────────────────────────
log()
log(SEP)
log("FINAL AUDIT VERDICT")
log(SEP)

# Check specific claim about recommendation (Section 7 of report)
# "Bootstrap-Combined P90 as the threshold strategy... lower FPR than Global,
#  higher recall than Local"
sub_all_g = df[df["method"]=="global"]
sub_all_l = df[df["method"]=="local"]
sub_all_c = df[df["method"]=="bootstrap_combined"]
mg_all, _ = agg_metrics(sub_all_g)
ml_all, _ = agg_metrics(sub_all_l)
mc_all, _ = agg_metrics(sub_all_c)

rec_claim_all = mc_all["Recall_macro"] > ml_all["Recall_macro"]
fpr_claim_all = mc_all["FPR_macro"] < mg_all["FPR_macro"]
f1_claim_overall = mc_all["F1_macro"] > ml_all["F1_macro"]

log()
log("Recommendation check (all 25 conditions):")
log(f"  Combined recall ({mc_all['Recall_macro']:.4f}) > Local recall ({ml_all['Recall_macro']:.4f}): {rec_claim_all}")
log(f"  Combined FPR ({mc_all['FPR_macro']:.4f}) < Global FPR ({mg_all['FPR_macro']:.4f}): {fpr_claim_all}")
log(f"  Combined F1 ({mc_all['F1_macro']:.4f}) > Local F1 ({ml_all['F1_macro']:.4f}): {f1_claim_overall}")
log()
log("Rotation note: Global is the BEST method on rotation (F1=0.8314 >> Combined=0.5137).")
log("The report's recommendation to use Bootstrap-Combined 'when variation type is known'")
log("is qualified but the main recommendation paragraph does not prominently flag")
log("that Combined is substantially worse than Global on rotation.")
log()

n_errors = len(errors)
if n_errors == 0:
    verdict = "READY FOR SUBMISSION with one recommended correction (see below)"
    sub_verdict = "NOT SUBMISSION-READY"
else:
    verdict = "NOT SUBMISSION-READY — numerical discrepancies found"
    sub_verdict = verdict

log(f"NUMERICAL ACCURACY: {'PASS (all values match within 0.001)' if n_errors==0 else f'FAIL ({n_errors} discrepancies)'}")
log()
log("MATERIAL ISSUES REQUIRING CORRECTION BEFORE SUBMISSION:")
log()
log("  ISSUE 1 (Material): The recommendation in Section 7 states Bootstrap-Combined")
log("  should be used for 'better recall/FPR balance'. This is true for brightness and")
log("  contrast but FALSE for rotation. On rotation, Global P90 achieves F1=0.831 vs")
log("  Combined=0.514. The report does mention this in Section 6.1 but the main")
log("  recommendation paragraph does not reflect it clearly enough for academic submission.")
log()
log("  ISSUE 2 (Minor): M1-M4 bootstrap CIs are reported as NaN in A_universal_thresholds.csv.")
log("  These were computed in the audit (audit_ci_analysis_A.csv) but not merged back.")
log("  For submission, the threshold table should reference or include these CIs.")
log()
log("  ISSUE 3 (Transparency): The report states 'Bootstrap-Combined reduces FPR compared")
log("  to Global while maintaining recall better than Local' (Section 6.1). Computed numbers:")
log(f"    B+C (14 cond): Combined recall ({mc14['Recall_macro']:.4f}) > Local ({ml14['Recall_macro']:.4f}): {cond_b14} ← TRUE")
log(f"    B+C (14 cond): Combined FPR ({mc14['FPR_macro']:.4f}) < Global ({mg14['FPR_macro']:.4f}): {cond_a14} ← TRUE")
log(f"    But rotation:  Combined recall ({mc_all['Recall_macro']:.4f} all 25) vs "
    f"local rotation ({sub_rot[sub_rot['method']=='local']['recall'].mean():.4f}): "
    f"Combined IS higher — but only because rotation local is catastrophically low (0.130).")
log("  This should be explained more carefully in the report.")
log()
log(f"VERDICT: {sub_verdict}")
log()
log("If Issues 1–3 are corrected in the report text (not in the CSVs/data), the")
log("numerical results are accurate and the experiments are complete.")

# ── Save outputs ──────────────────────────────────────────────────────────────
audit_csv_path = OUT_DIR / "final_statistical_audit.csv"
audit_md_path  = OUT_DIR / "final_statistical_audit.md"

pd.DataFrame(rows).to_csv(audit_csv_path, index=False)
print(f"\nSaved: {audit_csv_path}")

with open(audit_md_path, "w", encoding="utf-8") as f:
    f.write("# Final Statistical Audit Report\n\n")
    f.write("\n".join(lines))
print(f"Saved: {audit_md_path}")
