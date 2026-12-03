import pandas as pd, numpy as np
from pathlib import Path

RES = Path(__file__).parent / "results"

summary    = pd.read_csv(RES / "border_crop_summary.csv")
per_defect = pd.read_csv(RES / "border_crop_per_defect.csv")
thresholds = pd.read_csv(RES / "border_crop_thresholds.csv")
cal_scores = pd.read_csv(RES / "border_crop_cal_scores.csv")

SEP  = "=" * 76
sep2 = "-" * 76

ANGLES = sorted(summary["angle_deg"].unique().tolist())

# ── 1. Calibration scores: std comparison ──────────────────────────────────
print(SEP)
print("1. CALIBRATION SCORE DISTRIBUTION: no_crop vs crop")
print(SEP)
print(f"{'angle':>7}  {'no_crop mean':>13}  {'no_crop std':>12}  "
      f"{'crop mean':>11}  {'crop std':>10}")
print(sep2)
for ang in ANGLES:
    sub = cal_scores[cal_scores["angle_deg"]==ang]
    nm  = sub["score_no_crop"].mean(); ns = sub["score_no_crop"].std()
    cm  = sub["score_crop"].mean();   cs = sub["score_crop"].std()
    flag = "  *** std restored" if cs > 1.5 and ns < 0.5 else ""
    print(f"  {ang:+5d}°  {nm:>13.3f}  {ns:>12.3f}  {cm:>11.3f}  {cs:>10.3f}{flag}")

# ── 2. Local thresholds comparison ─────────────────────────────────────────
print()
print(SEP)
print("2. LOCAL THRESHOLDS — P90 / P99 (from calibration, frozen before test)")
print(SEP)
print(f"{'angle':>7}  {'no_crop P90':>12}  {'no_crop P99':>12}  "
      f"{'crop P90':>10}  {'crop P99':>10}")
print(sep2)
for ang in ANGLES:
    nc = thresholds[(thresholds["angle_deg"]==ang) & (thresholds["pipeline"]=="no_crop")].iloc[0]
    c  = thresholds[(thresholds["angle_deg"]==ang) & (thresholds["pipeline"]=="crop")].iloc[0]
    print(f"  {ang:+5d}°  {nc['local_P90']:>12.4f}  {nc['local_P99']:>12.4f}  "
          f"{c['local_P90']:>10.4f}  {c['local_P99']:>10.4f}")

# ── 3. AUROC comparison ────────────────────────────────────────────────────
print()
print(SEP)
print("3. AUROC — no_crop vs crop (local P90 threshold)")
print(SEP)
print(f"{'angle':>7}  {'no_crop AUROC':>14}  {'crop AUROC':>12}  "
      f"{'delta':>8}  {'verdict'}")
print(sep2)
auroc_nc_all = []
auroc_c_all  = []
for ang in ANGLES:
    nc = summary[(summary["angle_deg"]==ang) & (summary["pipeline"]=="no_crop") &
                 (summary["threshold_name"]=="local_P90")].iloc[0]
    c  = summary[(summary["angle_deg"]==ang) & (summary["pipeline"]=="crop") &
                 (summary["threshold_name"]=="local_P90")].iloc[0]
    delta = c["auroc"] - nc["auroc"]
    verdict = ("IMPROVED" if delta > 0.05 else
               ("slight" if delta > 0 else "WORSE"))
    auroc_nc_all.append(nc["auroc"]); auroc_c_all.append(c["auroc"])
    print(f"  {ang:+5d}°  {nc['auroc']:>14.4f}  {c['auroc']:>12.4f}  "
          f"{delta:>+8.4f}  {verdict}")
print(sep2)
print(f"  {'MEAN':>5}   {np.mean(auroc_nc_all):>14.4f}  {np.mean(auroc_c_all):>12.4f}  "
      f"{np.mean(auroc_c_all)-np.mean(auroc_nc_all):>+8.4f}")

# ── 4. Full metrics at local P90 ──────────────────────────────────────────
print()
print(SEP)
print("4. FULL METRICS — crop pipeline, local P90 threshold")
print(SEP)
print(f"{'angle':>7}  {'AUROC':>7}  {'Recall':>7}  {'FPR':>7}  "
      f"{'F1':>7}  {'Prec':>7}  {'sep':>8}")
print(sep2)
for ang in ANGLES:
    r = summary[(summary["angle_deg"]==ang) & (summary["pipeline"]=="crop") &
                (summary["threshold_name"]=="local_P90")].iloc[0]
    print(f"  {ang:+5d}°  {r['auroc']:>7.4f}  {r['recall']:>7.4f}  {r['fpr']:>7.4f}  "
          f"{r['f1']:>7.4f}  {r['precision']:>7.4f}  {r['separation']:>8.3f}")

# ── 5. Score separation comparison ───────────────────────────────────────
print()
print(SEP)
print("5. SCORE SEPARATION: (defect_mean - normal_mean)")
print(SEP)
print(f"{'angle':>7}  {'no_crop sep':>12}  {'crop sep':>10}  "
      f"{'norm nc':>8}  {'norm c':>8}  {'def nc':>8}  {'def c':>8}")
print(sep2)
for ang in ANGLES:
    nc = summary[(summary["angle_deg"]==ang) & (summary["pipeline"]=="no_crop") &
                 (summary["threshold_name"]=="local_P90")].iloc[0]
    c  = summary[(summary["angle_deg"]==ang) & (summary["pipeline"]=="crop") &
                 (summary["threshold_name"]=="local_P90")].iloc[0]
    print(f"  {ang:+5d}°  {nc['separation']:>12.3f}  {c['separation']:>10.3f}  "
          f"{nc['norm_mean']:>8.3f}  {c['norm_mean']:>8.3f}  "
          f"{nc['def_mean']:>8.3f}  {c['def_mean']:>8.3f}")

# ── 6. 0° regression check ───────────────────────────────────────────────
print()
print(SEP)
print("6. 0° REGRESSION CHECK (crop must not hurt unrotated performance)")
print(SEP)
for pname in ["no_crop","crop"]:
    for tname in ["global_P90","global_P99","local_P90"]:
        r = summary[(summary["angle_deg"]==0) & (summary["pipeline"]==pname) &
                    (summary["threshold_name"]==tname)].iloc[0]
        print(f"  pipeline={pname:<8}  thresh={tname:<12}  "
              f"AUROC={r['auroc']:.4f}  Recall={r['recall']:.4f}  "
              f"FPR={r['fpr']:.4f}  F1={r['f1']:.4f}")

# ── 7. Per-defect recall at crop local P90 ───────────────────────────────
print()
print(SEP)
print("7. PER-DEFECT RECALL — crop pipeline, local P90 (mean across all angles)")
print(SEP)
c_pd = per_defect[per_defect["pipeline"]=="crop"]
agg  = c_pd.groupby("defect_type")["recall"].agg(["mean","min","max"]).round(4)
print(agg.to_string())

# ── 8. Worst-case summary ─────────────────────────────────────────────────
print()
print(SEP)
print("8. WORST-CASE PERFORMANCE (across all angles)")
print(SEP)
for pipe in ["no_crop","crop"]:
    sub = summary[(summary["pipeline"]==pipe) & (summary["threshold_name"]=="local_P90")]
    print(f"  Pipeline: {pipe}")
    print(f"    Worst AUROC:   {sub['auroc'].min():.4f}  (angle {int(sub.loc[sub['auroc'].idxmin(),'angle_deg'])}°)")
    print(f"    Worst Recall:  {sub['recall'].min():.4f}  (angle {int(sub.loc[sub['recall'].idxmin(),'angle_deg'])}°)")
    print(f"    Worst FPR:     {sub['fpr'].max():.4f}  (angle {int(sub.loc[sub['fpr'].idxmax(),'angle_deg'])}°)")
    print(f"    Mean  AUROC:   {sub['auroc'].mean():.4f}")
    print(f"    Mean  F1:      {sub['f1'].mean():.4f}")
    print(f"    Angles AUROC>0.75: {sorted(sub[sub['auroc']>0.75]['angle_deg'].tolist())}")
    print(f"    Angles AUROC>0.70: {sorted(sub[sub['auroc']>0.70]['angle_deg'].tolist())}")
    print()
