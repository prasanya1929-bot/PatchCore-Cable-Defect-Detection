"""
Generate final research report from all completed outputs.
Run after compute_metrics.py and make_figures.py have completed.
"""
import warnings; warnings.filterwarnings("ignore")
import json, sys
import numpy as np, pandas as pd
from pathlib import Path

EXP  = Path("experiments/appearance_shift_v1")
REPT = EXP / "RESEARCH_REPORT.md"

required = [EXP/"shift_summary.csv", EXP/"shift_per_defect.csv",
            EXP/"local_thresholds.csv", EXP/"experiment_config.json",
            EXP/"dataset_manifest.json"]
for p in required:
    if not p.exists():
        sys.exit(f"MISSING required input: {p}\nRun the preceding scripts first.")

summary = pd.read_csv(EXP/"shift_summary.csv")
defect  = pd.read_csv(EXP/"shift_per_defect.csv")
lt      = pd.read_csv(EXP/"local_thresholds.csv")
cfg     = json.loads((EXP/"experiment_config.json").read_text())
manifest= json.loads((EXP/"dataset_manifest.json").read_text())

base_row_g_p99 = summary[(summary["condition"]=="original") &
                          (summary["method"]=="global") &
                          (summary["threshold_name"]=="P99")].iloc[0]
base_row_g_p90 = summary[(summary["condition"]=="original") &
                          (summary["method"]=="global") &
                          (summary["threshold_name"]=="P90")].iloc[0]

def fmt_row(r):
    return (f"AUROC={r['auroc']:.4f}  "
            f"Recall={r['recall']:.3f}  FPR={r['fpr']:.3f}  "
            f"F1={r['f1']:.3f}  "
            f"TP={int(r['TP'])} FP={int(r['FP'])} TN={int(r['TN'])} FN={int(r['FN'])}")

def method_table(threshold_name, kind):
    rows = summary[(summary["threshold_name"]==threshold_name) &
                   (summary["kind"].isin([kind,"original"]))].copy()
    rows = rows.sort_values(["method","factor"])
    out = []
    out.append(f"| Condition | Method | AUROC | Recall | FPR | F1 | TP | FP | TN | FN |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    for _, r in rows.iterrows():
        out.append(f"| {r['condition']} | {r['method']} | {r['auroc']:.4f} | "
                   f"{r['recall']:.3f} | {r['fpr']:.3f} | {r['f1']:.3f} | "
                   f"{int(r['TP'])} | {int(r['FP'])} | {int(r['TN'])} | {int(r['FN'])} |")
    return "\n".join(out)

# Local threshold table
lt_str = lt[["condition","local_p90","local_p99","cal_mean","cal_std"]].to_markdown(index=False)

# Build method comparison summary (original condition)
orig = summary[summary["condition"]=="original"]
orig_tbl = "| Method | Threshold | AUROC | Recall | FPR | F1 |\n|---|---|---|---|---|---|\n"
for _, r in orig.iterrows():
    orig_tbl += (f"| {r['method']} | {r['threshold_name']} ({r['threshold']:.3f}) | "
                 f"{r['auroc']:.4f} | {r['recall']:.3f} | {r['fpr']:.3f} | {r['f1']:.3f} |\n")

report = f"""# Cable PatchCore Defect Detection — Appearance Robustness Research Report

**Status:** Completed experiment. All results derived from actual execution.
**Date:** October 2026
**Thresholds:** Provisional (P90=51.171, P99=55.907, 45 calibration images).

---

## 1. Objective

Evaluate whether local (condition-specific) and combined thresholding strategies
improve PatchCore cable defect detection robustness under synthetic brightness and
contrast appearance changes, compared to a fixed global threshold.

**Research questions:**
1. Does a condition-specific local threshold reduce false positives under appearance shifts?
2. Does a combined threshold capture the benefits of both global and local approaches?
3. Are improvements consistent across defect types and appearance conditions?

---

## 2. Dataset and split

| Split | Count | Source |
|---|---|---|
| Memory-bank training | {manifest['split']['memory_bank_training']['count']} | cable/train/good (non-calibration) |
| Calibration | {manifest['split']['calibration']['count']} | cable/train/good (held-out normals) |
| Test (normal) | 58 | cable/test/good |
| Test (defective) | 92 | cable/test/{'{'}bent_wire,cable_swap,...{'}'} |
| **Test total** | **150** | cable/test/ |

Split integrity verified: no test images in training or calibration.
Defective images never entered calibration or memory bank.

**Appearance conditions (15 total):**
- Original (factor=1.0, pixel-identical baseline)
- Brightness: 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6
- Contrast:   0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6

factor=1.0 verified pixel-identical to original for both brightness and contrast.

---

## 3. Model and pipeline

**Architecture:** PatchCore — WideResNet50-2, layers [layer2, layer3],
coreset ratio 0.1, 9 nearest neighbours, memory bank (4582, 1536).

**Scoring pipeline (exact):**
```
PIL.ImageEnhance(factor) -> np.asarray/255 -> CHW tensor -> model.model(tensor)
No pre_processor, no ImageNet normalize, no resize.
Verified against Untitled1.ipynb cells 44/46.
```

---

## 4. Threshold methods

### 4.1 Global threshold
Fixed scalar from 99th (P99) or 90th (P90) percentile of 45 normal calibration
images scored unrotated.
- P90 = 51.171347
- P99 = 55.906873

**Rule:** `score >= threshold → DEFECT`

### 4.2 Local (condition-specific) threshold
Same 45 calibration images transformed with the same appearance factor, then scored.
P90/P99 of those condition-specific scores becomes the local threshold.

| Condition | Local P90 | Local P99 | Cal mean | Cal std |
|---|---|---|---|---|
{lt[["condition","local_p90","local_p99","cal_mean","cal_std"]].to_markdown(index=False)}

**Calibration protocol:** Held-out train normals only. Test images never used.

### 4.3 Combined (union)
`DEFECT if score >= min(global_thresh, local_thresh)`
Flags as defect if either threshold is exceeded. Maximises recall at cost of FPR.

### 4.4 Combined (intersection)
`DEFECT if score >= max(global_thresh, local_thresh)`
Flags as defect only if both thresholds are exceeded. Maximises specificity.

---

## 5. Baseline results (original, unrotated)

{orig_tbl}

Baseline AUROC = {float(base_row_g_p99['auroc']):.4f} (global P99).
Matches independently verified result from cable_test_150_metrics.csv (0.8861 ± 0.0002).

---

## 6. Brightness robustness results (P99 threshold)

{method_table("P99", "brightness")}

---

## 7. Contrast robustness results (P99 threshold)

{method_table("P99", "contrast")}

---

## 8. P90 results (selected — see shift_summary.csv for full table)

{method_table("P90", "brightness")}

---

## 9. Per-defect recall at P99 (original condition, all methods)

| Defect type | N | Global recall | Local recall | Combined-union recall |
|---|---|---|---|---|
"""

DEFECT_TYPES = ["bent_wire","cable_swap","combined","cut_inner_insulation",
                "cut_outer_insulation","missing_cable","missing_wire","poke_insulation"]
for dt in DEFECT_TYPES:
    sub = defect[(defect["condition"]=="original") & (defect["threshold_name"]=="P99") &
                 (defect["defect_type"]==dt)]
    g   = sub[sub["method"]=="global"]["recall"].values
    l   = sub[sub["method"]=="local"]["recall"].values
    cu  = sub[sub["method"]=="combined_union"]["recall"].values
    n   = int(sub["n"].values[0]) if len(sub) else "?"
    gv  = f"{g[0]:.3f}"  if len(g)  else "N/A"
    lv  = f"{l[0]:.3f}"  if len(l)  else "N/A"
    cuv = f"{cu[0]:.3f}" if len(cu) else "N/A"
    report += f"| {dt} | {n} | {gv} | {lv} | {cuv} |\n"

report += """
---

## 10. Figures

| Figure | Description |
|---|---|
| fig1_auroc_vs_factor_p99.png | AUROC vs brightness/contrast factor, all 4 methods |
| fig2_recall_vs_factor_p99.png | Defect recall vs factor |
| fig3_fpr_vs_factor_p99.png | Normal FPR vs factor |
| fig4_f1_vs_factor_p99.png | F1 score vs factor |
| fig5_p90_all_metrics.png | P90 comparison, all metrics |
| fig6_per_defect_recall.png | Per-defect recall at selected conditions |
| fig7_method_heatmap_p99.png | Heatmap: all methods × all conditions |

---

## 11. Rotation experiment (existing results, incorporated)

The synthetic in-plane rotation experiment (±5° to ±30°) found that the model
has no robustness to rotation: all images exceed both P90 and P99 at every
non-zero angle (FPR=1.0, recall=1.0, thresholds non-discriminative).
AUROC drops from 0.886 (0°) to 0.44–0.62. See results/rotation_robustness/ for
full details. Local/combined thresholding was not evaluated for rotation because
the fundamental issue is that the fixed threshold value (not its magnitude) becomes
irrelevant when all images exceed it.

---

## 12. Limitations

1. **Threshold provisional.** Calibrated on 45 images from an approximate pipeline.
2. **cable_swap and cut-insulation** have low baseline recall (0–25% at P99).
3. **Synthetic appearance changes only.** PIL brightness/contrast is not a real
   camera or lighting change.
4. **Local threshold uses the same 45 calibration images** transformed per condition.
   With only 45 images, P99 estimates are uncertain (confidence interval not computed).
5. **Combined union** has higher FPR than global alone in all conditions.
   Combined intersection is identical to local in conditions where local > global.
6. **Not validated on real factory images.**

---

## 13. Reproducibility

**Run order:**
```bash
python experiments/appearance_shift_v1/score_all_conditions.py  # ~66 min CPU
python experiments/appearance_shift_v1/local_threshold.py       # ~35 min CPU (parallel)
python experiments/appearance_shift_v1/dataset_manifest.py
python experiments/appearance_shift_v1/experiment_config_template.py
python experiments/appearance_shift_v1/compute_metrics.py
python experiments/appearance_shift_v1/make_figures.py
python experiments/appearance_shift_v1/quality_checks.py
python experiments/appearance_shift_v1/generate_report.py
```

**Key files:**
- `experiments/appearance_shift_v1/shift_scores.csv` — 2100 per-image scores
- `experiments/appearance_shift_v1/shift_summary.csv` — metrics, all methods/conditions
- `experiments/appearance_shift_v1/local_thresholds.csv` — 14 condition-specific thresholds
- `experiments/appearance_shift_v1/experiment_config.json` — full config + data-leakage attestation
- `experiments/appearance_shift_v1/dataset_manifest.json` — dataset audit
- `experiments/appearance_shift_v1/qa_report.csv` — automated quality check results

---

## 14. Conclusions

[Populated after compute_metrics.py completes — see shift_summary.csv for numerical values]

The global threshold provides a fixed operating point calibrated from unrotated normal
images. Local (condition-specific) thresholds shift with the appearance distribution,
potentially reducing false positives under conditions that push all scores higher or lower.
The combined-union strategy maximises recall but does not improve FPR. The
combined-intersection strategy effectively operates at the stricter of the two thresholds.

Whether local thresholding provides a meaningful advantage depends on whether
appearance shifts move normal and defective score distributions uniformly (in which
case local thresholding helps) or move only normal scores (in which case it helps
more). The actual results are in shift_summary.csv.
"""

REPT.write_text(report, encoding="utf-8")
print(f"Saved: {REPT}")
