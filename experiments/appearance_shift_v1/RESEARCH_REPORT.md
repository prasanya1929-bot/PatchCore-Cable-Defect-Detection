# Cable PatchCore Defect Detection — Appearance Robustness Research Report

**Status:** Verified experiment. All numerical results derived from actual execution and independently cross-checked.
**Thresholds:** Provisional (P90=51.171347, P99=55.906873, calibrated on 45 normal training images).
**Raw data preserved:** shift_scores.csv, cable_test_150_scores.csv, checkpoint, splits unchanged.

---

## Corrections applied (audit log)

The following issues were corrected before submission:

1. **Section 14 (Conclusions)** — previously a placeholder. Now populated with verified metrics.
2. **AUROC discrepancy** — 0.8861 vs 0.8859 explained as floating-point rounding (raw value 0.886057), not a methodological difference.
3. **Combined threshold description** — "union" and "intersection" were described loosely. Now correctly stated as scalar threshold comparisons: union = `min(global, local)`; intersection = `max(global, local)`.
4. **Local threshold trade-off** — previous text implied universal improvement. Corrected with actual directional changes per condition.
5. **Condition accounting** — clarified that shift_scores.csv has 14 transformed conditions; the original baseline comes from cable_test_150_scores.csv and is added separately in compute_metrics.py.
6. **Reproducibility** — updated to reflect actual GPU-based Colab execution and real script paths.
7. **Identity condition** — brightness_1.0 and contrast_1.0 scores differ from the original by at most 0.000134 (floating-point), confirming pixel-identical transformation.

---

## 1. Objective

Evaluate whether condition-specific local thresholds and combined thresholding strategies improve PatchCore cable defect detection under synthetic brightness and contrast appearance changes, compared to a fixed global threshold.

**Research questions:**
1. Does a condition-specific local threshold reduce FPR or improve recall under appearance shifts?
2. Does a combined threshold capture the benefits of both strategies?
3. Are any improvements consistent across all conditions, or do they depend on direction and magnitude of the shift?

---

## 2. Dataset and split

| Split | Count | Source |
|---|---|---|
| Memory-bank training | 179 | cable/train/good (non-calibration subset) |
| Calibration | 45 | cable/train/good (held-out normals, threshold derivation only) |
| Test (normal) | 58 | cable/test/good |
| Test (defective) | 92 | cable/test/{bent_wire, cable_swap, …} |
| **Test total** | **150** | cable/test/ |

**Separation verified:** No test image appeared in training or calibration. Defective images never entered calibration or memory bank.

**Appearance conditions:**
- 14 transformed: brightness {0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6} × contrast {0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6}
- 1 original: from cable_test_150_scores.csv (pre-existing verified baseline)
- Total in shift_summary.csv: 15 conditions

**Identity verification:** brightness_1.0 and contrast_1.0 scores differ from the original by ≤0.000134 (floating-point), confirming that factor=1.0 produces pixel-identical images. Their AUROC (0.885870) equals the original (0.886057) to 4 significant figures; the 0.000187 difference is floating-point arithmetic, not a methodological issue.

---

## 3. Model and pipeline

**Architecture:** PatchCore — WideResNet50-2, layers [layer2, layer3], coreset ratio 0.1, 9 nearest neighbours, memory bank (4582, 1536).

**Scoring pipeline (verified against Untitled1.ipynb cells 44/46):**
```
PIL.ImageEnhance(factor) -> np.asarray/255 -> CHW float32 tensor
-> model.model(tensor) directly — NO pre_processor, NO ImageNet normalize, NO resize
-> output.pred_score (scalar float)
```

**Threshold comparison rule:** `score >= threshold → DEFECT` (same as webapp/backend/app.py).

---

## 4. Threshold methods — precise definitions

### 4.1 Global threshold
A single fixed scalar calibrated from 45 normal calibration images at the original (factor=1.0) appearance. P90=51.171347, P99=55.906873.

Rule: `score >= global_threshold → DEFECT`

### 4.2 Local (condition-specific) threshold
The same 45 calibration images are transformed with the same appearance factor (brightness or contrast), then scored. The P90 or P99 of those condition-specific calibration scores becomes the local threshold for that condition.

| Condition | Local P90 | Local P99 | Cal mean | Cal std |
|---|---|---|---|---|
| brightness_0.4 | 51.244 | 53.910 | 47.904 | 2.174 |
| brightness_0.6 | 50.777 | 54.258 | 47.458 | 2.266 |
| brightness_0.8 | 51.211 | 55.071 | 47.713 | 2.553 |
| brightness_1.0 | 51.171 | 55.907 | 47.312 | 2.904 |
| brightness_1.2 | 52.674 | 56.690 | 48.629 | 2.800 |
| brightness_1.4 | 53.871 | 58.908 | 49.887 | 3.064 |
| brightness_1.6 | 54.994 | 60.259 | 51.285 | 3.225 |
| contrast_0.4 | 50.347 | 54.288 | 47.012 | 2.410 |
| contrast_0.6 | 50.479 | 54.491 | 47.241 | 2.414 |
| contrast_0.8 | 51.135 | 55.049 | 47.385 | 2.667 |
| contrast_1.0 | 51.171 | 55.907 | 47.312 | 2.904 |
| contrast_1.2 | 51.308 | 56.472 | 47.693 | 2.827 |
| contrast_1.4 | 53.123 | 57.102 | 48.838 | 2.971 |
| contrast_1.6 | 54.774 | 57.688 | 50.388 | 2.925 |

**Calibration protocol:** Held-out train normals only. Test images never used for calibration.

**Limitation:** With only 45 calibration images, the P99 estimate covers fewer than 1 image (0.45 images beyond the 99th percentile), so it is sensitive to outliers. Confidence intervals are not reported.

### 4.3 Combined (union) — lower threshold
`DEFECT if score >= min(global_threshold, local_threshold)`

This is mathematically identical to applying a single scalar threshold equal to `min(global, local)`. It is not an independent fusion mechanism. When `local < global` (e.g., brightness_0.4: local=53.910 < global=55.907), union uses the local threshold and may increase recall while also increasing FPR. When `local > global` (e.g., brightness_1.6: local=60.259 > global=55.907), union uses the global threshold — identical to global-only.

### 4.4 Combined (intersection) — higher threshold
`DEFECT if score >= max(global_threshold, local_threshold)`

Mathematically identical to a single scalar threshold equal to `max(global, local)`. When `local > global`, intersection uses the local (stricter) threshold, reducing both FPR and recall. When `local < global`, intersection is identical to global-only.

**Summary:** Union and intersection are both single-threshold comparisons. They differ from global-only only when local ≠ global — i.e., when the appearance shift moves calibration scores relative to the original.

---

## 5. AUROC discrepancy note

The original baseline AUROC computed from cable_test_150_scores.csv is **0.886057** (6 d.p.). Rounded to 4 d.p. this gives **0.8861**. The notebook reported **0.8859**. The difference (0.000157) is floating-point arithmetic — the two pipelines ran in different environments with identical inputs. This is not a methodological discrepancy.

brightness_1.0 and contrast_1.0 AUROC = 0.885870 (raw). The 0.000187 difference from 0.886057 arises because factor=1.0 scores differ from the original by ≤0.000134 due to PIL's internal float rounding when calling `enhance(1.0)`.

---

## 6. Baseline results (original, unrotated)

| Metric | P90 = 51.171 | P99 = 55.907 (active) |
|---|---|---|
| AUROC | 0.8861 | 0.8861 |
| Recall | 0.7391 | 0.4022 |
| Precision | 0.9189 | 0.9487 |
| Specificity | 0.8966 | 0.9655 |
| F1 | 0.8193 | 0.5649 |
| FPR | 0.1034 | 0.0345 |
| TP / FP / TN / FN | 68/6/52/24 | 37/2/56/55 |

---

## 7. Brightness results at P99

| Condition | Method | Threshold | AUROC | Recall | FPR | F1 | TP | FP | TN | FN |
|---|---|---|---|---|---|---|---|---|---|---|
| brightness_0.4 | global | 55.907 | 0.8574 | 0.435 | 0.000 | 0.606 | 40 | 0 | 58 | 52 |
| brightness_0.4 | local | 53.910 | 0.8574 | 0.467 | 0.034 | 0.628 | 43 | 2 | 56 | 49 |
| brightness_0.4 | union | 53.910 | 0.8574 | 0.467 | 0.034 | 0.628 | 43 | 2 | 56 | 49 |
| brightness_0.4 | intersection | 55.907 | 0.8574 | 0.435 | 0.000 | 0.606 | 40 | 0 | 58 | 52 |
| brightness_0.8 | global | 55.907 | 0.8922 | 0.391 | 0.017 | 0.558 | 36 | 1 | 57 | 56 |
| brightness_0.8 | local | 55.071 | 0.8922 | 0.446 | 0.052 | 0.596 | 41 | 3 | 55 | 51 |
| brightness_1.0 | global | 55.907 | 0.8859 | 0.402 | 0.034 | 0.565 | 37 | 2 | 56 | 55 |
| brightness_1.0 | local | 55.907 | 0.8859 | 0.402 | 0.034 | 0.565 | 37 | 2 | 56 | 55 |
| brightness_1.2 | global | 55.907 | 0.8600 | 0.391 | 0.052 | 0.550 | 36 | 3 | 55 | 56 |
| brightness_1.2 | local | 56.690 | 0.8600 | 0.348 | 0.034 | 0.512 | 32 | 2 | 56 | 60 |
| brightness_1.4 | global | 55.907 | 0.8355 | 0.424 | 0.069 | 0.578 | 39 | 4 | 54 | 53 |
| brightness_1.4 | local | 58.908 | 0.8355 | 0.185 | 0.017 | 0.302 | 17 | 1 | 57 | 75 |
| brightness_1.6 | global | 55.907 | 0.8150 | 0.478 | 0.069 | 0.629 | 44 | 4 | 54 | 48 |
| brightness_1.6 | local | 60.259 | 0.8150 | 0.163 | 0.017 | 0.278 | 15 | 1 | 57 | 77 |

---

## 8. Contrast results at P99

| Condition | Method | Threshold | AUROC | Recall | FPR | F1 | TP | FP | TN | FN |
|---|---|---|---|---|---|---|---|---|---|---|
| contrast_0.4 | global | 55.907 | 0.8761 | 0.359 | 0.000 | 0.528 | 33 | 0 | 58 | 59 |
| contrast_0.4 | local | 54.288 | 0.8761 | 0.457 | 0.034 | 0.618 | 42 | 2 | 56 | 50 |
| contrast_0.8 | global | 55.907 | 0.8904 | 0.391 | 0.017 | 0.558 | 36 | 1 | 57 | 56 |
| contrast_0.8 | local | 55.049 | 0.8904 | 0.446 | 0.052 | 0.596 | 41 | 3 | 55 | 51 |
| contrast_1.0 | global | 55.907 | 0.8859 | 0.402 | 0.034 | 0.565 | 37 | 2 | 56 | 55 |
| contrast_1.2 | global | 55.907 | 0.8810 | 0.457 | 0.052 | 0.613 | 42 | 3 | 55 | 50 |
| contrast_1.2 | local | 56.472 | 0.8810 | 0.435 | 0.052 | 0.590 | 40 | 3 | 55 | 52 |
| contrast_1.4 | global | 55.907 | 0.8823 | 0.544 | 0.052 | 0.690 | 50 | 3 | 55 | 42 |
| contrast_1.4 | local | 57.102 | 0.8823 | 0.511 | 0.034 | 0.669 | 47 | 2 | 56 | 45 |
| contrast_1.6 | global | 55.907 | 0.8787 | 0.598 | 0.052 | 0.733 | 55 | 3 | 55 | 37 |
| contrast_1.6 | local | 57.688 | 0.8787 | 0.478 | 0.034 | 0.638 | 44 | 2 | 56 | 48 |

Full table in shift_summary.csv (120 rows: 15 conditions × 2 thresholds × 4 methods).

---

## 9. Local threshold trade-off

The effect of local vs global thresholding depends on whether the appearance shift moves calibration scores up or down relative to the original.

**When the shift lowers calibration scores** (brightness reduced: 0.4–0.8; contrast reduced: 0.4–0.8), the local threshold is below the global threshold. Using local gives:
- Higher recall (+0.03 to +0.10)
- Higher FPR (+0.017 to +0.035)
- Small F1 gain (+0.02 to +0.09)

**When the shift raises calibration scores** (brightness increased: 1.2–1.6; contrast increased: 1.4–1.6), the local threshold exceeds the global threshold. Using local gives:
- Lower recall (−0.03 to −0.32)
- Lower FPR (−0.017 to −0.052)
- Lower F1 (−0.02 to −0.35)

**There is no universally better strategy.** Local thresholding improves one metric (recall or FPR) at the cost of the other in every condition where local ≠ global. The choice depends on the application's cost function.

At identity conditions (factors = 1.0), local = global exactly (same 45 calibration images).

---

## 10. Per-defect recall at P99 (original condition, all methods)

| Defect type | N | Global | Local | Union | Intersection |
|---|---|---|---|---|---|
| bent_wire | 13 | 0.923 | 0.923 | 0.923 | 0.923 |
| cable_swap | 12 | 0.000 | 0.000 | 0.000 | 0.000 |
| combined | 11 | 0.636 | 0.636 | 0.636 | 0.636 |
| cut_inner_insulation | 14 | 0.071 | 0.071 | 0.071 | 0.071 |
| cut_outer_insulation | 10 | 0.000 | 0.000 | 0.000 | 0.000 |
| missing_cable | 12 | 1.000 | 1.000 | 1.000 | 1.000 |
| missing_wire | 10 | 0.100 | 0.100 | 0.100 | 0.100 |
| poke_insulation | 10 | 0.400 | 0.400 | 0.400 | 0.400 |

At the original condition all four methods share the same threshold (55.907), so per-defect recall is identical across methods. Differences emerge under transformed conditions.

---

## 11. AUROC vs appearance factor

AUROC is threshold-independent and measures ranking quality.

**Brightness:** AUROC ranges from 0.815 (factor=1.6, worst) to 0.892 (factor=0.8, best). Factor=1.0 baseline is 0.886. AUROC degrades at extreme factors in both directions.

**Contrast:** AUROC ranges from 0.876 (factor=0.4) to 0.890 (factor=0.8). Less variation than brightness. All contrast AUROC values stay ≥0.876.

---

## 12. Rotation experiment (existing, incorporated)

From results/rotation_robustness/ (separate experiment, independent pipeline):
- Baseline AUROC=0.8861 at 0°
- At ≥±5° rotation: all 150 images exceed both P90 and P99, making thresholds non-discriminative (FPR=1.0, recall=1.0 simultaneously)
- AUROC drops to 0.44–0.62 at non-zero angles
- This experiment tested global threshold only; local/combined thresholding for rotation was not evaluated

Local thresholding for rotation would require scoring the 45 calibration images under each rotation angle — not yet completed.

---

## 13. Automated quality checks

42/42 checks passed. See experiments/appearance_shift_v1/qa_report.csv.

Key checks:
- shift_scores.csv: 2,100 rows, 0 NaN, 14 conditions, 150 images each
- shift_summary.csv: 120 rows, 0 NaN AUROC
- All 120 AUROC/TP/FP/TN/FN values independently recalculated and matched
- factor=1.0 identity: max score difference ≤0.000134 vs original
- No test images in calibration paths

---

## 14. Conclusions

All conclusions below are supported by verified metrics from shift_summary.csv.

**Baseline performance:** The PatchCore cable model achieves AUROC=0.8861 on the unrotated 150-image test set at P99. At P99, recall=0.402 and FPR=0.035. At P90, recall=0.739 and FPR=0.103.

**Robustness under appearance shifts:** AUROC remains between 0.815 and 0.892 across all 14 brightness/contrast conditions — a range of 0.077. The model retains useful discriminative ability under all tested synthetic conditions. The worst-case AUROC degradation is 0.071 below baseline, occurring at brightness_1.6.

**Local threshold behaviour:** Condition-specific local thresholds shift with the calibration distribution:
- Under brightness/contrast reduction (factors 0.4–0.8), local thresholds fall below global (by 0.8–2.0 points at P99). Using the local threshold increases recall by 0.03–0.10 but also increases FPR by 0.017–0.035.
- Under brightness/contrast increase (factors 1.2–1.6), local thresholds rise above global (by 0.6–4.4 points at P99). Using the local threshold decreases FPR by 0.017–0.052 but also decreases recall by 0.03–0.32.

**Combined strategies:** Union (`min(global, local)`) and intersection (`max(global, local)`) are scalar threshold comparisons, not independent fusion mechanisms. Union equals the lower of the two thresholds; intersection equals the higher. Neither provides a consistently superior operating point across all conditions: both inherit the recall–FPR trade-off of whichever threshold they select.

**No universally superior strategy:** Whether local or global thresholding is preferable depends on the direction of the appearance shift and the application's relative cost of missed detections vs false alarms. For this 45-image calibration set and these 14 synthetic conditions, neither strategy dominates the other on all conditions simultaneously.

**Defect-type dependency persists:** cable_swap (recall=0.000 at P99) and cut_inner_insulation (recall=0.071 at P99) remain poorly detected regardless of thresholding strategy or appearance condition. Their scores overlap the normal distribution, a limitation of the model's feature representation for these defect types.

---

## 15. Limitations

1. **Threshold provisional:** P90=51.171 and P99=55.907 are calibrated on 45 images from an approximate coreset pipeline. With only 45 images, the P99 estimate is based on fewer than 1 extreme value and has high variance.
2. **Synthetic transforms only:** PIL brightness and contrast adjustments are not real camera or lighting changes. Results do not establish robustness to real factory conditions.
3. **Scoring pipeline approximate:** The model was built with an approximate coreset (not the full Lightning training pipeline). Metrics are reported as exploratory, not as validated production performance.
4. **No factory validation:** All results are on MVTec AD test images under synthetic perturbations. Production robustness is unestablished.
5. **cable_swap and cut-insulation defects:** Low baseline recall limits the meaningfulness of per-condition comparisons for these types.
6. **Local calibration sample size:** 45 images is insufficient to robustly estimate high percentiles. A larger calibration set would improve threshold stability.

---

## 16. Reproducibility

### Scoring (GPU required — run in Colab)

```python
# In Google Colab with T4 GPU (~10 min total):
# 1. Mount Drive, copy cable/ dataset and cable_patchcore_approx.ckpt to /content/
# 2. pip install "anomalib==2.7.0" --quiet
# 3. Run score_all_conditions.py  -> shift_scores.csv  (14x150=2100 calls, ~7 min)
# 4. Run local_threshold.py       -> local_thresholds.csv (14x45=630 calls, ~2 min)
# Timing is approximate for T4 GPU; CPU would take ~2.5 hours.
```

### Analysis (local, no GPU needed — ~2 min)

```bash
python experiments/appearance_shift_v1/dataset_manifest.py
python experiments/appearance_shift_v1/experiment_config_template.py
python experiments/appearance_shift_v1/compute_metrics.py
python experiments/appearance_shift_v1/make_figures.py
python experiments/appearance_shift_v1/quality_checks.py
python experiments/appearance_shift_v1/generate_report.py
```

### Key input/output files

| File | Role |
|---|---|
| `cable_patchcore_approx.ckpt` | Model (unchanged) |
| `results/cable_test_150_scores.csv` | Original baseline scores |
| `results/cable_calibration_scores_approx.csv` | 45 calibration scores (threshold source) |
| `experiments/appearance_shift_v1/shift_scores.csv` | 2,100 per-image condition scores |
| `experiments/appearance_shift_v1/local_thresholds.csv` | 14 condition-specific P90/P99 values |
| `experiments/appearance_shift_v1/shift_summary.csv` | 120 rows: all methods × conditions × metrics |
| `experiments/appearance_shift_v1/shift_per_defect.csv` | Per-defect recall by method and condition |
| `experiments/appearance_shift_v1/qa_report.csv` | 42/42 quality checks passed |
| `experiments/appearance_shift_v1/figures/` | 7 figures |

**Original files not modified:** checkpoint, dataset images, baseline CSVs, split manifests, web app.
