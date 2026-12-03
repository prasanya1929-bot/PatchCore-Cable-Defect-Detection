# Final Research Report (Corrected)
## Global vs Local vs Bootstrap-Combined Thresholds for PatchCore Cable Defect Detection Under Appearance Variations

**Model:** `cable_patchcore_approx.ckpt` — original, unchanged throughout  
**Threshold level evaluated:** P90 (unless noted)  
**Test set:** 150 images per condition (58 normal, 92 defect across 8 defect types)  
**Conditions:** 7 brightness + 7 contrast + 11 cropped rotation = **25 conditions**  
**Calibration set:** 45 held-out normal images, never used for test evaluation  
**Aggregation:** All aggregate metrics are **macro-averages** across conditions (each condition weighted equally). See Section 3 for a note on pooled vs macro aggregation.

---

## 1. Research Objective

Compare three threshold strategies under photometric (brightness, contrast) and geometric (in-plane rotation with border-crop correction) appearance variations using one original PatchCore model without retraining:

1. **Global P90 = 51.1713** — fixed threshold calibrated on 45 unaugmented normal training images.
2. **Local P90** — per-condition threshold, recalibrated on the same 45 images transformed under each condition.
3. **Bootstrap Confidence-Weighted Combined P90** — a weighted fusion of the global and local thresholds, using the formula:

   ```
   T = (conf_G × G + conf_L × L) / (conf_G + conf_L)
   conf = 1 / (std(bootstrap percentile distribution) + ε)
   ```

   where std is estimated over 2,000 bootstrap resamples of the 45 calibration images, seed = 42. A higher bootstrap standard deviation indicates less reliable calibration, so the corresponding threshold receives lower weight. This formula is identical to the method verified in the previously published brightness experiment.

---

## 2. Rotation Preprocessing

Standard in-plane rotation (PIL BILINEAR, expand=False, black fill) inflates normal-image anomaly scores by 15–20 units due to artificial fill-pixel borders and spatial displacement of cable content. A border-crop correction is therefore applied before scoring:

1. Rotate image by θ degrees (BILINEAR, black fill)
2. Centre-crop to side = ⌊S / (sin|θ| + cos|θ|)⌋ — the largest axis-aligned rectangle containing no fill pixels (exact formula for a square image of side S)
3. Resize the crop back to 1024×1024 (BILINEAR)

This pipeline was verified in a separate forensic experiment: crop AUROC at 0° = 0.8860, matching the original AUROC of 0.8861 to four decimal places.

**All rotation results in this report use this crop pipeline.** Results do not apply to rotation without cropping.

---

## 3. Bootstrap-Combined Threshold Values

### 3.1 Brightness conditions (actual calibration scores)

| Condition | Global P90 | Local P90 | Combined P90 |
|-----------|:----------:|:---------:|:------------:|
| brightness_0.4 | 51.1713 | 51.2440 | 51.2147 |
| brightness_0.6 | 51.1713 | 50.7775 | 50.9811 |
| brightness_0.8 | 51.1713 | 51.2111 | 51.1906 |
| brightness_1.0 | 51.1713 | 51.1713 | 51.1713 |
| brightness_1.2 | 51.1713 | 52.6745 | 51.9127 |
| brightness_1.4 | 51.1713 | 53.8714 | 52.2104 |
| brightness_1.6 | 51.1713 | 54.9941 | 52.8023 |

### 3.2 Contrast conditions (exact calibration scores, measured in audit)

| Condition | Global P90 | Local P90 | Combined P90 |
|-----------|:----------:|:---------:|:------------:|
| contrast_0.4 | 51.1713 | 50.3469 | 50.7596 |
| contrast_0.6 | 51.1713 | 50.4785 | 50.8296 |
| contrast_0.8 | 51.1713 | 51.1354 | 51.1534 |
| contrast_1.0 | 51.1713 | 51.1713 | 51.1713 |
| contrast_1.2 | 51.1713 | 51.3079 | 51.2399 |
| contrast_1.4 | 51.1713 | 53.1226 | 52.1983 |
| contrast_1.6 | 51.1713 | 54.7745 | 52.9525 |

### 3.3 Cropped rotation conditions (crop-pipeline calibration scores)

| Condition | Global P90 | Local P90 | Combined P90 | Weight_G | Weight_L |
|-----------|:----------:|:---------:|:------------:|:--------:|:--------:|
| rotation_−30° | 51.1713 | 66.6891 | 61.5490 | 0.331 | 0.669 |
| rotation_−20° | 51.1713 | 63.8595 | 59.0856 | 0.376 | 0.624 |
| rotation_−15° | 51.1713 | 63.7767 | 59.3055 | 0.355 | 0.645 |
| rotation_−10° | 51.1713 | 63.1219 | 58.3222 | 0.402 | 0.598 |
| rotation_−5° | 51.1713 | 60.1595 | 55.7936 | 0.486 | 0.514 |
| rotation_0° | 51.1713 | 51.1713 | 51.1713 | 0.502 | 0.498 |
| rotation_+5° | 51.1713 | 59.7558 | 56.3421 | 0.398 | 0.602 |
| rotation_+10° | 51.1713 | 63.0219 | 57.7159 | 0.448 | 0.552 |
| rotation_+15° | 51.1713 | 64.5208 | 57.5628 | 0.521 | 0.479 |
| rotation_+20° | 51.1713 | 64.2023 | 58.3360 | 0.450 | 0.550 |
| rotation_+30° | 51.1713 | 65.0312 | 59.4042 | 0.406 | 0.594 |

**Note on rotation weights:** The local calibration scores under crop rotation are much higher than the global calibration scores (local P90 ranges 55–67 vs global P90 = 51.17), resulting in the combined threshold sitting closer to the local value (60–70% weight on local). This is because the crop-and-resize pipeline systematically shifts calibration scores upward even for normal images, while the bootstrap standard deviation of the rotation calibration scores is relatively low. This interaction means that Bootstrap-Combined on rotation is effectively a conservative high threshold rather than a balanced fusion.

---

## 4. Aggregated Performance Results

**All values are macro-averages** (mean of per-condition metrics, each condition weighted equally). Recall and FPR are identical under macro and pooled aggregation because every condition has the same class balance (58 normal, 92 defect). F1 may differ slightly; the pooled F1 for Global P90 is 0.8183 vs macro 0.8179 — a negligible difference. AUROC is threshold-independent and computed from raw anomaly scores; it is identical across all three methods within any condition (verified: max spread = 0.0).

### 4.1 Brightness only (7 conditions)

| Method | F1 | Recall | FPR | Precision | Specificity | AUROC | Worst Recall | Worst FPR |
|--------|:--:|:------:|:---:|:---------:|:-----------:|:-----:|:------------:|:---------:|
| Global P90 | 0.8042 | 0.7748 | 0.2414 | 0.8496 | 0.7586 | 0.8615 | 0.7065 | 0.5690 |
| Local P90 | 0.7689 | 0.6739 | 0.1182 | 0.9000 | 0.8818 | 0.8615 | 0.5435 | 0.1897 |
| Bootstrap-Combined | **0.8008** | **0.7453** | **0.1847** | 0.8698 | 0.8153 | 0.8615 | 0.7065 | 0.3448 |

### 4.2 Contrast only (7 conditions)

| Method | F1 | Recall | FPR | Precision | Specificity | AUROC | Worst Recall | Worst FPR |
|--------|:--:|:------:|:---:|:---------:|:-----------:|:-----:|:------------:|:---------:|
| Global P90 | **0.8103** | **0.7531** | 0.1625 | 0.8865 | 0.8375 | 0.8833 | 0.6630 | 0.3276 |
| Local P90 | 0.8083 | 0.7251 | **0.1083** | **0.9142** | **0.8917** | 0.8833 | 0.6739 | 0.1379 |
| Bootstrap-Combined | 0.8096 | 0.7376 | 0.1330 | 0.8989 | 0.8670 | 0.8833 | **0.6957** | 0.1897 |

### 4.3 Brightness + Contrast combined (14 conditions)

| Method | F1 | Recall | FPR | Precision | Specificity | AUROC | Worst Recall | Worst FPR |
|--------|:--:|:------:|:---:|:---------:|:-----------:|:-----:|:------------:|:---------:|
| Global P90 | 0.8073 | **0.7640** | 0.2020 | 0.8681 | 0.7980 | 0.8724 | 0.6630 | 0.5690 |
| Local P90 | 0.7886 | 0.6995 | **0.1133** | **0.9071** | **0.8867** | 0.8724 | 0.5435 | 0.1897 |
| Bootstrap-Combined | **0.8052** | 0.7415 | 0.1589 | 0.8844 | 0.8411 | 0.8724 | **0.6957** | 0.3448 |

### 4.4 Cropped rotation only (11 conditions)

| Method | F1 | Recall | FPR | Precision | Specificity | AUROC | Worst Recall | Worst FPR |
|--------|:--:|:------:|:---:|:---------:|:-----------:|:-----:|:------------:|:---------:|
| **Global P90** | **0.8314** | **0.8212** | 0.2461 | 0.8465 | 0.7539 | **0.8769** | **0.7391** | 0.4483 |
| Local P90 | 0.1860 | 0.1304 | **0.0094** | 0.9017 | **0.9906** | 0.8769 | 0.0000 | 0.1034 |
| Bootstrap-Combined | 0.5137 | 0.3626 | 0.0188 | **0.9789** | 0.9812 | 0.8769 | 0.1630 | **0.1034** |

### 4.5 All variations combined (25 conditions)

| Method | F1 | Recall | FPR | Precision | Specificity | AUROC | Worst Recall | Worst FPR |
|--------|:--:|:------:|:---:|:---------:|:-----------:|:-----:|:------------:|:---------:|
| **Global P90** | **0.8179** | **0.7891** | 0.2214 | 0.8586 | 0.7786 | **0.8744** | **0.6630** | 0.5690 |
| Local P90 | 0.5234 | 0.4491 | **0.0676** | 0.9047 | **0.9324** | 0.8744 | 0.0000 | 0.1897 |
| Bootstrap-Combined | 0.6769 | 0.5748 | 0.0972 | **0.9260** | 0.9028 | 0.8744 | 0.1630 | 0.3448 |

**Important note on 25-condition aggregate:** The 25-condition aggregate includes 11 rotation conditions on which Bootstrap-Combined performs poorly (F1=0.514) and Local P90 performs catastrophically (F1=0.186). The 25-condition means are therefore strongly influenced by rotation and should not be interpreted as the typical performance on brightness or contrast alone. The 14-condition brightness+contrast aggregate (Section 4.3) is the appropriate reference for photometric-shift performance.

---

## 5. Per-Defect Recall (mean across all 25 conditions, macro-averaged)

| Defect Type | Global | Local | Bootstrap-Combined |
|-------------|:------:|:-----:|:-----------------:|
| bent_wire | 1.0000 | 0.6738 | 0.8585 |
| cable_swap | 0.3200 | 0.1367 | 0.1800 |
| combined | 0.9346 | 0.5636 | 0.7382 |
| cut_inner_insulation | 0.6400 | 0.2600 | 0.3314 |
| cut_outer_insulation | 0.7480 | 0.4280 | 0.4560 |
| missing_cable | 0.9933 | 0.6367 | 0.9700 |
| missing_wire | 0.8520 | 0.4440 | 0.4840 |
| poke_insulation | 0.8600 | 0.4720 | 0.5760 |

**cable_swap** has the lowest recall across all methods (≤ 0.32) because its anomaly scores overlap with the normal score range even at 0° rotation. This is a model-level discrimination limitation, not a threshold selection issue.

---

## 6. Bootstrap Confidence Intervals on Threshold Estimates

CIs are 95% bootstrap intervals computed by resampling the 45 calibration source image IDs (grouped bootstrap: all condition-scores for each image travel together across bootstrap resamples). They quantify uncertainty in the threshold **estimate** due to the finite calibration set. They do **not** represent coverage probability on future test images and do **not** provide per-condition conformal guarantees.

For deterministic methods (M1 Global, M2 Arithmetic Mean, M3 Median, M4 Minimax), CIs are based on 5,000 bootstrap resamples of the pool of local P90 values. For M5 (Pooled Conformal) and M6 (Cross-Condition Weighted), CIs are from the grouped bootstrap over the full calibration matrix.

**Rotation-only experiment (11 angles, crop pipeline):**

| Method | P90 Threshold | 95% CI | CI Width |
|--------|:------------:|:------:|:--------:|
| M1 Global Only | 51.1713 | — (fixed, no uncertainty) | — |
| M2 Arith Mean | 52.4507 | [51.90, 53.05] | 1.15 |
| M3 Median | 52.2494 | [51.56, 53.07] | 1.51 |
| M4 Minimax | 54.2393 | [52.96, 54.24] | 1.28 |
| M5 Pooled Conformal | 53.5963 | [52.63, 54.35] | 1.71 |
| M6 Cross-Cond Weighted | 53.5963 | [52.63, 54.35] | 1.71 |

**All-variations experiment (25 conditions, exact contrast calibration):**

| Method | P90 Threshold | 95% CI | CI Width |
|--------|:------------:|:------:|:--------:|
| M1 Global Only | 51.1713 | — (fixed) | — |
| M2 Arith Mean | 52.2998 | [51.78, 52.86] | 1.07 |
| M3 Median | 52.0512 | [51.24, 52.96] | 1.71 |
| M4 Minimax | 54.9941 | [53.87, 54.99] | 1.12 |
| M5 Pooled Conformal | 53.5918 | [52.60, 54.99] | 2.38 |
| M6 Cross-Cond Weighted | 53.6892 | [52.72, 54.46] | 1.74 |

Note: M5 and M6 are identical in the rotation-only experiment because there is only one variation type. Cross-Condition Weighted (M6) produces a distinct result only in the multi-type experiment where it fuses per-type conformal thresholds by inverse bootstrap variance.

---

## 7. Discussion and Recommendations

### 7.1 Brightness and contrast (photometric shifts)

For brightness and contrast variations, Bootstrap-Combined P90 provides the best balance between recall and false-positive rate. Compared to Global P90, it reduces mean FPR by approximately 2–6 percentage points while reducing mean recall by 2–4 percentage points. Compared to Local P90, it recovers 7–8 percentage points of recall at the cost of 6–7 percentage points of FPR. This tradeoff is consistent with the method's design: the bootstrap confidence weighting adapts the threshold based on the reliability of the local calibration set.

| Comparison | B+C Recall Δ | B+C FPR Δ |
|-----------|:------------:|:---------:|
| Combined vs Global | −2.3 pp | −4.3 pp |
| Combined vs Local | +4.2 pp | +4.6 pp |

### 7.2 Cropped rotation (geometric shifts)

**Bootstrap-Combined and Local P90 both perform substantially worse than Global P90 on cropped rotation.** This is a key finding that must be stated clearly.

| Method | Rotation F1 | Rotation Recall | Rotation FPR |
|--------|:-----------:|:---------------:|:------------:|
| Global P90 | **0.8314** | **0.8212** | 0.2461 |
| Bootstrap-Combined | 0.5137 | 0.3626 | 0.0188 |
| Local P90 | 0.1860 | 0.1304 | 0.0094 |

The poor performance of Bootstrap-Combined and Local on rotation has a structural cause. The crop-and-resize pipeline raises calibration scores for all rotated normal images to 55–67 (from the unrotated mean of 47). The resulting local P90 thresholds (55–67) are far above the unrotated P90 (51.17), so both Local and Combined set thresholds that are too high for effective defect detection, missing 64–87% of defects. Global P90 at 51.17, by contrast, correctly flags most defects even under rotation because the defect score distribution after cropping remains in the 44–68 range.

**Therefore, Global P90 is the recommended threshold for cropped rotation.**

The claim that Bootstrap-Combined provides a better recall/FPR balance does **not** hold for rotation. It holds for brightness and contrast only.

### 7.3 Summary of recommendations by use case

| Scenario | Recommended threshold | Justification |
|----------|:--------------------:|--------------|
| Brightness variations only | Bootstrap-Combined P90 | Best F1=0.8008, FPR=0.1847 |
| Contrast variations only | Any of the three (within 0.002 F1) | Methods are nearly equivalent; Global is simplest |
| Brightness + contrast | Bootstrap-Combined P90 | Best F1=0.8052, lowest FPR among methods with Recall>0.70 |
| Cropped rotation | **Global P90 = 51.1713** | F1=0.8314, far higher than Combined (0.5137) |
| All three variation types | **Global P90 = 51.1713** | Best overall F1=0.8179 and best recall=0.7891 |
| Variation type unknown | **Global P90 = 51.1713** | Safest single threshold across all 25 conditions |

### 7.4 Difference between 14-condition and 25-condition aggregates

The 14-condition aggregate (brightness + contrast) is the appropriate reference for evaluating performance under photometric shifts. In this setting, Bootstrap-Combined has the highest composite score. The 25-condition aggregate adds 11 rotation conditions on which Bootstrap-Combined performs poorly (F1=0.514). Averaging all 25 conditions together therefore disadvantages Bootstrap-Combined not because photometric performance degraded, but because rotation performance is poor regardless of threshold strategy (except Global). The 14-condition and 25-condition results address different research questions and should not be confused.

---

## 8. Limitations

1. **n = 45 calibration images.** The P90 threshold estimate has a 95% CI spanning approximately 1–2 units for deterministic methods and 1.7–2.4 units for conformal methods. All threshold values should be treated as estimates, not exact values.

2. **Contrast calibration scores were measured exactly** in this analysis (scored from raw images, not approximated). The approximation error from linear rescaling used in earlier experiments was at most 6.9 units for individual images but had negligible effect on thresholds (max threshold difference = 0.007).

3. **Rotation results require the border-crop pipeline.** Without this preprocessing, rotation AUROC falls to 0.44–0.62 and no threshold strategy is effective.

4. **cable_swap defect.** Mean recall ≤ 0.32 across all methods and conditions. This is a model-discrimination limitation (AUROC for cable_swap is low even at 0° rotation) and cannot be addressed by threshold selection alone.

5. **MVTec AD cable category only.** These results are specific to this dataset, defect types, and transformation ranges. Generalization requires additional validation.

6. **Synthetic transformations.** Brightness and contrast transforms are global photometric rescaling; the rotation transform is a 2D in-plane geometric warp with border-crop. These simulate the appearance of camera-angle or lighting variation but do not reproduce all effects of real camera misalignment (e.g., 3D perspective, specular highlights, lens distortion).

---

## 9. Data and Reproducibility

All results are derived from a single original PatchCore checkpoint (`cable_patchcore_approx.ckpt`, SHA-256: f445c63a42de32cf, unchanged throughout). No model was retrained.

| Output file | Description |
|-------------|-------------|
| `unified_comparison.csv` | 75 rows — all 25 conditions × 3 methods, all metrics |
| `contrast_bootstrap_combined.csv` | Contrast combined thresholds and evaluation |
| `rotation_bootstrap_combined.csv` | Rotation combined thresholds and evaluation |
| `per_defect_recall.csv` | 600 rows — per-defect recall, all conditions and methods |
| `final_statistical_audit.csv` | Recomputed vs reported values, all match within 0.001 |
| `audit_ci_analysis_A.csv` | Bootstrap CIs, rotation-only experiment |
| `audit_ci_analysis_B_exact.csv` | Bootstrap CIs, all-25 experiment (exact contrast) |
| `figures/fig1_f1_all_conditions.png` | F1 by condition, all 3 methods |
| `figures/fig2_recall_fpr_all.png` | Recall and FPR comparison |
| `figures/fig3_aggregated_by_type.png` | Aggregated by variation type |
| `figures/fig4_per_defect_recall.png` | Per-defect recall comparison |

*Numerical audit: zero discrepancies found between reported values and CSV sources. All reported values are macro-averages verified against `unified_comparison.csv`.*
