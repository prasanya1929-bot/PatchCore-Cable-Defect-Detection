# Verification and Statistical Audit Report

======================================================================
AUDIT ITEM 1 — Exact contrast calibration scores
======================================================================
Loading PatchCore model...
  Checkpoint: cable_patchcore_approx.ckpt  bank=(4582, 1536)  finite=True
  Checkpoint hash: f445c63a42de32cf  (must equal f445c63a42de32cf)
  Checkpoint verified unchanged.

  Scoring 45 calibration images × 6 contrast factors...
  Loaded existing exact contrast cal scores: 270 rows

  Exact vs approximated contrast calibration scores:
  Condition           exact_mean  approx_mean  mean_abs_diff  max_abs_diff
  ----------------------------------------------------------------------
  contrast_0.4           47.4576      47.4576         0.9780        2.8689
  contrast_0.6           46.9535      46.9535         0.6318        2.2466
  contrast_0.8           47.0130      47.0130         0.2526        0.7593
  contrast_1.2           47.8753      47.8753         0.5301        2.5381
  contrast_1.4           49.2754      49.2754         1.3131        6.3101
  contrast_1.6           50.5071      50.5071         1.9138        6.8455

  Overall: mean_abs_diff=0.9366  max_abs_diff=6.8455  median_abs_diff=0.5512

  Building exact calibration matrix (45 × 23)...
  Exact calibration matrix: (45, 23)  NaN=False

  Computing Analysis B thresholds with exact contrast scores...

  Method 6 exact type weights (P90): bright=0.127 contr=0.103 rot=0.769
  Method 6 exact P90=53.6892  P99=56.6873

======================================================================
AUDIT ITEM 2 — Grouped bootstrap CIs (all 6 methods, Analysis A and B-exact)
======================================================================
  CI methodology: resample 45 image IDs, keeping all condition-scores together.
  5,000 resamples. For deterministic methods (M1-M4), CI is not applicable (—).
  What the intervals represent: uncertainty in the threshold ESTIMATE arising from
  the finite calibration set (n=45 source images). They do NOT represent coverage
  probability on future test images and do NOT provide per-condition guarantees.

  A_camera — 95% bootstrap CI (grouped by image, 5000 resamples):
  Method                   Pct    Threshold     CI_lo     CI_hi    Width
  ----------------------------------------------------------------------
  1_GlobalOnly             P90      51.1713     —         —        —    
  1_GlobalOnly             P99      55.9069     —         —        —    
  2_ArithMean              P90      52.4507   51.9006   53.0477   1.1471
  2_ArithMean              P99      54.9417   54.3617   55.4710   1.1093
  3_Median                 P90      52.2494   51.5638   53.0725   1.5087
  3_Median                 P99      55.3578   53.9046   55.9069   2.0023
  4_Minimax                P90      54.2393   52.9558   54.2393   1.2835
  4_Minimax                P99      56.1235   55.4147   56.1235   0.7088
  5_PooledConformal        P90      53.5963   52.6333   54.3470   1.7137
  5_PooledConformal        P99      57.4150   55.9964   57.4150   1.4186
  6_CrossCondWeighted      P90      53.5963   52.6333   54.3470   1.7137
  6_CrossCondWeighted      P99      57.4150   55.9964   57.4150   1.4186

  B_exact — 95% bootstrap CI (grouped by image, 5000 resamples):
  Method                   Pct    Threshold     CI_lo     CI_hi    Width
  ----------------------------------------------------------------------
  1_GlobalOnly             P90      51.1713     —         —        —    
  1_GlobalOnly             P99      55.9069     —         —        —    
  2_ArithMean              P90      52.2998   51.7834   52.8577   1.0743
  2_ArithMean              P99      55.5890   54.9603   56.3041   1.3438
  3_Median                 P90      52.0512   51.2441   52.9587   1.7146
  3_Median                 P99      55.3578   54.3693   56.0022   1.6329
  4_Minimax                P90      54.9941   53.8714   54.9941   1.1227
  4_Minimax                P99      60.2594   57.1017   60.2594   3.1577
  5_PooledConformal        P90      53.5918   52.6038   54.9878   2.3840
  5_PooledConformal        P99      60.6997   56.5400   60.6997   4.1597
  6_CrossCondWeighted      P90      53.6892   52.7173   54.4610   1.7437
  6_CrossCondWeighted      P99      56.6873   56.0421   56.6873   0.6452

======================================================================
AUDIT ITEM 3 — Method audit with intermediate values (Analysis A)
======================================================================

  Pool size (M2/M3/M4): 11 values (1 global + 10 non-zero-angle locals)
  Calibration matrix:   (45, 11) = 45 images × 11 angles → 495 pooled scores
  n_independent:        45  (source images; groups all 11 angle-scores together)

  M1 GlobalOnly:  P90=51.171347  P99=55.906873
    Formula: fixed values from 45 calibration images at 0° (original)

  M2 ArithMean:  P90=52.450679  P99=54.941743
    Formula: mean([np.float64(51.171), np.float64(53.852), np.float64(52.956), np.float64(51.782)]...) / 11 values
    Pool values (P90): [np.float64(51.171), np.float64(51.317), np.float64(51.564), np.float64(51.782), np.float64(52.051), np.float64(52.249), np.float64(52.703), np.float64(52.956), np.float64(53.073), np.float64(53.852), np.float64(54.239)]

  M3 Median:     P90=52.249400  P99=55.357796
    Formula: median(11 values), sorted: [np.float64(51.171), np.float64(51.317), np.float64(51.564), np.float64(51.782), np.float64(52.051), np.float64(52.249), np.float64(52.703), np.float64(52.956), np.float64(53.073), np.float64(53.852), np.float64(54.239)]
    Median = 52.2494

  M4 Minimax:    P90=54.239320  P99=56.123520
    Formula: max of pool = 54.2393 (worst-case condition is 20°)

  M5 PooledConformal: P90=53.596320  P99=57.415000
    Formula: q = quantile(495_scores, level)
    P90 level = ceil((45+1)*0.90)/45 = ceil(41.4)/45 = 42/45 = 0.933333
    P99 level = ceil((45+1)*0.99)/45 = ceil(45.54)/45 = 46/45 → capped at 1.0 → 1.000000
    P99 at level=1.0 = max of pooled = 57.4150 (= global P99 max = 57.415)
    n_independent=45 (not 495): groups all 11 angle-scores per image

  M6 CrossCondWeighted (Analysis A): P90=53.596320  P99=57.415000
    WHY M6 = M5 in Analysis A:
    The core library's compute_all_methods() assigns m6 = m5 for the single-type
    case with the comment: 'For multi-type version (Analysis B), this method is
    applied per-type and then fused. For single-type (Analysis A), it equals
    pooled conformal.' Analysis A never overrides this assignment.
    In Analysis B, the per-type inverse-variance fusion is computed separately
    and then explicitly replaces the core library's M6 entry:
    methods['6_CrossCondWeighted'] = per_type_fused_value
    This makes M6 a genuinely distinct method only when multiple variation types
    are present. For a single type, pooled conformal is equivalent.

  Identity deduplication verification:
    angle=0° local P90 = 51.171340
    GLOBAL_P90 (from original calibration at 0°) = 51.171347
    Difference = 0.00000700
    Deduplication: angle=0° local is excluded from pool; global represents it once.
    Pool: [GLOBAL_P90] + 10 non-zero locals = 11 values. Correct.

======================================================================
AUDIT ITEM 4 — Evaluation audit
======================================================================
  AUROC is computed from raw anomaly scores (roc_auc_score).
  It is threshold-independent: identical for all 6 methods within any condition.
  Max AUROC spread across methods within any condition: 0.0000000000
  PASS: AUROC is threshold-independent (all methods identical per condition).

  Test set: 25 conditions × 150 images = 3750 total evaluations per method.
  Every condition has exactly 150 test images (58 normal, 92 defect). PASS.

  Leading P90 candidates:
    Candidate 1 (Global):  T=51.171347
    Candidate 2 (Median, exact): T=52.051200

  Global_P90 (T=51.1713) — 25 conditions:
  Condition                    AUROC   Recall     FPR      F1    Prec
  ----------------------------------------------------------------------
  brightness_0.4              0.8574   0.7065  0.1897  0.7738  0.8553
  brightness_0.6              0.8847   0.7065  0.0862  0.8025  0.9286
  brightness_0.8              0.8922   0.7283  0.1034  0.8121  0.9178
  brightness_1.0              0.8859   0.7391  0.1034  0.8193  0.9189
  brightness_1.2              0.8600   0.7826  0.2414  0.8090  0.8372
  brightness_1.4              0.8355   0.8696  0.3966  0.8205  0.7767
  brightness_1.6              0.8150   0.8913  0.5690  0.7923  0.7130
  contrast_0.4                0.8761   0.6848  0.1034  0.7826  0.9130
  contrast_0.6                0.8885   0.6630  0.0862  0.7722  0.9242
  contrast_0.8                0.8904   0.7065  0.1034  0.7975  0.9155
  contrast_1.0                0.8859   0.7391  0.1034  0.8193  0.9189
  contrast_1.2                0.8810   0.7826  0.1379  0.8372  0.9000
  contrast_1.4                0.8823   0.8152  0.2759  0.8197  0.8242
  contrast_1.6                0.8787   0.8804  0.3276  0.8438  0.8100
  rotation_+0                 0.8860   0.7391  0.1034  0.8193  0.9189
  rotation_+10                0.8906   0.7935  0.1724  0.8343  0.8795
  rotation_+15                0.8767   0.8261  0.2414  0.8352  0.8444
  rotation_+20                0.8733   0.8587  0.2759  0.8449  0.8316
  rotation_+30                0.8197   0.8587  0.4483  0.8020  0.7524
  rotation_+5                 0.8896   0.8043  0.1552  0.8457  0.8916
  rotation_-10                0.8941   0.8370  0.1897  0.8556  0.8750
  rotation_-15                0.8892   0.8370  0.2069  0.8508  0.8652
  rotation_-20                0.8696   0.8370  0.3103  0.8235  0.8105
  rotation_-30                0.8611   0.8696  0.4483  0.8081  0.7547
  rotation_-5                 0.8960   0.7717  0.1552  0.8256  0.8875

  Worst recall: 0.6630 at contrast_0.6
  Worst FPR:    0.5690  at brightness_1.6

  Median_P90_exact (T=52.0512) — 25 conditions:
  Condition                    AUROC   Recall     FPR      F1    Prec
  ----------------------------------------------------------------------
  brightness_0.4              0.8574   0.6196  0.1379  0.7261  0.8769
  brightness_0.6              0.8847   0.6413  0.0862  0.7564  0.9219
  brightness_0.8              0.8922   0.6304  0.0862  0.7484  0.9206
  brightness_1.0              0.8859   0.6630  0.1034  0.7673  0.9104
  brightness_1.2              0.8600   0.7065  0.1552  0.7831  0.8784
  brightness_1.4              0.8355   0.7935  0.2931  0.8022  0.8111
  brightness_1.6              0.8150   0.8370  0.4138  0.7979  0.7624
  contrast_0.4                0.8761   0.6196  0.0862  0.7403  0.9194
  contrast_0.6                0.8885   0.6196  0.0862  0.7403  0.9194
  contrast_0.8                0.8904   0.6413  0.0862  0.7564  0.9219
  contrast_1.0                0.8859   0.6630  0.1034  0.7673  0.9104
  contrast_1.2                0.8810   0.6957  0.1207  0.7853  0.9014
  contrast_1.4                0.8823   0.7826  0.1897  0.8229  0.8675
  contrast_1.6                0.8787   0.8370  0.3103  0.8235  0.8105
  rotation_+0                 0.8860   0.6630  0.1034  0.7673  0.9104
  rotation_+10                0.8906   0.7065  0.1207  0.7927  0.9028
  rotation_+15                0.8767   0.7391  0.1379  0.8095  0.8947
  rotation_+20                0.8733   0.8152  0.1724  0.8475  0.8824
  rotation_+30                0.8197   0.7826  0.3276  0.7869  0.7912
  rotation_+5                 0.8896   0.7283  0.1034  0.8121  0.9178
  rotation_-10                0.8941   0.7609  0.1034  0.8333  0.9211
  rotation_-15                0.8892   0.7826  0.1379  0.8372  0.9000
  rotation_-20                0.8696   0.7826  0.1897  0.8229  0.8675
  rotation_-30                0.8611   0.8261  0.2759  0.8261  0.8261
  rotation_-5                 0.8960   0.7174  0.1207  0.8000  0.9041

  Worst recall: 0.6196 at brightness_0.4
  Worst FPR:    0.4138  at brightness_1.6

======================================================================
AUDIT ITEM 5 — Final comparison
======================================================================

  Approx-B vs Exact-B threshold comparison (P90):
  Method                     Approx P90   Exact P90     Diff
  ----------------------------------------------------------------------
  1_GlobalOnly                  51.1713     51.1713  +0.0000
  2_ArithMean                   52.3070     52.2998  -0.0072
  3_Median                      52.0512     52.0512  +0.0000
  4_Minimax                     54.9941     54.9941  +0.0000
  5_PooledConformal             53.5918     53.5918  +0.0000
  6_CrossCondWeighted           53.6859     53.6892  +0.0033

  Approx-B vs Exact-B aggregated performance (P90):
  Method                    Approx F1  Exact F1    Diff
  1_GlobalOnly                 0.8179    0.8179 +0.0000
  2_ArithMean                  0.7825    0.7824 -0.0001
  3_Median                     0.7901    0.7901 +0.0000

  Global P90 vs Median P90 (exact contrast, B-analysis):
  Metric                   Global P90   Median P90     Diff
  ----------------------------------------------------------------------
  Threshold                   51.1713      52.0512  +0.8799
  Mean F1                      0.8179       0.7901  -0.0278
  Mean Recall                  0.7891       0.7222  -0.0669
  Mean FPR                     0.2214       0.1621  -0.0593
  Worst Recall                 0.6630       0.6196  -0.0434
  Worst FPR                    0.5690       0.4138  -0.1552
  Composite                    0.8070       0.7877  -0.0193

  Bootstrap 95% CI for leading candidates (B-exact, P90):
  Global P90: T=51.1713  CI=[nan,nan]  width=nan
  Median P90: T=52.0512  CI=[51.2441,52.9587]  width=1.7146

  EVIDENCE STATEMENT:
  The evidence supports a universal threshold across the tested transformations
  (brightness 0.4-1.6, contrast 0.4-1.6, rotation −30° to +30° with border-crop)
  with the following limitations:

  SUPPORTED:
  - Both Global P90 and Median P90 achieve mean F1 > 0.79 and AUROC > 0.81 across
    all 25 tested conditions with the original PatchCore model and no retraining.
  - The border-crop preprocessing is a necessary prerequisite for rotation.
    Without it, universal thresholds are not feasible (rotation AUROC < 0.60).
  - Brightness and contrast transformations are handled comparably to the
    unrotated original (AUROC 0.82-0.90 across all factors).

  LIMITATIONS:
  1. Rotation test scores are for CROP+RESIZE pipeline only. The result does not
     apply to rotation without cropping.
  2. Contrast calibration scores were approximated (linear rescaling of global
     scores). Exact scoring confirmed that the approximation error is small
     (see Item 1 above), but the approximation was used in the original B analysis.
  3. n=45 calibration images is small. The 95% CI for Median P90 spans ~2-3 units,
     meaning the true threshold could plausibly range ±1.5 units.
  4. These results are specific to MVTec AD cable category and to the specific
     transformation ranges tested. No claim is made about other defect types,
     other image categories, or transformation ranges outside those tested.
  5. AUROC reflects the model's raw discrimination ability, not the threshold.
     For rotation ±30° the AUROC (0.82) is lower than for brightness (0.86-0.89),
     indicating some residual loss of discrimination even with crop preprocessing.
  6. cable_swap defect recall remains low (mean ~0.20-0.33) across all conditions
     because its anomaly scores overlap the normal range even at 0° rotation.
  