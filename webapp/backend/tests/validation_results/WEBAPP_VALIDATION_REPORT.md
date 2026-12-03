# Web Application Validation Report

====================================================================
WEBAPP VALIDATION — Phase 2 Audit
====================================================================
Checkpoint: cable_patchcore_approx.ckpt  (122.0 MB)
Model loaded. Memory bank: (4582, 1536)  finite=True

[STEP 2A] Score comparison: webapp vs Python calibration CSV
--------------------------------------------------------------------
Calibration images found locally: 45/45
  003.png  csv=45.0757  webapp=45.0756  diff=0.000038
  007.png  csv=45.2121  webapp=45.2122  diff=0.000080
  008.png  csv=45.8626  webapp=45.8626  diff=0.000008
  020.png  csv=51.6519  webapp=51.6519  diff=0.000004
  024.png  csv=46.1526  webapp=46.1526  diff=0.000004

  max_diff=0.000103  mean_diff=0.00003026  n=45
  PASS: webapp scores match calibration CSV to <0.01 on all tested images.

[STEP 2B] Preprocessing pipeline — raw vs pre_processor comparison
--------------------------------------------------------------------
  Size            Raw score  PreProc score       Diff Notes
  --------------------------------------------------------------------
  (64, 64)          62.2658        55.4585     6.8073  
  (128, 128)        58.2327        55.4585     2.7742  
  (224, 224)        59.4529        55.4585     3.9944  app.py uses this (raw)
  (512, 512)        61.1010        55.4585     5.6426  
  (1024, 1024)      61.1010        55.4585     5.6426  

  Saved: preprocessing_comparison.csv
  FINDING: Pre-processor shifts scores ~6 units above raw.
  app.py correctly uses the RAW pipeline — matches calibration CSV.

[STEP 2C] Threshold value cross-check
--------------------------------------------------------------------
  From calibration CSV:  P90=51.171347  P99=55.906873
  In app.py:             P90=51.171       P99=55.907
  Match P90: True
  Match P99: True

[STEP 3] Score image variations using webapp pipeline
--------------------------------------------------------------------
  Source image: 003.png
  Original score: 45.0756

  Brightness variations (factor 0.4-1.6):
  Factor      Score  Verdict  vs original
  0.4       45.2782     PASS      +0.2026
  0.6       45.0349     PASS      -0.0407
  0.8       44.9931     PASS      -0.0825
  1.0       45.0756     PASS      +0.0000
  1.2       45.6415     PASS      +0.5659
  1.4       47.1899     PASS      +2.1143
  1.6       49.4598     PASS      +4.3842

  Contrast variations (factor 0.4-1.6):
  Factor      Score  Verdict  vs original
  0.4       44.9925     PASS      -0.0832
  0.6       44.7578     PASS      -0.3178
  0.8       44.6968     PASS      -0.3788
  1.0       45.0756     PASS      +0.0000
  1.2       45.2833     PASS      +0.2077
  1.4       45.3662     PASS      +0.2906
  1.6       46.0881     PASS      +1.0124

  Rotation variations (-30 to +30 deg):
  Angle       Score  Verdict  vs original
  -30       66.2479   DEFECT     +21.1723
  -20       63.7640   DEFECT     +18.6883
  -15       63.6006   DEFECT     +18.5250
  -10       62.4933   DEFECT     +17.4177
  -5        58.7317   DEFECT     +13.6561
  +0        45.0756     PASS      +0.0000
  +5        58.9446   DEFECT     +13.8690
  +10       63.0637   DEFECT     +17.9880
  +15       64.3447   DEFECT     +19.2690
  +20       64.1782   DEFECT     +19.1025
  +30       65.0253   DEFECT     +19.9497

  Saved: variation_scores.csv

[STEP 4] Backend vs research pipeline — existing CSV comparison
--------------------------------------------------------------------
  Test CSV: 150 images  (normal=58  defect=92)

  Recomputed metrics from cable_test_150_scores.csv:
threshold_label  threshold  TP  FP  TN  FN  Precision  Recall     F1    FPR  AUROC
            P90     51.171  68   6  52  24     0.9189  0.7391 0.8193 0.1034 0.8861
            P99     55.907  37   2  56  55     0.9487  0.4022 0.5649 0.0345 0.8861

  Verification vs README documented values:
  PASS: All TP/FP/TN/FN values match README exactly.
  Saved: test_150_metrics_recomputed.csv

[STEP 5A] Brightness condition performance (from research CSVs)
--------------------------------------------------------------------

  Brightness P90 metrics:
 factor  threshold  AUROC  Recall    FPR     F1  TP  FP  TN  FN
    0.4     51.171 0.8574  0.7065 0.1897 0.7738  65  11  47  27
    0.6     51.171 0.8847  0.7065 0.0862 0.8025  65   5  53  27
    0.8     51.171 0.8922  0.7283 0.1034 0.8121  67   6  52  25
    1.0     51.171 0.8859  0.7391 0.1034 0.8193  68   6  52  24
    1.2     51.171 0.8600  0.7826 0.2414 0.8090  72  14  44  20
    1.4     51.171 0.8355  0.8696 0.3966 0.8205  80  23  35  12
    1.6     51.171 0.8150  0.8913 0.5690 0.7923  82  33  25  10

  Brightness P99 metrics:
 factor  threshold  AUROC  Recall    FPR     F1  TP  FP  TN  FN
    0.4     55.907 0.8574  0.4348 0.0000 0.6061  40   0  58  52
    0.6     55.907 0.8847  0.4022 0.0000 0.5736  37   0  58  55
    0.8     55.907 0.8922  0.3913 0.0172 0.5581  36   1  57  56
    1.0     55.907 0.8859  0.4022 0.0345 0.5649  37   2  56  55
    1.2     55.907 0.8600  0.3913 0.0517 0.5496  36   3  55  56
    1.4     55.907 0.8355  0.4239 0.0690 0.5778  39   4  54  53
    1.6     55.907 0.8150  0.4783 0.0690 0.6286  44   4  54  48
  Saved: brightness_performance.csv

[STEP 5B] Contrast condition performance
--------------------------------------------------------------------

  Contrast P90 metrics:
 factor  threshold  AUROC  Recall    FPR     F1  TP  FP  TN  FN
    0.4     51.171 0.8761  0.6848 0.1034 0.7826  63   6  52  29
    0.6     51.171 0.8885  0.6630 0.0862 0.7722  61   5  53  31
    0.8     51.171 0.8904  0.7065 0.1034 0.7975  65   6  52  27
    1.0     51.171 0.8859  0.7391 0.1034 0.8193  68   6  52  24
    1.2     51.171 0.8810  0.7826 0.1379 0.8372  72   8  50  20
    1.4     51.171 0.8823  0.8152 0.2759 0.8197  75  16  42  17
    1.6     51.171 0.8787  0.8804 0.3276 0.8438  81  19  39  11
  Saved: contrast_performance.csv

[STEP 5C] Rotation performance
--------------------------------------------------------------------

  Rotation P90 metrics:
 angle  threshold  AUROC  Recall    FPR     F1  TP  FP  TN  FN
   -30     51.171 0.6199  1.0000 1.0000 0.7603  92  58   0   0
   -20     51.171 0.4502  1.0000 1.0000 0.7603  92  58   0   0
   -15     51.171 0.4631  1.0000 1.0000 0.7603  92  58   0   0
   -10     51.171 0.4908  1.0000 1.0000 0.7603  92  58   0   0
    -5     51.171 0.5740  1.0000 1.0000 0.7603  92  58   0   0
     0     51.171 0.8861  0.7391 0.1034 0.8193  68   6  52  24
     5     51.171 0.6057  1.0000 1.0000 0.7603  92  58   0   0
    10     51.171 0.4363  1.0000 1.0000 0.7603  92  58   0   0
    15     51.171 0.4732  1.0000 1.0000 0.7603  92  58   0   0
    20     51.171 0.5346  1.0000 1.0000 0.7603  92  58   0   0
    30     51.171 0.5538  1.0000 1.0000 0.7603  92  58   0   0
  Saved: rotation_performance.csv

[STEP 6] UI capability checklist (static analysis)
--------------------------------------------------------------------
  Feature                                    Status
  --------------------------------------------------------------------
  Image upload (file input)                    PASS
  Drag-and-drop upload                         PASS
  Image preview                                PASS
  Anomaly score display                        PASS
  Threshold display                            PASS
  Normal/PASS verdict display                  PASS
  DEFECT verdict display                       PASS
  Provisional warning display                  PASS
  Loading spinner                              PASS
  Error handling (try/catch)                   PASS
  413/corrupt image error handling             PASS
  Clear/reset button                           PASS
  Accepts PNG                                  PASS
  Accepts JPG                                  PASS
  Accepts BMP/TIFF                             PASS
  Health check on load                         PASS
  CORS-free (same-origin call)                 PASS
  Anomaly heatmap/localization                 FAIL
  Response time display                        FAIL

  Checks passed: 17/19
  Failed checks:
    - Anomaly heatmap/localization
    - Response time display

====================================================================
IDENTIFIED ISSUES AND RECOMMENDATIONS
====================================================================

  [MISSING] Anomaly localization / heatmap
    The UI shows only a scalar anomaly score. No pixel-level heatmap or localization is implemented. The /inspect endpoint returns only pred_score. PatchCore's anomaly map (per-patch scores) is computed internally but not returned or rendered. Required for production defect inspection.

  [MISSING] Response time display
    The UI has no inference latency display. Users see a spinner but no ms/s counter.

  [MISSING] Threshold selector in UI
    The UI always uses P99=55.907. P90=51.171 is not selectable. Research shows P90 gives significantly better recall (0.74 vs 0.40). Adding a threshold toggle would make the app more useful for testing.

  [WARNING] Active threshold is P99 (high precision, low recall)
    P99=55.907 misses 55 of 92 defects. For inspection purposes P90=51.171 is likely more appropriate. This should be a configuration choice.

  [WARNING] Rotation robustness not implemented
    At angles >=10 degrees PatchCore AUROC falls to 0.44. No rotation normalization or augmentation is applied before scoring. The webapp gives meaningless results on rotated cable images.

  [WARNING] Hardcoded API_BASE = localhost:5000
    The frontend hardcodes localhost:5000. Deployment requires editing the HTML.

  [INFO] No HTTPS / CORS configuration
    Flask runs in debug=False but has no CORS headers. Cross-origin requests from a production frontend domain will fail.

  [INFO] No rate limiting or authentication
    The /inspect endpoint accepts unlimited uploads. Not a concern for local testing but required before any public deployment.

  [INFO] 10 MB upload limit set in app.py
    MAX_CONTENT_LENGTH = 10 MB is appropriate for cable images (~1-2 MB each).