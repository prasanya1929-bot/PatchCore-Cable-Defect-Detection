# End-to-End Integration Verification Report

**Date:** 2026-12-03 21:20:42

====================================================================
END-TO-END INTEGRATION VERIFICATION
====================================================================
Original app:  http://localhost:5000
Research app:  http://localhost:5001
Checkpoint:    cable_patchcore_approx.ckpt  hash=f445c63a42de32cf

====================================================================
SECTION 1 — Server health
====================================================================
Port 5000 status=ok model_ready=True load=checkpoint
Port 5001 status=ok model_ready=True thresh_ok=True n=24
  OK: Port 5000 model ready
  OK: Port 5001 model ready
  OK: Port 5001 threshold config OK — 24 entries
  OK: All 24 threshold entries loaded
  OK: original_app_unchanged=True confirmed

====================================================================
SECTION 2 — Checkpoint integrity
====================================================================
Port 5000 P90=51.171347  P99=55.906873
  OK: Port 5000 P90=51.1713 (matches research)
Port 5001 Global P90=51.171347
  OK: Port 5001 Global P90=51.1713 matches research CSV

====================================================================
SECTION 3 — All 24 threshold values vs verified CSVs
====================================================================
  24/24 threshold values match verified CSVs exactly
  OK: All 24 threshold values verified

====================================================================
SECTION 4 — Real image scoring
====================================================================
  003.png (normal cal) port5000 score=45.0756 verdict=PASS
  003.png (normal cal) port5001 score=45.0756 verdict=PASS
  OK: 003.png: both apps agree on score (diff=0.000000)
  OK: 003.png: PASS on port 5000 (Global P90)
  OK: 003.png: PASS on port 5001 (Global P90)
  bent_wire/000.png port5000 score=58.4099 verdict=DEFECT
  bent_wire/000.png port5001 score=58.4099 verdict=DEFECT
  OK: bent_wire: both apps agree (diff=0.000000)
  OK: bent_wire: DEFECT on port 5000
  OK: bent_wire: DEFECT on port 5001
  cable_swap/000.png score=47.2413 verdict=PASS
  (Expected: low recall ~32%; actual verdict documents known limitation)
  OK: cable_swap scored and returned valid response (score=47.2413)
  OK: Port 5000 idempotent (same score on two calls)

====================================================================
SECTION 5 — P90/P99 selection
====================================================================
  P90 threshold=51.1713  P99 threshold=55.9069
  OK: P90 returns 51.1713
  OK: P99 returns 55.9069
  OK: P90 label correct
  OK: P99 label correct
  Minimax P90=54.9941  P99=60.2594
  bent_wire at Minimax P90: verdict=DEFECT
  bent_wire at Minimax P99: verdict=PASS
  OK: Minimax P90 all_25 = 54.9941

====================================================================
SECTION 6 — Scope selection (rotation_only vs all_25)
====================================================================
  ArithMean P90 rotation_only=52.4507  all_25=52.2998
  OK: ArithMean P90 rotation_only = 52.4507
  OK: ArithMean P90 all_25 = 52.2998
  OK: threshold_scope field correct in API response

====================================================================
SECTION 7 — Confidence interval display
====================================================================
  Median P90: CI=[51.2441,52.9587] width=1.7146
  Global P90: CI lo=None  hi=None
  OK: Median P90 CI_lo=51.2441 (expected ~51.24)
  OK: Median P90 CI_hi=52.9587 (expected ~52.96)
  OK: Global P90 CI is None (correct — fixed value)

====================================================================
SECTION 8 — Recommendation messages
====================================================================
  OK: Recommend rotation → 1_GlobalOnly
  OK: Recommend unknown → 1_GlobalOnly
  OK: Recommend brightness → 3_Median
  OK: Recommend contrast → 3_Median
  OK: Recommend brightness_contrast → 3_Median

====================================================================
SECTION 9 — Rotation preprocessing
====================================================================
  0° score: 5000=45.0756  5001=45.0756  diff=0.000000
  OK: 0° research score == original app score (diff<0.01)
  OK: rotation_applied=False at 0°
  20° with crop: score=47.1696  rotation_applied=True
  OK: rotation_applied=True at 20°
  OK: 20° crop score=47.1696 in expected range (<60)
  OK: preprocessing_note describes border-crop at 20°
  Expected crop side at 20° for 1024px image: 798
  OK: Crop side formula: 1024/1.2817 = 798

====================================================================
SECTION 10 — Heatmap and overlay
====================================================================
  Heatmap: format=PNG mode=RGB size=(1024, 1024)
  OK: Heatmap is valid PNG
  OK: Heatmap dimensions match input ((1024, 1024))
  OK: Overlay is valid PNG
  OK: Port 5000 also returns heatmap

====================================================================
SECTION 11 — All-method verdicts returned in one response
====================================================================
  all_method_verdicts has 6 methods
  OK: all_method_verdicts contains all 6 methods
    1_GlobalOnly: T=51.1713  verdict=DEFECT
    2_ArithMean: T=52.2998  verdict=DEFECT
    3_Median: T=52.0512  verdict=DEFECT
    4_Minimax: T=54.9941  verdict=DEFECT
    5_PooledConformal: T=53.5918  verdict=DEFECT
    6_CrossCondWeighted: T=53.6892  verdict=DEFECT
  OK: bent_wire is DEFECT for all 6 methods at P90 all_25

====================================================================
SECTION 12 — Original app unchanged
====================================================================
  OK: Port 5000 score unchanged: 45.0756 (same as before research app)
  OK: Port 5000 verdict unchanged: PASS
  OK: Port 5000 threshold unchanged: 51.171347

====================================================================
SECTION 13 — Error handling
====================================================================
  OK: Invalid method returns error: Invalid method. Valid: ['1_GlobalOnly', '2_ArithMean', '3_Median', '4_Minimax', '5_PooledConformal', '6_CrossCondWeighted']
  OK: Corrupt image returns 422

====================================================================
SECTION 14 — Automated test suites
====================================================================
  Original tests: 88 passed, 2 warnings in 52.46s
  OK: 88/88 original tests pass
  Research tests: 58 passed, 2 warnings, 24 subtests passed in 54.72s
  OK: 58/58 research tests pass

====================================================================
SUMMARY
====================================================================
  Failures: 0
  ALL CHECKS PASSED

  VERDICT: READY FOR FINAL SIGN-OFF