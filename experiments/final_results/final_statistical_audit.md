# Final Statistical Audit Report

======================================================================
FINAL STATISTICAL CONSISTENCY AUDIT
Source: experiments/final_results/unified_comparison.csv
        experiments/final_results/per_defect_recall.csv
======================================================================

SECTION 1 — Aggregation Method
----------------------------------------------------------------------

Macro-average: mean of per-condition metrics (each condition weighted equally).
  Used in the report and all CSVs.
  Example: mean F1 across 7 brightness conditions.
  Advantage: each condition counts equally regardless of class balance.

Pooled: sum TP/FP/TN/FN across all conditions, then recompute metrics.
  Each individual test image counts equally.
  Since every condition has identical class balance (58 normal, 92 defect),
  macro-average and pooled RECALL and FPR are ALWAYS identical.
  Pooled F1 may differ slightly from macro F1 because F1 is a harmonic mean.

SECTION 2 — Overall (25 conditions) Aggregated Metrics
----------------------------------------------------------------------

Metric                    Method                   Computed   Reported    Match     Diff
  ----------------------------------------------------------------------
  F1 (macro)                global                     0.8179     0.8179       OK   0.0000
  Recall (macro)            global                     0.7891     0.7891       OK   0.0000
  FPR (macro)               global                     0.2214     0.2214       OK   0.0000
  AUROC (macro)             global                     0.8744     0.8744       OK   0.0000
  Worst Recall              global                     0.6630     0.6630       OK   0.0000
  Worst FPR                 global                     0.5690     0.5690       OK   0.0000
  Composite (computed)      global                     0.8070
  F1 (pooled)               global                     0.8183 (not in report)
  AUROC spread              global                 0.0000000000  (threshold-independent: YES)

  F1 (macro)                local                      0.5234     0.5234       OK   0.0000
  Recall (macro)            local                      0.4491     0.4491       OK   0.0000
  FPR (macro)               local                      0.0676     0.0676       OK   0.0000
  AUROC (macro)             local                      0.8744     0.8744       OK   0.0000
  Worst Recall              local                      0.0000     0.0000       OK   0.0000
  Worst FPR                 local                      0.1897     0.1900       OK   0.0003
  Composite (computed)      local                      0.6180
  F1 (pooled)               local                      0.6022 (not in report)
  AUROC spread              local                  0.0000000000  (threshold-independent: YES)

  F1 (macro)                bootstrap_combined         0.6769     0.6769       OK   0.0000
  Recall (macro)            bootstrap_combined         0.5748     0.5748       OK   0.0000
  FPR (macro)               bootstrap_combined         0.0972     0.0972       OK   0.0000
  AUROC (macro)             bootstrap_combined         0.8744     0.8744       OK   0.0000
  Worst Recall              bootstrap_combined         0.1630     0.1630       OK   0.0000
  Worst FPR                 bootstrap_combined         0.3448     0.3450       OK   0.0002
  Composite (computed)      bootstrap_combined         0.7112
  F1 (pooled)               bootstrap_combined         0.7026 (not in report)
  AUROC spread              bootstrap_combined     0.0000000000  (threshold-independent: YES)

SECTION 3 — By Variation Type (Section 4 of report)
----------------------------------------------------------------------

Subset               Method                 Metric     Computed   Reported    Match
  ----------------------------------------------------------------------
  brightness/global                          F1           0.8042     0.8042       OK
  brightness/global                          Recall       0.7748     0.7748       OK
  brightness/global                          FPR          0.2414     0.2414       OK
  brightness/local                           F1           0.7689     0.7689       OK
  brightness/local                           Recall       0.6739     0.6739       OK
  brightness/local                           FPR          0.1182     0.1182       OK
  brightness/bootstrap_combined              F1           0.8008     0.8008       OK
  brightness/bootstrap_combined              Recall       0.7453     0.7453       OK
  brightness/bootstrap_combined              FPR          0.1847     0.1847       OK
  contrast/global                            F1           0.8103     0.8103       OK
  contrast/global                            Recall       0.7531     0.7531       OK
  contrast/global                            FPR          0.1625     0.1625       OK
  contrast/local                             F1           0.8083     0.8083       OK
  contrast/local                             Recall       0.7251     0.7251       OK
  contrast/local                             FPR          0.1083     0.1083       OK
  contrast/bootstrap_combined                F1           0.8096     0.8096       OK
  contrast/bootstrap_combined                Recall       0.7376     0.7376       OK
  contrast/bootstrap_combined                FPR          0.1330     0.1330       OK
  rotation/global                            F1           0.8314     0.8314       OK
  rotation/global                            Recall       0.8212     0.8212       OK
  rotation/global                            FPR          0.2461     0.2461       OK
  rotation/local                             F1           0.1860     0.1860       OK
  rotation/local                             Recall       0.1304     0.1304       OK
  rotation/local                             FPR          0.0094     0.0094       OK
  rotation/bootstrap_combined                F1           0.5137     0.5137       OK
  rotation/bootstrap_combined                Recall       0.3626     0.3626       OK
  rotation/bootstrap_combined                FPR          0.0188     0.0188       OK

SECTION 4 — Claim Verification
----------------------------------------------------------------------

Claim: Bootstrap-Combined provides best recall/FPR balance for brightness+contrast
  (defined as: lower FPR than Global AND higher recall than Local)

  brightness:
    FPR:    Global=0.2414  Local=0.1182  Combined=0.1847
    Recall: Global=0.7748  Local=0.6739  Combined=0.7453
    Combined FPR < Global FPR: True  OK
    Combined Recall > Local Recall: True  OK
  contrast:
    FPR:    Global=0.1625  Local=0.1083  Combined=0.1330
    Recall: Global=0.7531  Local=0.7251  Combined=0.7376
    Combined FPR < Global FPR: True  OK
    Combined Recall > Local Recall: True  OK

  brightness+contrast (14 conditions combined):
    FPR:    Global=0.2020  Local=0.1133  Combined=0.1589
    Recall: Global=0.7640  Local=0.6995  Combined=0.7415
    Claim holds for B+C combined: FPR(True) AND Recall(True)

SECTION 5 — Rotation F1 and Worst-Case Values
----------------------------------------------------------------------
  rotation/global                 F1       computed=0.8314  reported=0.8314  OK
  rotation/global                 Recall   computed=0.8212  reported=0.8212  OK
  rotation/global                 FPR      computed=0.2461  reported=0.2461  OK
    worst_recall=0.7391  worst_fpr=0.4483
  rotation/local                  F1       computed=0.1860  reported=0.1860  OK
  rotation/local                  Recall   computed=0.1304  reported=0.1304  OK
  rotation/local                  FPR      computed=0.0094  reported=0.0094  OK
    worst_recall=0.0  worst_fpr=0.1034
  rotation/bootstrap_combined     F1       computed=0.5137  reported=0.5137  OK
  rotation/bootstrap_combined     Recall   computed=0.3626  reported=0.3626  OK
  rotation/bootstrap_combined     FPR      computed=0.0188  reported=0.0188  OK
    worst_recall=0.163  worst_fpr=0.1034

SECTION 6 — Brightness-only, Contrast-only, B+C combined, All-25 comparison
----------------------------------------------------------------------

Subset                     Method                      F1  Recall     FPR    Prec    Spec  Composite
  ----------------------------------------------------------------------
  brightness_7               global                  0.8042  0.7748  0.2414  0.8496  0.7586     0.7920
  brightness_7               local                   0.7689  0.6739  0.1182  0.9000  0.8818     0.7722
  brightness_7               bootstrap_combined      0.8008  0.7453  0.1847  0.8698  0.8153     0.7931
  contrast_7                 global                  0.8103  0.7531  0.1625  0.8865  0.8375     0.8059
  contrast_7                 local                   0.8083  0.7251  0.1083  0.9142  0.8917     0.8075
  contrast_7                 bootstrap_combined      0.8096  0.7376  0.1330  0.8989  0.8670     0.8069
  brightness+contrast_14     global                  0.8073  0.7640  0.2020  0.8681  0.7980     0.7990
  brightness+contrast_14     local                   0.7886  0.6995  0.1133  0.9071  0.8867     0.7899
  brightness+contrast_14     bootstrap_combined      0.8052  0.7415  0.1589  0.8844  0.8411     0.8000
  rotation_11                global                  0.8314  0.8212  0.2461  0.8465  0.7539     0.8174
  rotation_11                local                   0.1860  0.1304  0.0094  0.9017  0.9906     0.3993
  rotation_11                bootstrap_combined      0.5137  0.3626  0.0188  0.9789  0.9812     0.5982
  all_25                     global                  0.8179  0.7891  0.2214  0.8586  0.7786     0.8070
  all_25                     local                   0.5234  0.4491  0.0676  0.9047  0.9324     0.6180
  all_25                     bootstrap_combined      0.6769  0.5748  0.0972  0.9260  0.9028     0.7112

SECTION 7 — Per-Defect Recall Verification
----------------------------------------------------------------------
Method: mean recall per defect_type per method, averaged across all 25 conditions.
Image weighting: each condition weighted equally (macro-average over conditions).
Within condition, recall = detected / n for that defect type.

Method                 Defect                       Computed   Reported    Match
  ----------------------------------------------------------------------
  global                 bent_wire                      1.0000     1.0000       OK
  global                 cable_swap                     0.3200     0.3200       OK
  global                 combined                       0.9346     0.9350       OK
  global                 cut_inner_insulation           0.6400     0.6400       OK
  global                 cut_outer_insulation           0.7480     0.7480       OK
  global                 missing_cable                  0.9933     0.9930       OK
  global                 missing_wire                   0.8520     0.8520       OK
  global                 poke_insulation                0.8600     0.8600       OK
  local                  bent_wire                      0.6738     0.6740       OK
  local                  cable_swap                     0.1367     0.1370       OK
  local                  combined                       0.5636     0.5640       OK
  local                  cut_inner_insulation           0.2600     0.2600       OK
  local                  cut_outer_insulation           0.4280     0.4280       OK
  local                  missing_cable                  0.6367     0.6370       OK
  local                  missing_wire                   0.4440     0.4440       OK
  local                  poke_insulation                0.4720     0.4720       OK
  bootstrap_combined     bent_wire                      0.8585     0.8580       OK
  bootstrap_combined     cable_swap                     0.1800     0.1800       OK
  bootstrap_combined     combined                       0.7382     0.7380       OK
  bootstrap_combined     cut_inner_insulation           0.3314     0.3310       OK
  bootstrap_combined     cut_outer_insulation           0.4560     0.4560       OK
  bootstrap_combined     missing_cable                  0.9700     0.9700       OK
  bootstrap_combined     missing_wire                   0.4840     0.4840       OK
  bootstrap_combined     poke_insulation                0.5760     0.5760       OK

SECTION 8 — AUROC Threshold-Independence Verification
----------------------------------------------------------------------
  Max AUROC spread across methods within any condition: 0.0000000000
  AUROC is threshold-independent: YES

======================================================================
ERRORS FOUND: 0
======================================================================
  None — all computed values match reported values within tolerance 0.001

======================================================================
FINAL AUDIT VERDICT
======================================================================

Recommendation check (all 25 conditions):
  Combined recall (0.5748) > Local recall (0.4491): True
  Combined FPR (0.0972) < Global FPR (0.2214): True
  Combined F1 (0.6769) > Local F1 (0.5234): True

Rotation note: Global is the BEST method on rotation (F1=0.8314 >> Combined=0.5137).
The report's recommendation to use Bootstrap-Combined 'when variation type is known'
is qualified but the main recommendation paragraph does not prominently flag
that Combined is substantially worse than Global on rotation.

NUMERICAL ACCURACY: PASS (all values match within 0.001)

MATERIAL ISSUES REQUIRING CORRECTION BEFORE SUBMISSION:

  ISSUE 1 (Material): The recommendation in Section 7 states Bootstrap-Combined
  should be used for 'better recall/FPR balance'. This is true for brightness and
  contrast but FALSE for rotation. On rotation, Global P90 achieves F1=0.831 vs
  Combined=0.514. The report does mention this in Section 6.1 but the main
  recommendation paragraph does not reflect it clearly enough for academic submission.

  ISSUE 2 (Minor): M1-M4 bootstrap CIs are reported as NaN in A_universal_thresholds.csv.
  These were computed in the audit (audit_ci_analysis_A.csv) but not merged back.
  For submission, the threshold table should reference or include these CIs.

  ISSUE 3 (Transparency): The report states 'Bootstrap-Combined reduces FPR compared
  to Global while maintaining recall better than Local' (Section 6.1). Computed numbers:
    B+C (14 cond): Combined recall (0.7415) > Local (0.6995): True ← TRUE
    B+C (14 cond): Combined FPR (0.1589) < Global (0.2020): True ← TRUE
    But rotation:  Combined recall (0.5748 all 25) vs local rotation (0.1304): Combined IS higher — but only because rotation local is catastrophically low (0.130).
  This should be explained more carefully in the report.

VERDICT: NOT SUBMISSION-READY

If Issues 1–3 are corrected in the report text (not in the CSVs/data), the
numerical results are accurate and the experiments are complete.