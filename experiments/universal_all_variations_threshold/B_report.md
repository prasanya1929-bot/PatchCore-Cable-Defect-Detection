# Analysis B — Universal Threshold Across All Variations

## Methodology
- **Model:** cable_patchcore_approx.ckpt (original, unchanged)
- **Conditions:** 7 brightness + 7 contrast + 11 rotation (crop) = 25 total
- **Identity deduplication:** brightness_1.0 = contrast_1.0 = rotation_0° = global; counted once
- **Calibration:** 45 normal source images × 23 unique non-identity conditions
- **Contrast calibration disclaimer:** APPROXIMATED by linear rescaling (see module docstring). NOT exact measurements.
- **Grouped bootstrap:** 5,000 resamples of 45 image IDs; all condition-scores per image travel together
- **Test scores:** brightness/contrast from appearance_shift_v1/scores/; rotation from border_crop_scores.csv (score_crop only)

## Universal Threshold Values (P90)
             method  threshold  bootstrap_ci_lo  bootstrap_ci_hi
       1_GlobalOnly  51.171347              NaN              NaN
        2_ArithMean  52.307034              NaN              NaN
           3_Median  52.051200              NaN              NaN
          4_Minimax  54.994091              NaN              NaN
  5_PooledConformal  53.591807          52.5361          54.9439
6_CrossCondWeighted  53.685926          52.6829          54.4770

## Universal Threshold Values (P99)
             method  threshold  bootstrap_ci_lo  bootstrap_ci_hi
       1_GlobalOnly  55.906873              NaN              NaN
        2_ArithMean  55.742852              NaN              NaN
           3_Median  55.364152              NaN              NaN
          4_Minimax  60.259352              NaN              NaN
  5_PooledConformal  60.925184          57.3909          60.9252
6_CrossCondWeighted  56.666530          56.0502          56.6665

## Aggregated Performance — All 25 conditions (P90)
             method  threshold  composite  mean_f1  mean_recall  mean_fpr  worst_auroc  worst_recall  worst_fpr
       1_GlobalOnly  51.171347     0.8070   0.8179       0.7891    0.2214        0.815        0.6630     0.5690
           3_Median  52.051200     0.7877   0.7901       0.7222    0.1621        0.815        0.6196     0.4138
        2_ArithMean  52.307034     0.7824   0.7825       0.7048    0.1476        0.815        0.6087     0.3448
  5_PooledConformal  53.591807     0.7441   0.7288       0.6078    0.0862        0.815        0.4783     0.2241
6_CrossCondWeighted  53.685926     0.7411   0.7245       0.6000    0.0807        0.815        0.4783     0.2069
          4_Minimax  54.994091     0.6895   0.6534       0.5030    0.0510        0.815        0.4022     0.1034

## Best method P90: 1_GlobalOnly
Composite=0.8070  F1=0.8179  Recall=0.7891  FPR=0.2214
