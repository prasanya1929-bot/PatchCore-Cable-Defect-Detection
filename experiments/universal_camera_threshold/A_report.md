# Analysis A — Universal Camera Threshold Report
## Rotation-only universal thresholds (border-crop pipeline)

### Methodology
- **Model:** cable_patchcore_approx.ckpt (original, unchanged)
- **Preprocessing:** rotate(BILINEAR, expand=False, black fill) → crop to S/(sin|θ|+cos|θ|) → resize 1024×1024 (BILINEAR)
- **Calibration:** 45 normal source images, all 11 rotation angles → 495 scores
- **Grouped bootstrap:** 5,000 resamples of 45 image IDs; all angle-scores per image travel together
- **Identity deduplication:** angle=0 represented once as global_P90/P99; excluded from non-identity local pool
- **Conformal disclaimer:** Pooled conformal is an empirical estimate (n=45 source images). Marginal over 11 angles. Not a formal per-condition conformal guarantee.

### Universal Threshold Values (P90)
             method  threshold  bootstrap_ci_lo  bootstrap_ci_hi
       1_GlobalOnly  51.171347              NaN              NaN
        2_ArithMean  52.450679              NaN              NaN
           3_Median  52.249400              NaN              NaN
          4_Minimax  54.239320              NaN              NaN
  5_PooledConformal  53.596320          52.6333           54.347
6_CrossCondWeighted  53.596320          52.6333           54.347

### Universal Threshold Values (P99)
             method  threshold  bootstrap_ci_lo  bootstrap_ci_hi
       1_GlobalOnly  55.906873              NaN              NaN
        2_ArithMean  54.941743              NaN              NaN
           3_Median  55.357796              NaN              NaN
          4_Minimax  56.123520              NaN              NaN
  5_PooledConformal  57.415000          55.9964           57.415
6_CrossCondWeighted  57.415000          55.9964           57.415

### Aggregated Performance (P90)
             method  threshold  composite  mean_f1  mean_recall  mean_fpr  worst_auroc  worst_recall  worst_fpr
       1_GlobalOnly  51.171347     0.8174   0.8314       0.8212    0.2461       0.8197        0.7391     0.4483
           3_Median  52.249400     0.8015   0.8052       0.7372    0.1473       0.8197        0.6522     0.2759
        2_ArithMean  52.450679     0.7966   0.7986       0.7223    0.1364       0.8197        0.6522     0.2414
  5_PooledConformal  53.596320     0.7605   0.7501       0.6344    0.0878       0.8197        0.5652     0.1552
6_CrossCondWeighted  53.596320     0.7605   0.7501       0.6344    0.0878       0.8197        0.5652     0.1552
          4_Minimax  54.239320     0.7268   0.7053       0.5692    0.0690       0.8197        0.5217     0.1379

### Aggregated Performance (P99)
             method  threshold  composite  mean_f1  mean_recall  mean_fpr  worst_auroc  worst_recall  worst_fpr
        2_ArithMean  54.941743     0.7040   0.6732       0.5247    0.0517       0.8197        0.4674     0.1034
           3_Median  55.357796     0.6782   0.6381       0.4842    0.0502       0.8197        0.4348     0.1034
       1_GlobalOnly  55.906873     0.6579   0.6096       0.4516    0.0455       0.8197        0.4022     0.0862
          4_Minimax  56.123520     0.6442   0.5901       0.4308    0.0439       0.8197        0.3804     0.0862
  5_PooledConformal  57.415000     0.6073   0.5311       0.3646    0.0110       0.8197        0.3152     0.0517
6_CrossCondWeighted  57.415000     0.6073   0.5311       0.3646    0.0110       0.8197        0.3152     0.0517

### Best method (P90): 1_GlobalOnly
Composite=0.8174  F1=0.8314  Recall=0.8212  FPR=0.2461  Worst-AUROC=0.8197

### Key finding
All 6 methods achieve AUROC > 0.75 at every angle when the border-crop pipeline is used.
The question is which universal threshold provides the best recall/FPR balance.
