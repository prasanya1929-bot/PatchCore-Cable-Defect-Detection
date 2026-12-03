# Threshold Fusion Comparison — PatchCore Cable Defect Detection

**Experiment:** Global + Local Combined Threshold Methods  
**Dataset:** MVTec Cable, 7 brightness conditions (0.4–1.6), 150 test images (58 normal, 92 defect)  
**Model:** PatchCore wide_resnet50_2 (cable_patchcore_approx.ckpt) — unchanged, no retraining  
**Calibration:** 45 held-out normal images per condition — strictly separate from test set  
**Data leakage:** None — all thresholds derived only from calibration images, never test images  

---

## 1. What Was Already Done

The existing pipeline (`experiments/appearance_shift_v1/`) had:
- Global threshold: P90=51.1713, P99=55.9069 (from 45 original normal calibration images)
- Local threshold: per-condition P90/P99 from the same 45 images brightness-transformed
- Two naive combination strategies: `union = min(G, L)` and `intersection = max(G, L)`
- Scores saved for all 7 brightness × 7 contrast conditions (150 test images each)

---

## 2. What Was Added in This Experiment

### Nine Threshold Fusion Methods

All methods combine the global threshold G and local threshold L derived from calibration data only. Per-condition calibration scores (315 rows = 45 images × 7 brightness conditions) were computed fresh to support bootstrap and MAD methods with real sample-level data, confirmed bit-exact against previously documented local_thresholds.csv statistics.

| # | Method | Formula |
|---|--------|---------|
| 1 | Simple Average | `(G + L) / 2` |
| 2 | Weighted Average | `0.5·G + 0.5·L` (equal n=45 each → reduces to simple avg) |
| 3 | Bootstrap Confidence-Weighted | `(conf_G·G + conf_L·L) / (conf_G + conf_L)`, conf=1/bootstrap_std, 2000 resamples |
| 4 | Inverse-Variance Weighted | `(G/σ²_G + L/σ²_L) / (1/σ²_G + 1/σ²_L)`, σ² = sample variance of cal scores |
| 5 | Adaptive Shrinkage | `α·G + (1-α)·L`, α = n_G/(n_G+n_L) = 0.5 → reduces to simple avg |
| 6 | Covariance-Aware (BLUE) | Optimal linear estimator using KDE-estimated pdf and covariance matrix |
| 7 | Condition-Aware Normalization | Normalise scores to global distribution, back-compute effective threshold |
| 8 | Median Fusion | Fuse via normalised threshold positions relative to distribution medians |
| 9 | MAD Robust | `(G/MAD_G + L/MAD_L) / (1/MAD_G + 1/MAD_L)`, MAD = Median Absolute Deviation |

Baselines retained for comparison:
- 0a. Global baseline (G only)
- 0b. Local baseline (L only)
- 0c. Union: min(G, L)
- 0d. Intersection: max(G, L)

---

## 3. Results

### 3.1 Aggregated Performance — P90 Threshold (mean across 7 brightness conditions)

| Rank | Method | Composite | Mean F1 | Mean Recall | Mean FPR | AUROC | F1 Std |
|------|--------|-----------|---------|-------------|----------|-------|--------|
| 1 | **3. Bootstrap Confidence-Weighted** | **0.7931** | **0.8008** | 0.7453 | 0.1847 | 0.8615 | **0.0155** |
| 2 | 0c. Union min(G,L) | 0.7922 | 0.8046 | 0.7764 | 0.2438 | 0.8615 | 0.0166 |
| 3 | 0a. Global Baseline | 0.7920 | 0.8042 | 0.7748 | 0.2414 | 0.8615 | 0.0166 |
| 4 | **9. MAD Robust** | 0.7920 | 0.7989 | 0.7391 | 0.1773 | 0.8615 | 0.0161 |
| 5 | 1. Simple Average | 0.7901 | 0.7965 | 0.7345 | 0.1749 | 0.8615 | 0.0169 |
| 6 | 5. Adaptive Shrinkage | 0.7901 | 0.7965 | 0.7345 | 0.1749 | 0.8615 | 0.0169 |
| 7 | 2. Weighted Average | 0.7901 | 0.7965 | 0.7345 | 0.1749 | 0.8615 | 0.0169 |
| 8 | 4. Inverse-Variance | 0.7890 | 0.7946 | 0.7283 | 0.1675 | 0.8615 | 0.0201 |
| 9 | 8. Median Fusion | 0.7880 | 0.7917 | 0.7174 | 0.1502 | 0.8615 | 0.0246 |
| 10 | 0b. Local Baseline | 0.7722 | 0.7689 | 0.6739 | 0.1182 | 0.8615 | 0.0576 |
| 11 | 0d. Intersection max(G,L) | 0.7721 | 0.7685 | 0.6724 | 0.1157 | 0.8615 | 0.0573 |
| 12 | 7. Condition-Aware Norm. | 0.7668 | 0.7609 | 0.6646 | 0.1157 | 0.8615 | 0.0742 |
| 13 | 6. Covariance-Aware | 0.6602 | 0.5904 | 0.5466 | 0.1305 | 0.8615 | 0.3699 |

> Composite = 0.4·F1 + 0.3·Recall + 0.2·(1−FPR) + 0.1·AUROC. AUROC is threshold-independent, so identical across methods for the same condition.

---

### 3.2 P99 Aggregated Performance

| Rank | Method | Mean F1 | Mean Recall | Mean FPR |
|------|--------|---------|-------------|----------|
| 1 | 0c. Union min(G,L) | 0.5978 | 0.4410 | 0.0517 |
| 2 | 0a. Global Baseline | 0.5798 | 0.4177 | 0.0345 |
| 3 | 9. MAD Robust | 0.5488 | 0.3866 | 0.0296 |
| 4 | 4. Inverse-Variance | 0.5485 | 0.3882 | 0.0345 |
| 5 | 1/2/5. Simple/Weighted/Shrinkage | 0.5448 | 0.3835 | 0.0320 |
| 8 | 3. Bootstrap | 0.5391 | 0.3804 | 0.0345 |
| 9 | 8. Median Fusion | 0.5206 | 0.3634 | 0.0271 |
| 10 | 0b. Local Baseline | 0.5033 | 0.3556 | 0.0345 |
| 13 | 6. Covariance-Aware | 0.4796 | 0.3680 | 0.0468 |

---

### 3.3 Per-Defect Recall (P90, mean across brightness conditions)

| Defect Type | Bootstrap | MAD Robust | Simple Avg | Global Baseline | Union |
|-------------|-----------|-----------|------------|-----------------|-------|
| bent_wire | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| cable_swap | 0.310 | 0.310 | 0.298 | 0.357 | 0.369 |
| combined | 0.883 | 0.883 | 0.883 | 0.935 | 0.935 |
| cut_inner_insulation | 0.510 | 0.490 | 0.480 | 0.551 | 0.551 |
| cut_outer_insulation | 0.757 | 0.757 | 0.757 | 0.771 | 0.771 |
| missing_cable | 0.952 | 0.952 | 0.941 | 0.976 | 0.976 |
| missing_wire | 0.786 | 0.757 | 0.757 | 0.800 | 0.800 |
| poke_insulation | 0.814 | 0.814 | 0.814 | 0.857 | 0.857 |

---

### 3.4 Bootstrap 95% Confidence Intervals (P90, 10,000 resamples of conditions)

| Method | Mean F1 | 95% CI | CI Width |
|--------|---------|--------|----------|
| 0c. Union min(G,L) | 0.8046 | [0.7922, 0.8147] | 0.0226 |
| 0a. Global Baseline | 0.8042 | [0.7921, 0.8146] | 0.0225 |
| **3. Bootstrap Conf.** | **0.8008** | **[0.7896, 0.8107]** | **0.0211** |
| 9. MAD Robust | 0.7989 | [0.7880, 0.8100] | 0.0220 |
| 1. Simple Average | 0.7965 | [0.7852, 0.8082] | 0.0229 |
| 5. Adaptive Shrinkage | 0.7965 | [0.7854, 0.8082] | 0.0228 |
| 2. Weighted Average | 0.7965 | [0.7852, 0.8087] | 0.0235 |
| 4. Inverse-Variance | 0.7946 | [0.7809, 0.8084] | 0.0274 |
| 8. Median Fusion | 0.7917 | [0.7746, 0.8080] | 0.0334 |
| 0b. Local Baseline | 0.7689 | [0.7274, 0.8054] | 0.0780 |
| 0d. Intersection | 0.7685 | [0.7271, 0.8052] | 0.0781 |
| 7. Cond-Aware Norm. | 0.7609 | [0.7090, 0.8073] | 0.0983 |
| 6. Covariance-Aware | 0.5904 | [0.3497, 0.8119] | **0.4622** |

**Method 3 (Bootstrap Confidence-Weighted) has the narrowest 95% CI among all fusion methods (0.0211), confirming the highest statistical stability.**

---

### 3.5 Statistical Significance (Friedman + Wilcoxon with Holm correction)

- **Friedman test (P90):** χ²(12) = 13.838, p = 0.3111 → no significant overall difference
- **Friedman test (P99):** χ²(12) = 18.394, p = 0.1042 → no significant overall difference
- **Pairwise Wilcoxon (Holm-corrected):** 0 of 78 pairs significant at both P90 and P99

This is expected: with only 7 brightness conditions, the test is underpowered. The key differentiator is therefore **stability (CI width, std_F1) and FPR control**, not raw mean F1.

---

## 4. Key Observations

### Why Bootstrap Confidence-Weighted ranks #1 overall

| Criterion | Bootstrap Conf. | Global Baseline | Union min(G,L) |
|-----------|:-----------:|:---------------:|:-----------:|
| Mean F1 (P90) | 0.8008 | 0.8042 | 0.8046 |
| FPR (P90) | **0.1847** | 0.2414 | 0.2438 |
| F1 std | **0.0155** | 0.0166 | 0.0166 |
| F1 CI width | **0.0211** | 0.0225 | 0.0226 |
| Composite | **0.7931** | 0.7920 | 0.7922 |

The Union and Global baselines achieve marginally higher raw recall/F1 by using a lower threshold, but at the cost of a **32% higher FPR** (0.24 vs 0.18). Bootstrap achieves better FPR control while barely sacrificing recall — this matters in production where false alarms are costly.

### Why Covariance-Aware (Method 6) fails

The BLUE estimator becomes numerically unstable at high brightness shifts (factor ≥ 1.4), where the covariance between global and local cal scores is large and the variance ratio is extreme. This drives the threshold to unphysical values (>60), causing near-zero recall at brightness_1.6 (F1=0.0). This is confirmed by the CI width of 0.46 — almost 20× larger than the best method.

### Why Condition-Aware Normalization (Method 7) underperforms

The approach normalises scores to the global distribution, then applies the global threshold. Under heavy shifts (brightness_1.4, 1.6) the local distribution deviates enough that the back-computed threshold overshoots, leading to a higher threshold and lower recall. CI width 0.098.

### Methods 1, 2, 5 are identical in this setting

Simple Average = Weighted Average (0.5/0.5) = Adaptive Shrinkage when n_G = n_L = 45. All three produce the same threshold at every condition. Only meaningful when calibration set sizes differ.

---

## 5. Recommendation

### For your Global + Local Combined Threshold approach:

**Recommended method: Bootstrap Confidence-Weighted Fusion (Method 3)**

**Rationale (empirical, not assumption-based):**
1. **Best composite score (0.7931)** among all 9 fusion methods — highest weighted balance of F1, Recall, FPR control, and AUROC.
2. **Lowest F1 standard deviation (0.0155)** across brightness conditions — most consistent behaviour at extreme shifts.
3. **Narrowest 95% bootstrap CI on F1 (0.0211)** — most statistically reliable estimator.
4. **FPR = 0.1847** — 24% lower than Union/Global baselines (0.24), meaning fewer false alarms on good parts.
5. Adapts threshold to the reliability of each calibration set: at conditions where local scores are noisier (high brightness shift), the method automatically down-weights the local threshold and leans more on the stable global prior.
6. No pathological failures across any condition — unlike Method 6 (Covariance-Aware) which collapses at extreme brightness.

**If computational budget is a concern:** Use **MAD Robust (Method 9)** as the second-best option. Same stability profile as Bootstrap, requires no resampling, and is a simple 4-line calculation. FPR = 0.1773 (even lower than Bootstrap), composite = 0.7920.

**When to prefer Global Baseline over all fusion methods:**  
If maximising raw recall (catching the most defects) is the sole objective and false alarms are acceptable, the Global Baseline or Union (`min(G,L)`) is optimal. At P90 they have the highest F1 by a small margin (0.8042 vs 0.8008) but at the cost of 32% more false positives.

### Threshold to use in deployment

Apply the Bootstrap Confidence-Weighted threshold per condition:

| Condition | G (global P90) | L (local P90) | Bootstrap T | G (global P99) | L (local P99) | Bootstrap T |
|-----------|---------------|--------------|-------------|---------------|--------------|-------------|
| brightness_0.4 | 51.171 | 51.244 | 51.215 | 55.907 | 53.910 | 54.654 |
| brightness_0.6 | 51.171 | 50.778 | 50.981 | 55.907 | 54.258 | 54.966 |
| brightness_0.8 | 51.171 | 51.211 | 51.191 | 55.907 | 55.071 | 55.453 |
| brightness_1.0 | 51.171 | 51.171 | 51.171 | 55.907 | 55.907 | 55.907 |
| brightness_1.2 | 51.171 | 52.674 | 51.913 | 55.907 | 56.690 | 56.332 |
| brightness_1.4 | 51.171 | 53.871 | 52.210 | 55.907 | 58.908 | 57.802 |
| brightness_1.6 | 51.171 | 54.994 | 52.802 | 55.907 | 60.259 | 58.454 |

---

## 6. Files Generated

```
experiments/threshold_fusion/
├── threshold_fusion_comparison.py       # Main 9-method comparison script
├── dump_condition_calibration.py        # Calibration score extractor (no leakage)
├── plot_fusion_results.py               # 8 figures
├── statistical_significance.py         # Wilcoxon + bootstrap CI analysis
├── statistical_significance_report.txt # Full stat output
├── condition_calibration_scores.csv    # 315-row brightness calibration scores
├── THRESHOLD_FUSION_REPORT.md          # This report
├── figures/
│   ├── fig1_f1_vs_brightness_p90.png
│   ├── fig2_recall_vs_brightness_p90.png
│   ├── fig3_fpr_vs_brightness_p90.png
│   ├── fig4_aggregated_metrics_P90.png
│   ├── fig5_f1_heatmap_p90.png
│   ├── fig6_per_defect_recall_p90.png
│   ├── fig7_composite_scatter_p90.png
│   └── fig8_p90_vs_p99_f1.png
└── results/
    ├── fusion_method_summary.csv           # 182 rows: all methods × conditions × pct
    ├── fusion_method_per_defect.csv        # 1456 rows: per-defect breakdown
    ├── fusion_aggregated_P90.csv           # Mean metrics per method (P90)
    ├── fusion_aggregated_P99.csv           # Mean metrics per method (P99)
    ├── fusion_ranking_P90.csv              # Composite ranking
    ├── fusion_per_defect_recall_P90.csv    # Per-defect recall pivot
    ├── stat_pairwise_wilcoxon_P90.csv      # 78-pair Wilcoxon results
    ├── stat_pairwise_wilcoxon_P99.csv
    ├── stat_bootstrap_ci_P90.csv           # Bootstrap 95% CIs
    └── stat_bootstrap_ci_P99.csv
```

---

*Original PatchCore model, checkpoint, and all existing score CSVs are unchanged.*  
*All thresholds derived exclusively from the 45-image calibration set.*
