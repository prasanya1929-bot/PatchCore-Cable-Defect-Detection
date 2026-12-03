# Final Submission Checklist
## PatchCore Threshold Research — Global vs Local vs Bootstrap-Combined

---

## Verification Status

### Numerical accuracy
| Check | Result |
|-------|:------:|
| Section 4 aggregated tables (120 values) vs `unified_comparison.csv` | ✅ 120/120 match |
| Section 5 per-defect recall (24 values) vs `per_defect_recall.csv` | ✅ 24/24 match |
| Section 6 bootstrap CIs (32 values) vs `audit_ci_analysis_A/B.csv` | ✅ 32/32 match |
| AUROC threshold-independence (max spread across methods) | ✅ 0.0000000000 |
| **Total: 176/176 checks passed** | ✅ |

### Issues resolved from initial audit
| Issue | Status |
|-------|:------:|
| (1) Recommendation misrepresented Bootstrap-Combined on rotation | ✅ Corrected — Section 7.2 and Section 7.3 now explicitly state Global is best for rotation |
| (2) M1–M4 CI columns showed NaN | ✅ Addressed — Section 6 now includes all bootstrap CI values from verified audit files |
| (3) 25-condition aggregate conflated with 14-condition B+C | ✅ Addressed — Section 4 provides separate tables for all 5 subsets; Section 7.4 explains the difference explicitly |

---

## Experiment Completeness

| Experiment | Status | Key files |
|------------|:------:|-----------|
| Global P90 on all 25 conditions | ✅ | `unified_comparison.csv` |
| Local P90 on all 25 conditions | ✅ | `unified_comparison.csv` |
| Bootstrap-Combined on brightness (7) | ✅ | `unified_comparison.csv`, `contrast_bootstrap_combined.csv` |
| Bootstrap-Combined on contrast (7) — exact calibration | ✅ | `unified_comparison.csv`, `audit_contrast_cal_exact.csv` |
| Bootstrap-Combined on cropped rotation (11) | ✅ | `unified_comparison.csv`, `rotation_bootstrap_combined.csv` |
| Rotation with border-crop preprocessing | ✅ | `border_crop_experiment/results/` |
| Statistical audit: all verified numbers | ✅ | `final_statistical_audit.csv` |
| Bootstrap CIs for all universal threshold methods | ✅ | `audit_ci_analysis_A.csv`, `audit_ci_analysis_B_exact.csv` |
| Rotation-only universal thresholds (M1–M6) | ✅ | `universal_camera_threshold/A_*.csv` |
| All-25 universal thresholds (M1–M6) | ✅ | `universal_all_variations_threshold/B_*.csv` |
| Per-defect recall | ✅ | `per_defect_recall.csv` |

---

## Model and Data Integrity

| Item | Status |
|------|:------:|
| Original checkpoint unchanged (`cable_patchcore_approx.ckpt`, SHA-256: f445c63a42de32cf) | ✅ Verified |
| No test labels used for threshold selection | ✅ Verified — calibration-only derivation, test evaluation separate |
| All 25 conditions have exactly 150 test images (58 normal, 92 defect) | ✅ Verified |
| Rotation test scores use `score_crop` only (not `score_no_crop`) | ✅ Verified |
| Contrast calibration: exact measurements used (not approximation) | ✅ Verified in audit |
| Bootstrap formula identical across brightness/contrast/rotation | ✅ Verified — formula check brightness_1.4 exact match |
| No existing results modified or deleted | ✅ Confirmed |

---

## Report Corrections Summary

The corrected report (`FINAL_RESEARCH_REPORT_CORRECTED.md`) differs from the original in these ways only:

1. **Section 4** — Replaced one aggregated 25-condition table with five separate tables (brightness, contrast, B+C, rotation, all-25). No numerical values changed.

2. **Section 6 (new)** — Bootstrap CI table added from `audit_ci_analysis_A.csv` and `audit_ci_analysis_B_exact.csv`. Values are sourced from the audit, not newly calculated.

3. **Section 7** — Recommendation rewritten. Key changes:
   - Now explicitly states Global P90 is the best choice for rotation (F1=0.8314 vs Combined 0.5137)
   - Bootstrap-Combined recommendation is restricted to brightness and contrast
   - Section 7.3 provides a decision table by use case
   - Section 7.4 explains why the 14-condition and 25-condition aggregates differ

4. **Aggregation method** — Now stated explicitly at the top of the report and Section 4.

5. **Limitation 2** updated — Contrast calibration is now described as "exact (measured in audit)" rather than "exact (not approximated)."

**No CSV files, figures, checkpoint, or existing experiment outputs were modified.**

---

## Remaining Limitations (non-blocking for submission)

These are factual limitations of the research itself, documented in Section 8 of the corrected report:

1. n=45 calibration images is small; threshold CI widths are 1–2.4 units
2. Rotation results require the border-crop pipeline — without it, no threshold strategy works
3. cable_swap defect has ≤32% recall across all methods — model limitation, not threshold issue
4. Synthetic transformations only — real camera misalignment may produce different effects
5. MVTec AD cable category only — generalization requires further testing

---

## Output Files

| File | Description |
|------|-------------|
| `FINAL_RESEARCH_REPORT_CORRECTED.md` | Corrected report (this is the submission document) |
| `final_submission_checklist.md` | This file |
| `final_statistical_audit.csv` | 176 numerical checks, all passed |
| `final_statistical_audit.md` | Full audit with section-by-section breakdown |
| `verify_corrected_report.py` | Script that re-verified every table in the corrected report |
| `unified_comparison.csv` | Primary data: 75 rows, all conditions × methods |
| `per_defect_recall.csv` | Per-defect recall, all conditions and methods |

---

## Final Verdict

**READY FOR ACADEMIC SUBMISSION**

Conditions met:
- All 176 numerical values in the corrected report verified against source CSVs
- Zero numerical discrepancies
- All three audit issues from the initial review resolved in report text
- Aggregation method explicitly documented
- Bootstrap CIs included with proper statistical caveats
- Rotation findings stated accurately (Global P90 is best for rotation)
- No data manipulation, no cherry-picking, limitations clearly stated
- All methods reproducible from documented scripts and data files
