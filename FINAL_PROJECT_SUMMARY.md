# PatchCore Surface Defect Inspection Project

## 1. Project objective

Develop a surface-defect inspection prototype using PatchCore anomaly
detection and investigate how image appearance changes affect inspection.
The project also includes a condition classifier that can abstain and
send uncertain predictions for human review.

## 2. Dataset

- Category: cable
- Total images across the five known conditions: 750
- Conditions: original, brightness_0.8, brightness_1.2,
  contrast_0.8, contrast_1.2
- Data split: training, calibration, and final testing
- Synthetic unseen shifts: brightness_0.9 and contrast_1.1

The split audit found 450 training rows, 150 calibration rows, and
150 final-test rows. No source image appeared in multiple splits.

## 3. Methods

- PatchCore anomaly detection using a WideResNet50_2 feature extractor.
- Approximate memory-bank/coreset pipeline for the cable category.
- Image brightness and pixel-contrast features for condition classification.
- Logistic regression for known-condition prediction.
- Confidence-based abstention to send uncertain predictions for review.
- Calibration data used to select the confidence cutoff before evaluating
  the final-test data.

## 4. Condition-classifier final evaluation

The final evaluation summary is stored in:
`results/cable_condition_final_test_summary.csv`


### Recorded final-test metrics

| cutoff_name          |   confidence_cutoff |   known_coverage |   known_review_rate |   known_accuracy_all |   known_accuracy_accepted |   unseen_abstention |   unseen_accepted_as_known |
|:---------------------|--------------------:|-----------------:|--------------------:|---------------------:|--------------------------:|--------------------:|---------------------------:|
| calibration_selected |              0.7529 |           0.78   |              0.22   |               0.9467 |                    0.9829 |                 0.8 |                        0.2 |
| provisional_0.75     |              0.75   |           0.7867 |              0.2133 |               0.9467 |                    0.9831 |                 0.8 |                        0.2 |

## 5. Additional experiments

The following saved results support further analysis:

- `results/experiment3_strategy_comparison.csv`
  - Compares condition-handling and abstention strategies.
- `results/experiment5_review_strategy_comparison.csv`
  - Compares confidence-based review, margin-based review, and their combination.
- `results/cable_appearance_shift_metrics_approx.csv`
  - Evaluates anomaly detection under brightness and contrast changes.

## 6. Interpretation and limitations

This is an experimental prototype, not a validated production inspection
system. Approximate anomaly-detection results should be reported as
exploratory until the inference pipeline and evaluation are independently
verified.

The unseen shifts are synthetic and limited to the tested brightness and
contrast transformations. They do not establish robustness to every real
factory condition.

The confidence cutoff applies to the condition classifier's decision to
assign a known condition or abstain for review. It is not the PatchCore
defect-anomaly threshold.

Further validation on independently collected real defect images,
additional lighting conditions, and production-like data is needed before
deployment.

## 7. Project status

- Dataset split audit completed.
- Condition-classifier evaluation summary saved.
- Review-strategy comparison results saved.
- Appearance-shift experiment results saved.
- Final written summary created.
- User interface: planned as a separate next stage using Kiro AI.
