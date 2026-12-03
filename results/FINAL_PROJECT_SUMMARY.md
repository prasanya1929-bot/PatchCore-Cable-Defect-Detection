# PatchCore Cable Surface-Defect Inspection Project

## Project status

- Dataset: cable images across original, brightness, and contrast conditions.
- Model artifacts and exploratory evaluation CSVs already exist.
- This summary uses existing results; it does not retrain the model.

## Final evaluation summary

| cutoff_name          |   confidence_cutoff |   known_coverage |   known_review_rate |   known_accuracy_all |   known_accuracy_accepted |   unseen_abstention |   unseen_accepted_as_known |
|:---------------------|--------------------:|-----------------:|--------------------:|---------------------:|--------------------------:|--------------------:|---------------------------:|
| calibration_selected |            0.752938 |         0.78     |            0.22     |             0.946667 |                  0.982906 |                 0.8 |                        0.2 |
| provisional_0.75     |            0.75     |         0.786667 |            0.213333 |             0.946667 |                  0.983051 |                 0.8 |                        0.2 |

## Key interpretation

- Threshold choice involves a trade-off between defect detection and false alarms.
- Shift-aware thresholds can reduce false alarms for some strong appearance changes, but may also miss more defects.
- Human review can reduce automatic decisions, so report both accuracy and review workload.

## Limitations

- The current cable pipeline is approximate and its reported metrics need independent verification before production claims.
- Results depend on the dataset split, labels, threshold calibration, and whether test images were kept separate from calibration.
- The results do not establish performance on real factory images or unseen defect types.
