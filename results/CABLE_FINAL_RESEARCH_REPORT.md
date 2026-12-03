# Cable Surface-Defect Inspection: PatchCore Robustness Research Report

**Status:** Experimental prototype. Not validated for production use.
**Thresholds:** Provisional. Calibrated on 45 normal training images.

---

## 1. Research objective

Evaluate the robustness of a PatchCore anomaly-detection model for cable surface-defect
inspection under synthetic appearance changes, including brightness, contrast, and
in-plane rotation. The rotation experiment establishes a baseline for understanding
sensitivity to image orientation changes as a proxy for camera-alignment variability.

---

## 2. Dataset and split

**Source:** MVTec AD — cable category  
**Training split:** 179 normal `cable/train/good` images used for memory-bank construction  
**Calibration split:** 45 held-out normal `cable/train/good` images (threshold derivation only)  
**Test split:** 150 images — 58 normal (`cable/test/good`) + 92 defective across 8 types

| Defect type | N | Notes |
|---|---|---|
| bent_wire | 13 | High recall — well separated from normals |
| missing_cable | 12 | High recall — well separated |
| combined | 11 | Moderate |
| poke_insulation | 10 | Moderate |
| cut_outer_insulation | 10 | Low recall at P99 |
| missing_wire | 10 | Low recall at P99 |
| cut_inner_insulation | 14 | Low recall at P99 |
| cable_swap | 12 | Very low recall — scores overlap normals |

**Split integrity:** No image appears in both training and test. Calibration images
are a held-out subset of the training split, not the test split.

---

## 3. Model and pipeline

**Architecture:** PatchCore — WideResNet50-2, feature layers `[layer2, layer3]`,
coreset sampling ratio 0.1, 9 nearest neighbours.

**Memory bank:** Approximate coreset of 4582 patch embeddings, dimension 1536,
built from 179 × 16384 patch embeddings extracted from training images.

**Checkpoint:** `cable_patchcore_approx.ckpt` (122 MB, flat `state_dict`, 267 keys).
The coreset is embedded in the checkpoint. `cable_coreset_approx.pt` is an
identical standalone copy (26.8 MB) kept for reference.

**Verified scoring pipeline** (from `Untitled1.ipynb` cells 44/46):
```
PIL RGB image
  -> numpy float32 / 255         (no resize, no normalization)
  -> CHW tensor (1, 3, H, W)
  -> model.model(tensor)          (inner PatchcoreModel directly)
  -> output.pred_score            (scalar float)
```
`model.pre_processor` is NOT called. It applies Resize(256x256) + ImageNet Normalize,
which shifts scores ~28 points higher and invalidates the threshold.
This was discovered by comparing calibration CSV scores (mean ~47) against the
pre_processor path (mean ~75), then confirmed by matching AUROC on all 150 test images
(our 0.8861 vs notebook's reported 0.8859).

**Threshold comparison rule:** `score >= threshold -> DEFECT`, else `PASS`.

---

## 4. Baseline evaluation (150 test images, unrotated)

| Metric | P90 = 51.171 | P99 = 55.907 (active) |
|---|---|---|
| AUROC | **0.8861** | 0.8861 |
| Recall | 0.739 | 0.402 |
| Precision | 0.919 | 0.949 |
| Specificity | 0.897 | 0.966 |
| F1 | 0.819 | 0.565 |
| FPR | 0.103 | 0.035 |
| TP / FP / TN / FN | 68/6/52/24 | 37/2/56/55 |

**Score distributions (baseline, unrotated):**

| Group | N | Mean | Std | Min | Max |
|---|---|---|---|---|---|
| Calibration normals | 45 | 47.31 | 2.90 | 43.37 | 57.41 |
| Test normals | 58 | 47.81 | 2.91 | 43.95 | 57.18 |
| Test defects | 92 | 54.35 | 4.42 | 45.29 | 63.15 |

**Per-defect recall at P99 and P90:**

| Defect type | N | P90 recall | P99 recall |
|---|---|---|---|
| bent_wire | 13 | 1.000 | 0.923 |
| missing_cable | 12 | 1.000 | 1.000 |
| combined | 11 | 0.909 | 0.636 |
| poke_insulation | 10 | 0.800 | 0.400 |
| missing_wire | 10 | 0.700 | 0.100 |
| cut_outer_insulation | 10 | 0.700 | 0.000 |
| cut_inner_insulation | 14 | 0.571 | 0.071 |
| cable_swap | 12 | 0.250 | 0.000 |

---

## 5. Synthetic in-plane rotation experiment

**CAUTION: This is a synthetic PIL rotation experiment. It does NOT simulate
real camera movement, perspective change, or lighting change.**

### 5.1 Method

Applied `PIL.Image.rotate(angle, resample=BILINEAR, expand=False, fillcolor=(0,0,0))`
to all 150 test images at angles: 0°, ±5°, ±10°, ±15°, ±20°, ±30°.

- Bilinear interpolation; original image dimensions preserved
- Black constant fill for exposed corners introduced by rotation
- Thresholds held **fixed** at P90=51.171 and P99=55.907 — not tuned on rotated data
- Scoring pipeline identical to baseline

Dataset saved to `rotation_dataset/cable/`: 1,650 images (150 × 11 conditions),
verified 0 corrupt files, 0 missing images, 0° condition pixel-identical to source.

### 5.2 Results

| Angle | AUROC | Recall (P99) | FPR (P99) | F1 (P99) |
|---|---|---|---|---|
| 0° (baseline) | **0.8861** | 0.402 | 0.035 | 0.565 |
| -5° | 0.574 | **1.000** | **1.000** | 0.760 |
| +5° | 0.606 | **1.000** | **1.000** | 0.760 |
| -10° | 0.491 | 1.000 | 1.000 | 0.760 |
| +10° | 0.436 | 1.000 | 1.000 | 0.760 |
| -15° | 0.463 | 1.000 | 1.000 | 0.760 |
| +15° | 0.473 | 1.000 | 1.000 | 0.760 |
| -20° | 0.450 | 1.000 | 1.000 | 0.760 |
| +20° | 0.535 | 1.000 | 1.000 | 0.760 |
| -30° | 0.620 | 1.000 | 1.000 | 0.760 |
| +30° | 0.554 | 1.000 | 1.000 | 0.760 |

At every non-zero rotation angle:
- **Every image (normal and defective) exceeds both P90 and P99** — thresholds become
  non-discriminative (FPR=1.0 and recall=1.0 simultaneously)
- AUROC drops from 0.886 to 0.44–0.62, varying by angle
- Score shift: normal images go from mean ~47.8 (baseline) to ~62–66 at ±30°
- Defective images follow the same shift — the rank ordering between classes is disrupted

### 5.3 Border-fill analysis

Live tests showed that switching fill colour (black/grey/white) changes scores by
only 2–4 points at ±30°, while the rotation itself introduces a ~17-point shift.
This confirms the score increase is primarily from the **rotated cable content**
(novel patch orientations far from the memory bank), not just the fill-colour corners.

Full centre-crop re-inference (80% crop to remove corners) was not completed on CPU
(estimated ~2h). The documented Colab procedure for this is in `experiment_config.json`.

### 5.4 Interpretation

The PatchCore model trained on upright cables is **highly sensitive to in-plane
rotation**. Even ±5° is sufficient to push all 150 images above both thresholds.
This is expected behaviour for PatchCore: the memory bank contains only upright-cable
patch embeddings; rotated patches are simply not represented.

This does NOT establish whether the model would fail on a real physically-rotated
camera. Physical camera repositioning involves perspective change, lighting change,
and potentially different object scale — all absent here.

---

## 6. Improvement experiment

### 6.1 Training-augmentation approach (proposed, not yet executed)

The recommended mitigation is to rebuild the memory bank using rotation-augmented
training images:

1. Load 179 `cable/train/good` images (available in Colab at
   `/content/mvtec_extract/cable/train/good/`)
2. During embedding extraction, apply random rotations (±5°, ±10°) to each image
3. Rebuild the coreset at the same ratio (0.1, giving 4582 embeddings)
4. Recalibrate the threshold on the 45 held-out calibration normals (also rotated)
5. Evaluate on the same 150 test images at original and rotated orientations
6. Compare AUROC and threshold-based metrics against the baseline model

**This experiment was not executed** because the training images require Colab runtime
paths. The original model checkpoint is preserved unchanged.

### 6.2 Why training augmentation is not trivial

PatchCore builds a memory bank of normal patches. Adding rotated normal patches
will make the bank denser around novel orientations, which should reduce the
rotation-induced score shift for normal images. However:
- The coreset subsampling (ratio 0.1) may remove many of the rotated patches
- The threshold will need recalibration since score scales may change
- The bank size may need to increase (or ratio decrease) to capture the richer distribution
- Defect detection performance at original orientation must be verified not to degrade

---

## 7. Figures

Saved under `results/rotation_robustness/figures/`:

| Figure | Description |
|---|---|
| `fig1_auroc_vs_angle.png` | AUROC vs rotation angle — sharp drop from 0.886 baseline |
| `fig2_fpr_vs_angle.png` | Normal FPR at P90 and P99 — step from ~0.1 to 1.0 |
| `fig3_recall_vs_angle.png` | Defect recall — step to 1.0 (with FPR=1.0 caveat noted) |
| `fig4_score_distributions.png` | Violin plots — entire score distribution shifts upward |
| `fig5_image_grid.png` | Representative normal and defect cable images at 0°,±5°,±15°,±30° |
| `fig6_metric_comparison.png` | All metrics at P90 and P99, all angles, bar chart |

**Best figures to show a supervisor:** fig1 (AUROC drop), fig4 (score shift), fig5 (visual).

---

## 8. Limitations

1. **Threshold is provisional.** Calibrated on 45 approximate-pipeline training normals.
   Not independently validated. Cannot be used for production decisions.

2. **cable_swap and cut-insulation defects have poor baseline recall**, especially at P99.
   These defect types have scores overlapping the normal range.

3. **Rotation experiment is synthetic.** PIL in-plane rotation is not equivalent to
   physical camera repositioning. Results should be described as sensitivity to
   synthetic 2-D rotation.

4. **Border-crop experiment incomplete.** CPU inference on 750 images (~2h) was
   not completed. Analytical evidence suggests content change (not just corners)
   drives the score shift, but full confirmation requires Colab.

5. **Training augmentation not executed.** Training images require Colab access.

6. **Not validated on real factory images.** All results are on MVTec AD test images
   under synthetic perturbations. Production robustness is unestablished.

---

## 9. Conclusion

The baseline PatchCore cable model achieves AUROC 0.886 on 150 official test images,
consistent with the notebook's reported 0.8859. At P90 the model gives recall=0.74 at
FPR=0.10; at P99 it gives recall=0.40 at FPR=0.035. Difficult defect types
(cable_swap, cut-insulation) have low recall at both thresholds.

The synthetic rotation experiment reveals that the model has no robustness to in-plane
rotation: even ±5° rotation makes the fixed thresholds non-discriminative (FPR=1.0,
recall=1.0 simultaneously), and AUROC drops from 0.886 to 0.44–0.62. This is a
predictable consequence of the PatchCore memory bank containing only upright-cable
patch embeddings.

The recommended next step is a rotation-augmented model trained in Colab, evaluated
against both the original test set and the rotation dataset using the same evaluation
protocol. The original model, checkpoint, thresholds, and test results are unchanged.

---

## 10. Output file index

| File | Description |
|---|---|
| `results/cable_calibration_scores_approx.csv` | 45 calibration scores — threshold source |
| `results/cable_test_150_scores.csv` | 150-image per-image baseline scores |
| `results/cable_test_150_metrics.csv` | Baseline confusion matrices at P90/P99 |
| `results/cable_test_150_per_defect_recall.csv` | Per-defect recall at P90/P99 |
| `results/cable_rotation_scores.csv` | 1,650 per-image rotation scores |
| `results/cable_rotation_summary.csv` | Per-angle metrics summary |
| `results/figures/cable_rotation_examples.png` | Original rotation panel (from experiment_rotation.py) |
| `results/rotation_robustness/dataset_audit.json` | Rotation dataset integrity audit |
| `results/rotation_robustness/rotation_metrics.csv` | Independently recalculated rotation metrics |
| `results/rotation_robustness/experiment_config.json` | Full experiment configuration |
| `results/rotation_robustness/README.md` | Exact reproduction steps |
| `results/rotation_robustness/figures/fig1–fig6` | Publication-quality figures |
| `webapp/models/cable_patchcore_approx.ckpt` | Production model (unchanged) |
| `webapp/backend/app.py` | Flask inference backend |
| `webapp/backend/tests/test_app.py` | 48 automated tests (all passing) |
