# Synthetic In-Plane Rotation Robustness Experiment
## Cable PatchCore — Reproduction Guide

**CAUTION: This is a synthetic in-plane rotation experiment using PIL image transforms.
It does NOT simulate moving a physical camera, changing perspective, changing distance,
or changing lighting. Results describe sensitivity to 2-D in-plane image rotation only.**

---

## Inputs required

| File | Size | Description |
|---|---|---|
| `cable_patchcore_approx.ckpt` | 122 MB | Model checkpoint (flat state_dict, 267 keys) |
| `cable_test_150/cable/test/` | ~200 MB | 150 official MVTec AD cable test images |
| `results/cable_test_150_scores.csv` | 13 KB | Per-image labels and baseline scores |
| `results/cable_calibration_scores_approx.csv` | 4 KB | 45 calibration normal scores (for threshold reference) |

---

## Environment

```
Python 3.11
anomalib==2.7.0
torch==2.14.0+cpu (CPU only; GPU recommended for re-inference)
Pillow, numpy, pandas, scikit-learn, matplotlib
```

Install: `pip install anomalib Pillow scikit-learn matplotlib`

---

## Reproduction steps

### 1. Generate rotation dataset (1,650 images)

```bash
python experiment_rotation.py
```

Output: `rotation_dataset/cable/<condition>/<defect_type>/<filename>.png`  
Conditions: `original`, `angle_-30`, `angle_-20`, `angle_-15`, `angle_-10`, `angle_-5`,
`angle_+5`, `angle_+10`, `angle_+15`, `angle_+20`, `angle_+30`

Rotation spec: `PIL.Image.rotate(angle, resample=BILINEAR, expand=False, fillcolor=(0,0,0))`  
Runtime: ~25 minutes on CPU.

### 2. Validate dataset and compute metrics

```bash
python run_final_steps.py
```

This reads the existing `results/cable_rotation_scores.csv` and produces all outputs
under `results/rotation_robustness/`. Runtime: < 2 minutes.

### 3. (Optional) Re-run full inference to reproduce rotation scores

```bash
python experiment_rotation.py   # only if cable_rotation_scores.csv does not exist
```

---

## Output files

| File | Description |
|---|---|
| `dataset_audit.json` | Machine-readable audit: per-condition/category counts, corrupt check, 0° identity check |
| `rotation_metrics.csv` | Independently recalculated metrics at P90 and P99 for every angle |
| `border_crop_scores.csv` | Live-test evidence that fill colour is not the primary cause of score shift |
| `experiment_config.json` | Full experiment configuration and training-augmentation recommendation |
| `figures/fig1_auroc_vs_angle.png` | AUROC vs rotation angle |
| `figures/fig2_fpr_vs_angle.png` | Normal FPR vs rotation angle (P90 and P99) |
| `figures/fig3_recall_vs_angle.png` | Defect recall vs rotation angle (P90 and P99) |
| `figures/fig4_score_distributions.png` | Violin plots of score distributions at every angle |
| `figures/fig5_image_grid.png` | Representative cable images at 0°, ±5°, ±15°, ±30° with scores |
| `figures/fig6_metric_comparison.png` | Bar charts comparing all metrics at P90 and P99 |

---

## Scoring pipeline (exact)

Reproduced from `Untitled1.ipynb` cells 44/46:

```python
# Load model
ckpt  = torch.load("cable_patchcore_approx.ckpt", map_location="cpu", weights_only=False)
model = Patchcore(backbone="wide_resnet50_2", layers=["layer2","layer3"],
                  pre_trained=False, coreset_sampling_ratio=0.1, num_neighbors=9)
model.load_state_dict(ckpt, strict=True)
model.eval()

# Score one image (NO pre_processor, NO ImageNet normalize, NO resize)
def score(pil_img):
    arr    = np.asarray(pil_img.convert("RGB"), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr.transpose(2,0,1)).float().unsqueeze(0)
    with torch.inference_mode():
        out = model.model(tensor)
    return float(out.pred_score.detach().cpu().reshape(-1)[0])
```

**The `model.pre_processor` is NOT called.** Calling it (Resize 256x256 + ImageNet Normalize)
shifts all scores ~28 points higher, invalidating the P99=55.907 threshold.

---

## Threshold rule

```
verdict = "DEFECT" if anomaly_score >= threshold else "PASS"
```

Both P90=51.171347 and P99=55.906873 use `>=` (greater-than-or-equal).
Thresholds were **NOT tuned on rotated images**. They come from the 99th and 90th
percentile of 45 held-out `cable/train/good` images scored with the same pipeline.

---

## Key results summary

| Condition | Angle | AUROC | Recall (P99) | FPR (P99) | Recall (P90) | FPR (P90) |
|---|---|---|---|---|---|---|
| original | 0° | **0.8861** | 0.402 | 0.035 | 0.739 | 0.103 |
| angle_-5 | -5° | 0.574 | 1.000 | 1.000 | 1.000 | 1.000 |
| angle_+5 | +5° | 0.606 | 1.000 | 1.000 | 1.000 | 1.000 |
| angle_±10 | ±10° | 0.44–0.49 | 1.000 | 1.000 | 1.000 | 1.000 |
| angle_±20 | ±20° | 0.45–0.53 | 1.000 | 1.000 | 1.000 | 1.000 |
| angle_±30 | ±30° | 0.55–0.62 | 1.000 | 1.000 | 1.000 | 1.000 |

**Recall=1.0 and FPR=1.0 simultaneously** at all non-zero angles means every image
(normal and defective alike) exceeds both thresholds. The thresholds become
non-discriminative. AUROC drops from 0.89 to 0.44–0.62.

---

## Limitations and confounds

1. **Fill-colour artefact**: Rotation introduces black corners. Live tests confirm
   that grey fill and white fill give similar elevated scores (~61–65 vs ~65 for black).
   The score shift is primarily from rotated cable content, not just the corners.

2. **Border-crop experiment**: Full re-inference with 80% centre crop was not completed
   on CPU (estimated ~2h). See `border_crop_scores.csv` for live-test evidence and
   `experiment_config.json` for the Colab-based reproduction plan.

3. **Not a physical camera experiment**: These results only establish sensitivity to
   synthetic 2-D in-plane image rotation. They do not validate robustness to physical
   camera repositioning, perspective change, distance change, or lighting change.

4. **Training augmentation**: Building a rotation-augmented model requires the training
   images (`cable/train/good`, 179 images) which are only available at the Colab runtime
   path `/content/mvtec_extract/cable/train/good/`. See `experiment_config.json` for
   the documented procedure to run this in Colab.

---

## Recommended next step

Run the rotation-augmented training in Google Colab:
1. Load the 179 `cable/train/good` training images.
2. During embedding extraction, randomly rotate each image by ±5° or ±10°.
3. Rebuild the coreset at ratio 0.1.
4. Recalibrate the threshold on the 45 held-out calibration normals (also rotated).
5. Evaluate on the same 150 test images at original orientation AND rotated orientations.
6. Compare AUROC and threshold-based metrics against the baseline model.
