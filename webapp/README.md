# Cable Defect Inspection — Web App

PatchCore anomaly detection for MVTec AD cable surface defects.
WideResNet50-2 feature extractor, approximate coreset pipeline.

---

## Quick start

```bash
# 1. Place model artifacts (required)
#    Copy from Google Drive: PatchCore_Project/models/
cp cable_patchcore_approx.ckpt  webapp/models/
cp cable_coreset_approx.pt      webapp/models/   # optional — bank embedded in .ckpt

# 2. Install dependencies
cd webapp
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Start the backend
python backend/app.py
# Server starts at http://localhost:5000

# 4. Open the frontend
# Open webapp/frontend/index.html in any browser
# Upload a cable image, click Inspect, read the score and verdict
```

---

## Project structure

```
webapp/
  backend/
    app.py                     Flask API — /health and /inspect endpoints
    tests/
      test_app.py              48 automated tests (run without checkpoint)
      smoke_real_images.py     Real-image smoke test (requires cable images)
      smoke_inference.py       Single-image inference smoke test
  frontend/
    index.html                 Single-page upload UI — no build step required
  models/
    cable_patchcore_approx.ckpt   122 MB — required for inference
    cable_coreset_approx.pt       26.8 MB — redundant (bank embedded in .ckpt)
  requirements.txt
  README.md
```

---

## Model artifacts

| File | Size | Contents |
|---|---|---|
| `cable_patchcore_approx.ckpt` | 122 MB | Flat `OrderedDict` (267 keys). IS the model `state_dict`. Memory bank embedded as `model.memory_bank` shape `(4582, 1536)`, finite. `_is_fitted=False`, thresholds=NaN — expected, unused. |
| `cable_coreset_approx.pt` | 26.8 MB | Raw tensor `(4582, 1536)`. Identical to the embedded bank. Redundant — checkpoint is self-contained. |

The checkpoint loads with `model.load_state_dict(ckpt, strict=True)` — 267/267 keys match, zero missing or unexpected.

---

## Verified inference pipeline

Reproduced exactly from **Untitled1.ipynb cells 44/46** (the cells that produced `cable_calibration_scores_approx.csv`):

```python
# Exact notebook scoring pipeline
image = read_image(str(image_path))            # anomalib — float CHW [0, 1]
if not isinstance(image, torch.Tensor):
    image = torch.as_tensor(image)
if image.ndim == 3 and image.shape[-1] in (1, 3, 4):
    image = image.permute(2, 0, 1)             # HWC → CHW
image = image[:3].float().unsqueeze(0)         # (1, 3, H, W) — NO pre_processor

with torch.inference_mode():
    out = model.model(image)                   # inner PatchcoreModel directly
score = float(out.pred_score.detach().cpu().reshape(-1)[0])
```

**Critical:** `model.pre_processor` is NOT called. It applies `Resize(256×256) + ImageNet Normalize`, which shifts all scores ~28 points higher and makes the P99 threshold invalid. This was discovered by comparing calibration CSV scores (~47 mean) against the pre_processor path (~75 mean) and verified on all 150 test images.

Pipeline verification results (all 12 available real images):
- Notebook vs app score diff: **0.000000** (exact match)
- Normal test images mean: **47.81** vs calibration mean **47.31** — consistent

---

## 150-image evaluation results

**Dataset:** MVTec AD cable test set — 58 normal + 92 defective across 8 defect types.
**Thresholds:** P90 and P99 were NOT tuned on this test set. Calibrated solely on 45 held-out `cable/train/good` images.

### AUROC

| Our result | Notebook reported | Difference |
|---|---|---|
| **0.8861** | 0.8859 | +0.0002 |

### Confusion matrices and metrics

| Metric | P90 = 51.171 | P99 = 55.907 (active) |
|---|---|---|
| TP | 68 | 37 |
| FP | 6 | 2 |
| TN | 52 | 56 |
| FN | 24 | 55 |
| Precision | 0.9189 | 0.9487 |
| Recall (sensitivity) | 0.7391 | 0.4022 |
| Specificity | 0.8966 | 0.9655 |
| F1 score | 0.8193 | 0.5649 |
| False positive rate | 0.1034 | 0.0345 |

### Per-defect recall

| Defect type | N | P90 recall | P99 recall | Notes |
|---|---|---|---|---|
| bent_wire | 13 | **1.000** | **0.923** | Well detected at both thresholds |
| missing_cable | 12 | **1.000** | **1.000** | Well detected at both thresholds |
| combined | 11 | 0.909 | 0.636 | Moderate at P99 |
| poke_insulation | 10 | 0.800 | 0.400 | Moderate at P99 |
| cut_outer_insulation | 10 | 0.700 | **0.000** | ⚠ Not detected at P99 |
| missing_wire | 10 | 0.700 | 0.100 | ⚠ Poor at P99 |
| cut_inner_insulation | 14 | 0.571 | **0.071** | ⚠ Poor at both thresholds |
| cable_swap | 12 | **0.250** | **0.000** | ⚠ Very poor — scores overlap normals |

### Score distributions

| Group | N | Mean | Std | Min | Max |
|---|---|---|---|---|---|
| Calibration normals | 45 | 47.31 | 2.90 | 43.37 | 57.41 |
| Test normals | 58 | 47.81 | 2.91 | 43.95 | 57.18 |
| Test defects | 92 | 54.35 | 4.42 | 45.29 | 63.15 |

---

## Known limitations

**Threshold is PROVISIONAL (P99 = 55.907).**
Calibrated on 45 `cable/train/good` images from an approximate coreset pipeline.
It has not been independently validated. The UI always displays this warning.
Do not use for production decisions.

**cable_swap and cut-insulation defects have poor recall,** especially at P99:
- `cable_swap` recall: 0.25 (P90), 0.00 (P99). Scores overlap with normal range.
- `cut_inner_insulation` recall: 0.57 (P90), 0.07 (P99). Subtle visual defect.
- `cut_outer_insulation` recall: 0.70 (P90), 0.00 (P99). Also low-contrast.

**P90 vs P99 trade-off:**
- P90 gives recall=0.74 at FPR=0.10 — better detection, more false alarms.
- P99 gives recall=0.40 at FPR=0.035 — higher precision, many defects missed.
- Neither threshold has been tuned on the test set. P90 is likely better for
  operational use but requires separate validation before adoption.

**This is an experimental prototype**, not a validated production system.
The approximate coreset pipeline and synthetic test conditions do not establish
robustness to real factory images, unseen defect types, or lighting variation.

---

## API endpoints

### `GET /health`
Always returns HTTP 200. Reports model readiness, checkpoint path, threshold values, and any load errors.

```json
{
  "status": "ok",
  "model_ready": true,
  "load_method": "checkpoint",
  "active_threshold": 55.907,
  "active_threshold_label": "provisional_p99_approx",
  "all_thresholds": {
    "provisional_p90_approx": 51.171,
    "provisional_p95_approx": 52.063,
    "provisional_p99_approx": 55.907,
    "provisional_max_approx": 57.415
  },
  "expected_memory_bank_shape": [4582, 1536]
}
```

### `POST /inspect`
Accepts `multipart/form-data` with field `image` (PNG, JPG, BMP, TIFF, max 10 MB).

```json
{
  "anomaly_score": 48.3214,
  "threshold": 55.907,
  "threshold_label": "provisional_p99_approx",
  "verdict": "PASS",
  "load_method": "checkpoint",
  "warning": "Threshold is PROVISIONAL..."
}
```

Error responses: `400` (bad request), `415` (unsupported type), `422` (corrupt image), `500` (inference error), `503` (model not loaded).

---

## Running the tests

```bash
cd webapp
pip install -r requirements.txt   # or: pip install flask Pillow pytest
python -m pytest backend/tests/test_app.py -v
```

**48 tests, all passing.** Breakdown:
- `TestHealthNoModel` (6) — health endpoint without model
- `TestInspectNoModel` (3) — 503 response when model absent
- `TestInspectMockedModel` (10) — routing, validation, verdict logic
- `TestThresholdConstants` (5) — threshold values and ordering
- `TestCheckpointInspection` (5) — flat vs wrapped checkpoint format detection
- `TestCoresetLoader` (4) — coreset injection with synthetic tensors
- `TestRealCheckpoint` (9) — integration tests (require real checkpoint)
- `TestPreprocessingRegression` (6) — **guards against pre_processor mismatch returning**

The preprocessing regression tests are the critical guard. If `model.pre_processor` is accidentally re-introduced, `test_inspect_endpoint_uses_raw_pipeline` will fail immediately (it asserts score < 65 for a grey image; pre_processor path gives ~76).

---

## Results files

| File | Description |
|---|---|
| `results/cable_calibration_scores_approx.csv` | 45 normal calibration scores (source of thresholds) |
| `results/cable_test_150_scores.csv` | Per-image scores and predictions for all 150 test images |
| `results/cable_test_150_metrics.csv` | Confusion matrix and metrics at P90 and P99 |
| `results/cable_test_150_per_defect_recall.csv` | Recall by defect type at P90 and P99 |
| `results/cable_candidate_thresholds_approx.csv` | P90/P95/P99/max threshold values |
| `results/all_categories_baseline_summary.csv` | Baseline metrics across all 15 MVTec categories |

---

## What is and is not production ready

| Item | Status |
|---|---|
| Pipeline matches notebook (cell 44/46) | ✅ Verified — exact score match on all test images |
| Checkpoint loads correctly (strict=True, 0 missing keys) | ✅ Verified |
| AUROC matches notebook (0.8861 vs 0.8859) | ✅ Verified |
| 150-image evaluation complete | ✅ Done |
| Preprocessing regression tests | ✅ 6 tests guard against mismatch |
| Threshold independently validated | ❌ Provisional — 45 cal images, approx pipeline |
| cable_swap / cut-insulation recall adequate | ❌ 0–25% at P99, 25–57% at P90 |
| Validated on real factory images | ❌ MVTec AD only |
| Production deployment | ❌ Not claimed |
