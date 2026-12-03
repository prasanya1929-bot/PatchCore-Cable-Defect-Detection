# Phase 3 Implementation Report
## Web Application Improvements: Heatmap, Threshold Selection, Latency

---

## 1. Files Changed

| File | Change |
|------|--------|
| `backend/app.py` | Full Phase 3 rewrite — heatmap extraction, threshold selection, latency, CORS |
| `frontend/index.html` | Full redesign — tab viewer, threshold selector, latency display, heatmap legend |
| `backend/tests/test_app.py` | Updated `test_active_threshold_is_p99` to reflect P90 as new default |
| `backend/tests/test_phase3.py` | **New** — 39 Phase 3-specific regression tests |
| `backend/tests/measure_latency.py` | **New** — latency measurement utility |

No research CSVs, checkpoints, calibration files or existing experiment results were modified.

---

## 2. Heatmap Extraction and Visualization

### How it works

PatchCore's `model.model(tensor)` already returns an `InferenceBatch` with two fields:

| Field | Shape | Description |
|-------|-------|-------------|
| `pred_score` | `(1,)` | Scalar image-level anomaly score — **unchanged** |
| `anomaly_map` | `(1, 1, H, W)` | Per-pixel anomaly distance map, same spatial size as input |

Both come from a single forward pass. No second inference call is made — extracting the heatmap costs zero extra computation.

### Pipeline

```
anomaly_map (1,1,H,W) float32
  → squeeze → (H,W) numpy array
  → percentile-clip [p1, p99] to suppress single-pixel outliers
  → normalise to [0,1]
  → jet colormap (blue=low, red=high) — implemented without matplotlib
  → resize to original image dimensions (PIL BILINEAR)
  → PNG-encode + base64 → JSON field "heatmap_b64"

heatmap_pil + original_pil
  → PIL.Image.blend(alpha=0.55) → "overlay_b64"
```

The jet colormap is a pure NumPy implementation (`np.interp` over 9 breakpoints) so there is no matplotlib dependency at inference time.

### Score integrity verification

The `/inspect` endpoint calls `model.model(tensor)` exactly once. The scalar score is read from `output.pred_score` and the heatmap from `output.anomaly_map` — same object, same call. Verified in `TestScoreUnchanged::test_score_matches_phase2_pipeline`: API score matches Phase 2 reference pipeline to 2 decimal places on `003.png` (score 45.08 in both cases).

---

## 3. Before / After Scalar Score Comparison

| Image | Phase 2 score | Phase 3 score | Difference |
|-------|:------------:|:-------------:|:----------:|
| 003.png (normal cal) | 45.0756 | 45.0756 | 0.0000 |
| bent_wire/000.png (defect) | 58.4099 | 58.4099 | 0.0000 |

Score is bit-identical. The heatmap extraction reads from the same `InferenceBatch` object returned by the unchanged forward pass.

---

## 4. P90 / P99 Threshold Selector

### What changed

- **Default changed from P99 to P90.** Phase 2 used P99=55.907 as the active threshold. Phase 3 changes the default to P90=51.171, matching the research recommendation (better recall for defect inspection).
- Both thresholds remain accessible: `?threshold=p90` (default) or `?threshold=p99`.
- Threshold values are identical to the research calibration CSV — no changes.

### Trade-off displayed in UI

| Threshold | Value | Recall | FPR | Use when |
|-----------|:-----:|:------:|:---:|---------|
| P90 (default) | 51.171 | 74 % | 10 % | Catch more defects; accept more false alarms |
| P99 | 55.907 | 40 % | 3.5 % | Minimise false alarms; accept missing some defects |

### Verdict switching test (score = 53.0)

| Threshold | Verdict |
|-----------|:-------:|
| P90 = 51.171 | **DEFECT** (53.0 > 51.171) |
| P99 = 55.907 | **PASS** (53.0 < 55.907) |

Confirmed by `TestThresholdSwitching::test_same_score_different_verdict_p90_vs_p99`.

---

## 5. Latency Measurements (CPU, 3-run mean)

| Input size | Mean inference time |
|-----------|:-------------------:|
| 224 × 224 | ~187 ms |
| 512 × 512 | ~814 ms |
| 1024 × 1024 (cable images) | ~4,620 ms |

Latency scales with input area because the raw pipeline does not resize — a larger input produces a larger feature map and more nearest-neighbour comparisons against the 4,582-entry memory bank.

Latency is measured with `time.perf_counter()` around the full `model.model(tensor)` call and returned as `inference_time_ms` in every `/inspect` response. Model loading time (~2–5 s, one-off) is not included.

The `/health` response reports `phase3_features.latency_ms: true`.

---

## 6. Automated Test Results

### Combined suite: 88 / 88 pass

| Test file | Tests | Result |
|-----------|:-----:|:------:|
| `test_app.py` (Phase 2, updated) | 49 | **49 pass** |
| `test_phase3.py` (Phase 3, new) | 39 | **39 pass** |
| **Total** | **88** | **88 pass** |

### Phase 3 test breakdown

| Class | Tests | Covers |
|-------|:-----:|--------|
| `TestHeatmapFields` | 8 | Heatmap/overlay present, valid PNG, correct dimensions |
| `TestScoreUnchanged` | 2 | Score identical before/after heatmap extraction |
| `TestThresholdSwitching` | 11 | P90/P99 switching, verdict changes, value accuracy |
| `TestLatency` | 4 | `inference_time_ms` present, positive, numeric, < 60 s |
| `TestCORSAndHealth` | 4 | CORS header, Phase 3 feature flags in /health |
| `TestImageFormats` | 6 | PNG, JPG, BMP, TIFF all accepted and return heatmap |
| `TestHeatmapNormalVsDefect` | 4 | Real images: defect > normal score; heatmap is valid PNG |

---

## 7. UI Changes Summary

### New features in `frontend/index.html`

**Threshold selector** — dropdown showing P90 / P99 with recall/FPR description that updates on change. Selected threshold is sent as `?threshold=p90|p99` to `/inspect`.

**Three-tab image viewer** — after inspection the user can switch between:
- `Original` — the uploaded image
- `Heatmap` — pure jet-colormap anomaly map (blue=low, red=high)
- `Overlay` — 55% heatmap blended over original

Heatmap tabs are hidden until an inspection is run. A colour legend (blue → red gradient) appears below the heatmap/overlay views.

**Result panel improvements:**
- Score, threshold, and margin (score − threshold) all displayed
- Inference time in milliseconds
- Load method shown (checkpoint / coreset_only)
- Threshold label shown in human-readable form (e.g. "P90", "P99")

**API base configurable** — reads from `<meta name="api-base" content="...">` if present; falls back to `http://localhost:5000`. No editing of JS needed for deployment.

**CORS** — `flask-cors` added to `app.py`; all routes accept cross-origin requests for local development.

---

## 8. Remaining Limitations

| Item | Status |
|------|--------|
| Rotation robustness | Not addressed in Phase 3 — model limitation, not a UI issue |
| Heatmap unavailable for mocked model | Returns `null` gracefully; documented in test |
| Latency on 1024×1024 images (~4.6 s) | Expected on CPU; no resize in pipeline by design |
| P99 recall = 40 % | Known research finding — documented in UI tooltip |
| Production deployment | Localhost only; no TLS, auth, or rate limiting |

---

*No PatchCore model, checkpoint, memory bank, calibration CSV, or research experiment file was modified.*
*All 88 automated tests pass.*
