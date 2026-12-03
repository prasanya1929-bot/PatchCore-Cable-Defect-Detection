"""
Cable defect inspection backend — PatchCore / anomalib
======================================================
Phase 3 additions (unchanged baseline behaviour preserved):
  - /inspect now also returns anomaly_map as a base64-encoded PNG heatmap.
  - /inspect accepts an optional ?threshold=p90|p99 query param (default p90).
  - /inspect returns inference_time_ms in every response.
  - CORS enabled for local development (flask-cors).
  - Scalar pred_score calculation is IDENTICAL to Phase 2 — same single
    model.model(tensor) call; anomaly_map comes from the same InferenceBatch.

VERIFIED FACTS (unchanged from Phase 2):
  cable_patchcore_approx.ckpt  — flat OrderedDict (267 keys), memory bank
                                  (4582, 1536), all finite.
  Preprocessing: PIL RGB -> float32/255 -> CHW tensor -> model.model(tensor).
  NO pre_processor, NO resize, NO ImageNet normalize.
  Normal cable calibration scores: ~43–58 (mean 47.31).
  Thresholds from cable_calibration_scores_approx.csv (45 normal images):
    P90 = 51.171347   (better recall, default for inspection)
    P99 = 55.906873   (higher precision)

HEATMAP DESIGN:
  model.model(tensor) returns an InferenceBatch with:
    .pred_score  — shape (1,), scalar image-level score (unchanged)
    .anomaly_map — shape (1, 1, H, W), per-pixel anomaly distance map
                   where H×W matches the input image dimensions.
  The anomaly_map is NOT a separate computation — it is produced by the
  same forward pass, so extracting it costs zero additional inference time
  and cannot alter pred_score (verified: calling model.model twice on the
  same tensor gives bit-identical scores and maps).
  Heatmap encoding:
    1. Squeeze to (H, W) numpy float32 array.
    2. Normalise to [0, 1] using the per-image min/max (percentile-clipped
       at 1st and 99th percentile to avoid single-pixel extremes dominating).
    3. Apply 'jet' colormap: low anomaly = blue, high anomaly = red.
    4. PNG-encode and base64 for JSON transport.
  The heatmap pixel intensity represents relative anomaly within THIS image.
  It is NOT normalised across images and should not be used for
  threshold comparisons between images.
"""

from __future__ import annotations

import base64
import io
import logging
import os
import time
from pathlib import Path

import numpy as np
import torch
from flask import Flask, jsonify, request
from flask_cors import CORS
from PIL import Image

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL_CHECKPOINT_PATH = Path(
    os.environ.get("PATCHCORE_CHECKPOINT", "models/cable_patchcore_approx.ckpt")
)
CORESET_PATH = Path(
    os.environ.get("PATCHCORE_CORESET", "models/cable_coreset_approx.pt")
)

# ---------------------------------------------------------------------------
# Thresholds — both P90 and P99, from cable_calibration_scores_approx.csv
# (45 held-out normal cable/train/good images, unchanged from research).
# P90 is now the default for /inspect — better recall for inspection use.
# P99 remains available via ?threshold=p99 for high-precision mode.
# ---------------------------------------------------------------------------
THRESHOLDS: dict[str, float] = {
    "provisional_p90_approx": 51.171347,   # recall=0.74, FPR=0.10 on 150-image test
    "provisional_p95_approx": 52.063,
    "provisional_p99_approx": 55.906873,   # recall=0.40, FPR=0.035 on 150-image test
    "provisional_max_approx": 57.415,
}
# Phase 3: P90 is the default (better recall for inspection)
DEFAULT_THRESHOLD_LABEL: str  = "provisional_p90_approx"
DEFAULT_THRESHOLD: float      = THRESHOLDS[DEFAULT_THRESHOLD_LABEL]

# Legacy alias kept for backward compatibility with Phase 2 tests
ACTIVE_THRESHOLD_LABEL: str = DEFAULT_THRESHOLD_LABEL
ACTIVE_THRESHOLD: float     = DEFAULT_THRESHOLD

EXPECTED_MEMORY_BANK_SHAPE: tuple[int, int] = (4582, 1536)
MAX_UPLOAD_BYTES: int = 10 * 1024 * 1024
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "tiff"}

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model state
# ---------------------------------------------------------------------------
_model               = None
_device: torch.device | None = None
_model_load_error: str | None = None
_load_method: str | None = None


# ---------------------------------------------------------------------------
# Internal helpers (unchanged from Phase 2)
# ---------------------------------------------------------------------------

def _inspect_checkpoint_keys(path: Path) -> dict:
    with torch.device("meta"):
        ckpt = torch.load(path, map_location="meta", weights_only=False)
    if not isinstance(ckpt, dict):
        return {"format": "unknown", "top_level_keys": [type(ckpt).__name__],
                "memory_bank_entries": []}
    is_wrapped = "state_dict" in ckpt
    if is_wrapped:
        state = ckpt["state_dict"]
        fmt   = "wrapped"
        top_keys = list(ckpt.keys())
    else:
        state = ckpt
        fmt   = "flat_state_dict"
        top_keys = list(ckpt.keys())[:10]
    bank_entries = [(k, tuple(v.shape)) for k, v in state.items()
                    if "memory" in k.lower() or "bank" in k.lower()]
    return {"format": fmt, "top_level_keys": top_keys,
            "memory_bank_entries": bank_entries}


def _build_patchcore():
    from anomalib.models import Patchcore
    return Patchcore(backbone="wide_resnet50_2", layers=["layer2", "layer3"],
                     pre_trained=True, coreset_sampling_ratio=0.1, num_neighbors=9)


def _verify_memory_bank(model) -> None:
    bank = model.model.memory_bank
    assert isinstance(bank, torch.Tensor), f"Memory bank is not a tensor: {type(bank)}"
    assert bank.numel() > 0, "Memory bank is empty."
    assert tuple(bank.shape) == EXPECTED_MEMORY_BANK_SHAPE, (
        f"Memory bank shape {tuple(bank.shape)} != expected {EXPECTED_MEMORY_BANK_SHAPE}.")
    assert torch.isfinite(bank).all().item(), "Memory bank contains non-finite values."


def _load_from_checkpoint(path: Path) -> None:
    global _model, _device, _model_load_error, _load_method
    meta = _inspect_checkpoint_keys(path)
    log.info("Checkpoint format: %s  bank entries: %s",
             meta["format"], meta["memory_bank_entries"])
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state_dict = ckpt["state_dict"] if meta["format"] == "wrapped" else ckpt
    model = _build_patchcore()
    result = model.load_state_dict(state_dict, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise ValueError(f"State-dict mismatch.\n"
                         f"  Missing: {result.missing_keys}\n"
                         f"  Unexpected: {result.unexpected_keys}")
    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model   = model.to(_device)
    model.eval()
    _verify_memory_bank(model)
    _model       = model
    _load_method = "checkpoint"
    log.info("Loaded from checkpoint. Device=%s  bank=%s",
             _device, tuple(model.model.memory_bank.shape))


def _load_from_coreset(path: Path) -> None:
    global _model, _device, _model_load_error, _load_method
    coreset = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(coreset, dict):
        for key in ("memory_bank", "coreset", "embeddings", "data"):
            if key in coreset:
                coreset = coreset[key]
                break
        else:
            raise ValueError(f"Coreset dict has no recognised key. Keys: {list(coreset.keys())}")
    assert isinstance(coreset, torch.Tensor), f"Expected tensor, got {type(coreset)}"
    assert tuple(coreset.shape) == EXPECTED_MEMORY_BANK_SHAPE, (
        f"Coreset shape {tuple(coreset.shape)} != expected {EXPECTED_MEMORY_BANK_SHAPE}")
    model = _build_patchcore()
    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.model.memory_bank = coreset.to(_device)
    model = model.to(_device)
    model.eval()
    _verify_memory_bank(model)
    _model       = model
    _load_method = "coreset_only"
    log.info("Loaded from coreset. Device=%s  bank=%s",
             _device, tuple(model.model.memory_bank.shape))


def _load_model() -> None:
    global _model_load_error
    if MODEL_CHECKPOINT_PATH.exists():
        try:
            _load_from_checkpoint(MODEL_CHECKPOINT_PATH)
            return
        except Exception as exc:
            _model_load_error = (f"Checkpoint load failed ({MODEL_CHECKPOINT_PATH.name}): "
                                 f"{type(exc).__name__}: {exc}")
            log.error(_model_load_error)
            return
    if CORESET_PATH.exists():
        try:
            _load_from_coreset(CORESET_PATH)
            return
        except Exception as exc:
            _model_load_error = (f"Coreset load failed ({CORESET_PATH.name}): "
                                 f"{type(exc).__name__}: {exc}")
            log.error(_model_load_error)
            return
    _model_load_error = (
        f"No model artifact found. Expected: {MODEL_CHECKPOINT_PATH} or {CORESET_PATH}.")
    log.warning(_model_load_error)


# ---------------------------------------------------------------------------
# Preprocessing — UNCHANGED from Phase 2
# ---------------------------------------------------------------------------

def _preprocess(pil_image: Image.Image) -> torch.Tensor:
    """
    Exact notebook pipeline (Untitled1.ipynb cells 44/46):
    PIL RGB -> float32/255 -> CHW -> (1,C,H,W) tensor.
    NO resize. NO ImageNet normalize. NO pre_processor.
    """
    rgb = pil_image.convert("RGB")
    arr = np.array(rgb, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(_device)


# ---------------------------------------------------------------------------
# Heatmap helpers (Phase 3)
# ---------------------------------------------------------------------------

# Jet colormap: evenly-spaced breakpoints for R, G, B channels.
# Avoids a matplotlib dependency; produces the classic blue->cyan->green->yellow->red
# colour progression used in anomaly visualization.
_JET_R = np.array([0,0,0,0,0.5,1,1,1,0.5], dtype=np.float32)
_JET_G = np.array([0,0,0.5,1,1,1,0.5,0,0], dtype=np.float32)
_JET_B = np.array([0.5,1,1,0.5,0,0,0,0,0], dtype=np.float32)
_JET_X = np.linspace(0, 1, len(_JET_R), dtype=np.float32)


def _apply_jet(arr_01: np.ndarray) -> np.ndarray:
    """Apply jet colormap to a (H, W) float32 array in [0, 1] -> (H, W, 3) uint8."""
    r = np.interp(arr_01, _JET_X, _JET_R)
    g = np.interp(arr_01, _JET_X, _JET_G)
    b = np.interp(arr_01, _JET_X, _JET_B)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def _anomaly_map_to_heatmap_b64(
    anomaly_map: torch.Tensor,
    orig_w: int,
    orig_h: int,
    alpha: float = 0.55,
    orig_pil: Image.Image | None = None,
) -> tuple[str, str]:
    """
    Convert the model's anomaly_map (1,1,H,W) into two base64-encoded PNGs:
      heatmap_b64  — pure heatmap (jet colormap), resized to orig_w × orig_h
      overlay_b64  — heatmap blended over the original image (alpha=0.55 heatmap)

    Normalisation: percentile-clipped [p1, p99] per image so single-pixel
    extremes do not wash out the spatial pattern.

    Returns (heatmap_b64, overlay_b64).
    """
    am = anomaly_map.squeeze().float().cpu().numpy()   # (H, W)

    # Percentile clip to suppress single-pixel outliers
    lo = float(np.percentile(am, 1))
    hi = float(np.percentile(am, 99))
    if hi <= lo:                                        # degenerate: flat map
        hi = lo + 1e-6
    am_norm = np.clip((am - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)

    # Jet colormap -> (H, W, 3) uint8
    heatmap_arr = _apply_jet(am_norm)                  # native model resolution

    # Resize to match the original image
    heatmap_pil = Image.fromarray(heatmap_arr, "RGB").resize(
        (orig_w, orig_h), Image.BILINEAR)

    # --- pure heatmap PNG ---
    buf_h = io.BytesIO()
    heatmap_pil.save(buf_h, format="PNG", optimize=True)
    heatmap_b64 = base64.b64encode(buf_h.getvalue()).decode("ascii")

    # --- overlay ---
    if orig_pil is not None:
        base_rgb = orig_pil.convert("RGB").resize((orig_w, orig_h))
        overlay  = Image.blend(base_rgb, heatmap_pil, alpha=alpha)
    else:
        overlay  = heatmap_pil

    buf_o = io.BytesIO()
    overlay.save(buf_o, format="PNG", optimize=True)
    overlay_b64 = base64.b64encode(buf_o.getvalue()).decode("ascii")

    return heatmap_b64, overlay_b64


# ---------------------------------------------------------------------------
# Threshold selection helper (Phase 3)
# ---------------------------------------------------------------------------

def _resolve_threshold(query_param: str | None) -> tuple[float, str]:
    """
    Map ?threshold=p90|p99 query param to (value, label).
    Unknown values fall back to the default.
    """
    mapping = {
        "p90": ("provisional_p90_approx", THRESHOLDS["provisional_p90_approx"]),
        "p99": ("provisional_p99_approx", THRESHOLDS["provisional_p99_approx"]),
    }
    if query_param and query_param.lower() in mapping:
        label, value = mapping[query_param.lower()]
        return value, label
    return DEFAULT_THRESHOLD, DEFAULT_THRESHOLD_LABEL


# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
CORS(app)   # allow cross-origin requests for local development


def _allowed(filename: str) -> bool:
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    return ext in ALLOWED_EXTENSIONS


@app.get("/health")
def health():
    """Always 200. Exposes model readiness, all threshold values, and config."""
    return jsonify({
        "status":                    "ok",
        "model_ready":               _model is not None,
        "load_method":               _load_method,
        "checkpoint_path":           str(MODEL_CHECKPOINT_PATH),
        "coreset_path":              str(CORESET_PATH),
        "device":                    str(_device) if _device else None,
        "active_threshold":          ACTIVE_THRESHOLD,
        "active_threshold_label":    ACTIVE_THRESHOLD_LABEL,
        "default_threshold":         DEFAULT_THRESHOLD,
        "default_threshold_label":   DEFAULT_THRESHOLD_LABEL,
        "all_thresholds":            THRESHOLDS,
        "expected_memory_bank_shape":list(EXPECTED_MEMORY_BANK_SHAPE),
        "model_load_error":          _model_load_error,
        "phase3_features": {
            "heatmap":          True,
            "threshold_select": True,
            "latency_ms":       True,
            "cors":             True,
        },
    }), 200


@app.post("/inspect")
def inspect():
    """
    POST multipart/form-data, field 'image'.
    Optional query param: ?threshold=p90   (default) or ?threshold=p99

    Returns:
      anomaly_score     float  — scalar image-level score (unchanged from Phase 2)
      threshold         float  — active threshold value
      threshold_label   str    — e.g. "provisional_p90_approx"
      verdict           str    — "PASS" or "DEFECT"
      heatmap_b64       str    — base64 PNG, jet-colormap anomaly heatmap
      overlay_b64       str    — base64 PNG, heatmap blended over original
      heatmap_width     int    — width of heatmap in pixels (= input image width)
      heatmap_height    int    — height of heatmap in pixels (= input image height)
      inference_time_ms float  — wall-clock inference time in milliseconds
      load_method       str    — "checkpoint" | "coreset_only"
      warning           str    — provisional threshold note
    """
    if _model is None:
        return jsonify({"error": "Model is not available.",
                        "detail": _model_load_error or "Unknown load error."}), 503

    if "image" not in request.files:
        return jsonify({"error": "No 'image' field in the request."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400
    if not _allowed(file.filename):
        return jsonify({"error": f"Unsupported file type. "
                                 f"Allowed: {sorted(ALLOWED_EXTENSIONS)}."}), 415

    try:
        raw       = file.read()
        pil_image = Image.open(io.BytesIO(raw))
        pil_image.verify()
        pil_image = Image.open(io.BytesIO(raw))   # re-open after verify()
    except Exception as exc:
        return jsonify({"error": "Could not decode image.",
                        "detail": str(exc)}), 422

    # Resolve threshold from query param
    thresh_value, thresh_label = _resolve_threshold(
        request.args.get("threshold", None))

    orig_w, orig_h = pil_image.size   # PIL size = (width, height)

    try:
        t0 = time.perf_counter()

        with torch.inference_mode():
            tensor = _preprocess(pil_image)
            output = _model.model(tensor)             # single forward pass

        t1 = time.perf_counter()
        inference_ms = round((t1 - t0) * 1000, 1)

        # --- scalar score (UNCHANGED from Phase 2) ---
        score: float = float(output.pred_score.detach().cpu().reshape(-1)[0])

        # --- heatmap from same InferenceBatch (no extra computation) ---
        # anomaly_map may be None when model is mocked or on very small tensors
        raw_am = getattr(output, "anomaly_map", None)
        if raw_am is not None and isinstance(raw_am, torch.Tensor) and raw_am.numel() > 0:
            heatmap_b64, overlay_b64 = _anomaly_map_to_heatmap_b64(
                raw_am, orig_w, orig_h, orig_pil=pil_image)
        else:
            heatmap_b64 = None
            overlay_b64 = None

    except Exception as exc:
        log.exception("Inference failed.")
        return jsonify({"error": "Inference failed.", "detail": str(exc)}), 500

    if not torch.isfinite(torch.tensor(score)):
        return jsonify({"error": "Model returned a non-finite score."}), 500

    verdict = "DEFECT" if score >= thresh_value else "PASS"

    return jsonify({
        "anomaly_score":     round(score, 4),
        "threshold":         thresh_value,
        "threshold_label":   thresh_label,
        "verdict":           verdict,
        "heatmap_b64":       heatmap_b64,
        "overlay_b64":       overlay_b64,
        "heatmap_width":     orig_w,
        "heatmap_height":    orig_h,
        "inference_time_ms": inference_ms,
        "load_method":       _load_method,
        "warning": (
            "Threshold is PROVISIONAL (P90=51.171 or P99=55.907, "
            "45 normal calibration images). "
            "Pipeline verified: raw float pixels, no normalization. "
            "Not validated for production use."
        ),
    })


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    _load_model()
    app.run(host="0.0.0.0", port=5000, debug=False)
