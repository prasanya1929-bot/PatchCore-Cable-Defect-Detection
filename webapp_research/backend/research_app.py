"""
research_app.py — PatchCore Research Threshold Demonstration
=============================================================
Port: 5001  (original app remains on 5000, completely unchanged)

This backend exposes the verified research threshold values and allows
comparison of all 6 methods × 2 percentiles × 2 scopes through a single
/research_inspect endpoint.

Preprocessing:
  Standard path (angle=0 or no rotation): identical to original app.py —
    PIL RGB → float32/255 → CHW → model.model(tensor)
  Rotation path (angle ≠ 0, opt-in):
    PIL rotate(angle, BILINEAR, expand=False, black fill) →
    crop to side = floor(S/(sin|θ|+cos|θ|)) →
    resize to original dimensions (BILINEAR) →
    PIL RGB → float32/255 → CHW → model.model(tensor)
  This is the exact pipeline validated in the border-crop experiment.
  It is NEVER applied in the original app.

Model: same cable_patchcore_approx.ckpt, same memory bank, loaded fresh
(does not share state with the original app process).
"""

from __future__ import annotations

import base64
import io
import logging
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from flask import Flask, jsonify, request
from flask_cors import CORS
from PIL import Image

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT    = Path(__file__).resolve().parents[2]
CKPT    = Path(os.environ.get("RESEARCH_CHECKPOINT",
               str(ROOT / "webapp/models/cable_patchcore_approx.ckpt")))
CORESET = Path(os.environ.get("RESEARCH_CORESET",
               str(ROOT / "webapp/models/cable_coreset_approx.pt")))

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
EXPECTED_MEMORY_BANK_SHAPE = (4582, 1536)
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "tiff"}
VALID_METHODS     = ["1_GlobalOnly","2_ArithMean","3_Median",
                     "4_Minimax","5_PooledConformal","6_CrossCondWeighted"]
VALID_PERCENTILES = ["p90","p99"]
VALID_SCOPES      = ["rotation_only","all_25"]
VALID_CONTEXTS    = ["original","brightness","contrast",
                     "brightness_contrast","rotation","unknown"]
ROTATION_ANGLE_MIN, ROTATION_ANGLE_MAX = -45, 45

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Threshold configuration (loaded from verified CSVs)
# ---------------------------------------------------------------------------
from threshold_config import (
    get_thresholds, get_load_error, all_as_dict,
    threshold_value, METHOD_DISPLAY, METHOD_DESCRIPTION,
    RECOMMENDATION, RECOMMENDATION_RATIONALE,
)

_thresh_load_error: str | None = None
try:
    _thresholds = get_thresholds()
    _thresh_load_error = None
    log.info("Loaded %d threshold entries from research CSVs.", len(_thresholds))
except Exception as exc:
    _thresh_load_error = str(exc)
    log.error("Failed to load thresholds: %s", _thresh_load_error)

# ---------------------------------------------------------------------------
# Model state
# ---------------------------------------------------------------------------
_model               = None
_device: torch.device | None = None
_model_load_error: str | None = None
_load_method: str | None = None


def _build_patchcore():
    from anomalib.models import Patchcore
    return Patchcore(backbone="wide_resnet50_2", layers=["layer2", "layer3"],
                     pre_trained=True, coreset_sampling_ratio=0.1, num_neighbors=9)


def _load_model() -> None:
    global _model, _device, _model_load_error, _load_method
    if CKPT.exists():
        try:
            ckpt_data = torch.load(CKPT, map_location="cpu", weights_only=False)
            model = _build_patchcore()
            # Handle both flat state_dict and wrapped checkpoint
            state_dict = ckpt_data.get("state_dict", ckpt_data) \
                         if isinstance(ckpt_data, dict) and "state_dict" in ckpt_data \
                         else ckpt_data
            res = model.load_state_dict(state_dict, strict=True)
            assert not res.missing_keys and not res.unexpected_keys
            _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model   = model.to(_device)
            model.eval()
            bank = model.model.memory_bank
            assert tuple(bank.shape) == EXPECTED_MEMORY_BANK_SHAPE
            assert torch.isfinite(bank).all().item()
            _model       = model
            _load_method = "checkpoint"
            log.info("Research app: model loaded. device=%s bank=%s", _device, tuple(bank.shape))
            return
        except Exception as exc:
            _model_load_error = f"Checkpoint load failed: {exc}"
            log.error(_model_load_error)
            return
    _model_load_error = f"Checkpoint not found: {CKPT}"
    log.warning(_model_load_error)


# ---------------------------------------------------------------------------
# Preprocessing helpers
# ---------------------------------------------------------------------------

def _standard_preprocess(pil_image: Image.Image) -> torch.Tensor:
    """
    Identical to original app.py:
    PIL RGB → float32/255 → CHW → (1,C,H,W).
    No resize.  No normalization.
    """
    rgb = pil_image.convert("RGB")
    arr = np.array(rgb, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(_device)


def _rotation_crop_preprocess(pil_image: Image.Image,
                               angle_deg: float) -> Image.Image:
    """
    Validated border-crop rotation pipeline from border-crop experiment.
    1. Rotate (PIL BILINEAR, expand=False, black fill)
    2. Centre-crop to largest axis-aligned square with zero fill pixels:
         side = floor(S / (sin|θ| + cos|θ|))
    3. Resize back to original dimensions (BILINEAR)
    """
    if angle_deg == 0.0:
        return pil_image.copy()

    W, H = pil_image.size
    assert W == H, f"Research app assumes square images; got {W}×{H}"

    # Step 1: rotate
    rotated = pil_image.rotate(angle_deg, resample=Image.BILINEAR,
                                expand=False, fillcolor=(0, 0, 0))

    # Step 2: crop
    a = abs(angle_deg) * math.pi / 180.0
    crop_side = int(math.floor(W / (math.sin(a) + math.cos(a))))
    cx, cy = W // 2, H // 2
    half   = crop_side // 2
    left   = max(0, cx - half)
    top    = max(0, cy - half)
    right  = min(W, left + crop_side)
    bottom = min(H, top  + crop_side)
    cropped = rotated.crop((left, top, right, bottom))

    # Step 3: resize
    resized = cropped.resize((W, H), Image.BILINEAR)
    return resized


# ---------------------------------------------------------------------------
# Heatmap helpers (same logic as original app.py Phase 3)
# ---------------------------------------------------------------------------
_JET_R = np.array([0,0,0,0,0.5,1,1,1,0.5], dtype=np.float32)
_JET_G = np.array([0,0,0.5,1,1,1,0.5,0,0], dtype=np.float32)
_JET_B = np.array([0.5,1,1,0.5,0,0,0,0,0], dtype=np.float32)
_JET_X = np.linspace(0, 1, len(_JET_R), dtype=np.float32)


def _apply_jet(arr_01: np.ndarray) -> np.ndarray:
    r = np.interp(arr_01, _JET_X, _JET_R)
    g = np.interp(arr_01, _JET_X, _JET_G)
    b = np.interp(arr_01, _JET_X, _JET_B)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def _make_heatmap_b64(anomaly_map: torch.Tensor,
                      orig_w: int, orig_h: int,
                      orig_pil: Image.Image | None = None,
                      alpha: float = 0.55) -> tuple[str | None, str | None]:
    am = anomaly_map.squeeze().float().cpu().numpy()
    lo = float(np.percentile(am, 1))
    hi = float(np.percentile(am, 99))
    if hi <= lo:
        hi = lo + 1e-6
    am_norm    = np.clip((am - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
    hmap_arr   = _apply_jet(am_norm)
    hmap_pil   = Image.fromarray(hmap_arr, "RGB").resize((orig_w, orig_h), Image.BILINEAR)
    buf_h      = io.BytesIO()
    hmap_pil.save(buf_h, format="PNG", optimize=True)
    h_b64      = base64.b64encode(buf_h.getvalue()).decode("ascii")
    if orig_pil is not None:
        base_rgb = orig_pil.convert("RGB").resize((orig_w, orig_h))
        overlay  = Image.blend(base_rgb, hmap_pil, alpha=alpha)
        buf_o    = io.BytesIO()
        overlay.save(buf_o, format="PNG", optimize=True)
        o_b64    = base64.b64encode(buf_o.getvalue()).decode("ascii")
    else:
        o_b64 = None
    return h_b64, o_b64


# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
CORS(app)


def _allowed(filename: str) -> bool:
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    return ext in ALLOWED_EXTENSIONS


# ── /health ──────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return jsonify({
        "status": "ok",
        "app": "research_app",
        "port": 5001,
        "model_ready": _model is not None,
        "load_method": _load_method,
        "checkpoint": str(CKPT),
        "device": str(_device) if _device else None,
        "model_load_error": _model_load_error,
        "threshold_config_ok": _thresh_load_error is None,
        "threshold_config_error": _thresh_load_error,
        "n_threshold_entries": len(_thresholds) if _thresh_load_error is None else 0,
        "valid_methods": VALID_METHODS,
        "valid_percentiles": VALID_PERCENTILES,
        "valid_scopes": VALID_SCOPES,
        "valid_contexts": VALID_CONTEXTS,
        "original_app_unchanged": True,
    }), 200


# ── /thresholds ───────────────────────────────────────────────────────────────
@app.get("/thresholds")
def thresholds():
    """Return all 24 threshold entries with values and CIs."""
    if _thresh_load_error:
        return jsonify({"error": "Threshold config failed to load.",
                        "detail": _thresh_load_error}), 503
    return jsonify({
        "entries": all_as_dict(),
        "source_note": (
            "All values loaded from verified research CSV files. "
            "No values are hard-coded. CIs from grouped bootstrap "
            "(5000 resamples of 45 calibration image IDs)."
        ),
    }), 200


# ── /recommend ────────────────────────────────────────────────────────────────
@app.get("/recommend")
def recommend():
    """
    GET /recommend?context=brightness_contrast&percentile=p90&scope=all_25
    Returns recommended method and rationale without running inference.
    Does NOT change user's current selection.
    """
    context    = request.args.get("context", "unknown").lower()
    percentile = request.args.get("percentile", "p90").upper()
    scope      = request.args.get("scope", "all_25")

    if context not in VALID_CONTEXTS:
        return jsonify({"error": f"Invalid context. Valid: {VALID_CONTEXTS}"}), 400
    if percentile.lower() not in VALID_PERCENTILES:
        return jsonify({"error": f"Invalid percentile. Valid: {VALID_PERCENTILES}"}), 400
    if scope not in VALID_SCOPES:
        return jsonify({"error": f"Invalid scope. Valid: {VALID_SCOPES}"}), 400

    rec_method = RECOMMENDATION.get(context, "1_GlobalOnly")
    rec_thresh = threshold_value(rec_method, percentile, scope)
    rationale  = RECOMMENDATION_RATIONALE.get(context, "")

    return jsonify({
        "context": context,
        "recommended_method": rec_method,
        "recommended_method_display": METHOD_DISPLAY[rec_method],
        "recommended_threshold": rec_thresh,
        "percentile": percentile,
        "scope": scope,
        "rationale": rationale,
        "note": "This recommendation does not change your current selection.",
    }), 200


# ── /research_inspect ─────────────────────────────────────────────────────────
@app.post("/research_inspect")
def research_inspect():
    """
    POST multipart/form-data, field 'image'

    Query params:
      method=1_GlobalOnly|2_ArithMean|3_Median|4_Minimax|
             5_PooledConformal|6_CrossCondWeighted  (default: 1_GlobalOnly)
      percentile=p90|p99                            (default: p90)
      scope=rotation_only|all_25                    (default: all_25)
      context=original|brightness|contrast|...      (optional, for display only)
      rotation_angle=0                              (default: 0, range −45..+45)

    Returns:
      anomaly_score, threshold, threshold_method, threshold_percentile,
      threshold_scope, threshold_ci_lo, threshold_ci_hi, threshold_ci_note,
      verdict, heatmap_b64, overlay_b64,
      inference_time_ms, rotation_applied, rotation_angle_deg,
      recommended_method (for chosen context), all_method_verdicts,
      warning
    """
    # -- model availability --
    if _model is None:
        return jsonify({"error": "Model not available.",
                        "detail": _model_load_error or "Unknown."}), 503
    if _thresh_load_error:
        return jsonify({"error": "Threshold config not loaded.",
                        "detail": _thresh_load_error}), 503

    # -- parse and validate query params --
    method_param = request.args.get("method",     "1_GlobalOnly")
    pct_param    = request.args.get("percentile", "p90").lower()
    scope_param  = request.args.get("scope",      "all_25")
    context      = request.args.get("context",    "unknown").lower()
    angle_str    = request.args.get("rotation_angle", "0")

    if method_param not in VALID_METHODS:
        return jsonify({"error": f"Invalid method. Valid: {VALID_METHODS}"}), 400
    if pct_param not in VALID_PERCENTILES:
        return jsonify({"error": f"Invalid percentile. Valid: {VALID_PERCENTILES}"}), 400
    if scope_param not in VALID_SCOPES:
        return jsonify({"error": f"Invalid scope. Valid: {VALID_SCOPES}"}), 400
    if context not in VALID_CONTEXTS:
        return jsonify({"error": f"Invalid context. Valid: {VALID_CONTEXTS}"}), 400
    try:
        rotation_angle = float(angle_str)
    except ValueError:
        return jsonify({"error": "rotation_angle must be a number."}), 400
    if not (ROTATION_ANGLE_MIN <= rotation_angle <= ROTATION_ANGLE_MAX):
        return jsonify({"error": f"rotation_angle must be in [{ROTATION_ANGLE_MIN}, {ROTATION_ANGLE_MAX}]."}), 400

    # -- file upload --
    if "image" not in request.files:
        return jsonify({"error": "No 'image' field in request."}), 400
    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400
    if not _allowed(file.filename):
        return jsonify({"error": f"Unsupported file type. Allowed: {sorted(ALLOWED_EXTENSIONS)}."}), 415

    try:
        raw       = file.read()
        pil_image = Image.open(io.BytesIO(raw))
        pil_image.verify()
        pil_image = Image.open(io.BytesIO(raw))
    except Exception as exc:
        return jsonify({"error": "Could not decode image.", "detail": str(exc)}), 422

    orig_w, orig_h = pil_image.size

    # -- preprocessing --
    rotation_applied = (rotation_angle != 0.0)
    try:
        if rotation_applied:
            # Only square images are supported for crop geometry
            if orig_w != orig_h:
                return jsonify({
                    "error": f"Border-crop rotation requires a square image; "
                             f"got {orig_w}×{orig_h}. Resize to square before uploading."
                }), 422
            processed_pil = _rotation_crop_preprocess(pil_image, rotation_angle)
        else:
            processed_pil = pil_image

        t0     = time.perf_counter()
        with torch.inference_mode():
            tensor = _standard_preprocess(processed_pil)
            output = _model.model(tensor)
        inference_ms = round((time.perf_counter() - t0) * 1000, 1)

        score: float = float(output.pred_score.detach().cpu().reshape(-1)[0])
        if not torch.isfinite(torch.tensor(score)):
            return jsonify({"error": "Non-finite score returned."}), 500

        raw_am = getattr(output, "anomaly_map", None)
        if raw_am is not None and isinstance(raw_am, torch.Tensor) and raw_am.numel() > 0:
            heatmap_b64, overlay_b64 = _make_heatmap_b64(
                raw_am, orig_w, orig_h, orig_pil=pil_image)
        else:
            heatmap_b64 = overlay_b64 = None

    except Exception as exc:
        log.exception("Inference failed.")
        return jsonify({"error": "Inference failed.", "detail": str(exc)}), 500

    # -- threshold resolution --
    pct_upper  = pct_param.upper()   # "P90" or "P99"
    entry      = _thresholds[(method_param, pct_upper, scope_param)]
    thresh_val = entry.value
    verdict    = "DEFECT" if score >= thresh_val else "PASS"

    # -- all-method verdicts for the chosen percentile/scope (informational) --
    all_verdicts = {}
    for m in VALID_METHODS:
        t = _thresholds[(m, pct_upper, scope_param)].value
        all_verdicts[m] = {
            "threshold": t,
            "verdict":   "DEFECT" if score >= t else "PASS",
            "display":   METHOD_DISPLAY[m],
        }

    # -- recommendation for chosen context (display only, does not override) --
    rec_method = RECOMMENDATION.get(context, "1_GlobalOnly")

    return jsonify({
        # --- core result ---
        "anomaly_score":        round(score, 4),
        "threshold":            thresh_val,
        "threshold_method":     method_param,
        "threshold_method_display": METHOD_DISPLAY[method_param],
        "threshold_percentile": pct_upper,
        "threshold_scope":      scope_param,
        "threshold_ci_lo":      entry.ci_lo,
        "threshold_ci_hi":      entry.ci_hi,
        "threshold_ci_width":   entry.ci_width,
        "threshold_ci_note":    entry.ci_note,
        "verdict":              verdict,
        # --- heatmap ---
        "heatmap_b64":          heatmap_b64,
        "overlay_b64":          overlay_b64,
        "heatmap_width":        orig_w,
        "heatmap_height":       orig_h,
        # --- latency and preprocessing ---
        "inference_time_ms":    inference_ms,
        "rotation_applied":     rotation_applied,
        "rotation_angle_deg":   rotation_angle,
        "preprocessing_note": (
            "Border-crop rotation applied: rotate→crop to S/(sin|θ|+cos|θ|)→resize."
            if rotation_applied else
            "Standard pipeline: PIL→float32/255→CHW (identical to original app)."
        ),
        # --- recommendation (display only) ---
        "recommended_method":    rec_method,
        "recommended_display":   METHOD_DISPLAY[rec_method],
        "recommendation_rationale": RECOMMENDATION_RATIONALE.get(context, ""),
        "context":               context,
        # --- all-method comparison ---
        "all_method_verdicts":   all_verdicts,
        # --- disclaimer ---
        "warning": (
            "Research demonstration. Thresholds from verified calibration on 45 normal images. "
            "Not validated for production. AUROC (model discrimination) is "
            "threshold-independent; threshold choice affects recall/FPR tradeoff only."
        ),
    })


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    _load_model()
    if _thresh_load_error:
        log.error("Cannot start: %s", _thresh_load_error)
        raise SystemExit(1)
    app.run(host="0.0.0.0", port=5001, debug=False)
