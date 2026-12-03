"""
LOCAL THRESHOLD IMPLEMENTATION
================================
Definition: A "local threshold" here is a CONDITION-SPECIFIC global threshold —
one calibrated per appearance condition using scores from normal calibration images
transformed under that same condition.

Why this definition (not patch-level):
  - The model returns one image-level pred_score per image (scalar float).
  - Patch-level anomaly maps exist but are not currently extracted in our pipeline.
  - "Local" in the literature for PatchCore appearance shifts means per-condition
    recalibration, which is exactly what the original notebook experiments used.
  - This is the defensible, reproducible interpretation given the available data.

Procedure:
  1. Take the 45 held-out normal calibration images.
  2. Apply each appearance condition (brightness/contrast factor) to those images.
  3. Score each transformed calibration image with the model.
  4. Compute P90 and P99 of those condition-specific calibration scores.
  5. That becomes the local threshold for that condition.

This keeps calibration completely separate from test images.
"""
import warnings; warnings.filterwarnings("ignore")
import torch, numpy as np, pandas as pd
from pathlib import Path
from PIL import Image, ImageEnhance
from anomalib.models import Patchcore

CKPT    = Path("cable_patchcore_approx.ckpt")
CAL_CSV = Path("results/cable_calibration_scores_approx.csv")
OUT     = Path("experiments/appearance_shift_v1/local_thresholds.csv")

assert not OUT.exists(), f"CONFLICT: {OUT}"

CONDITIONS = {}
for f in [0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6]:
    CONDITIONS[f"brightness_{f:.1f}"] = ("brightness", f)
    CONDITIONS[f"contrast_{f:.1f}"]   = ("contrast",   f)

print("Loading model...", flush=True)
ckpt  = torch.load(CKPT, map_location="cpu", weights_only=False)
model = Patchcore(backbone="wide_resnet50_2", layers=["layer2","layer3"],
                  pre_trained=False, coreset_sampling_ratio=0.1, num_neighbors=9)
model.load_state_dict(ckpt, strict=True)
model.eval()
print("Model ready.", flush=True)

# Calibration image paths (filenames from CSV, actual images from cable/train/good/)
cal_csv = pd.read_csv(CAL_CSV)
cal_paths = []
for img_path in cal_csv["image_path"]:
    fname = Path(img_path).name
    local = Path("cable/train/good") / fname
    assert local.exists(), f"Calibration image missing: {local}"
    cal_paths.append(local)
assert len(cal_paths) == 45
print(f"Calibration images confirmed: {len(cal_paths)}", flush=True)

def score(pil_img):
    arr = np.asarray(pil_img.convert("RGB"), dtype=np.float32) / 255.0
    t   = torch.from_numpy(arr.transpose(2,0,1)).float().unsqueeze(0)
    with torch.inference_mode():
        out = model.model(t)
    return float(out.pred_score.detach().cpu().reshape(-1)[0])

def apply_condition(pil_img, kind, factor):
    if factor == 1.0:
        return pil_img.copy()
    if kind == "brightness":
        return ImageEnhance.Brightness(pil_img).enhance(factor)
    return ImageEnhance.Contrast(pil_img).enhance(factor)

rows = []
for cond_name, (kind, factor) in CONDITIONS.items():
    cal_scores = []
    for p in cal_paths:
        with Image.open(p) as img:
            img.load()
            transformed = apply_condition(img, kind, factor)
            cal_scores.append(score(transformed))
    arr = np.array(cal_scores)
    rows.append({
        "condition"    : cond_name,
        "kind"         : kind,
        "factor"       : factor,
        "n_cal_images" : len(arr),
        "cal_mean"     : round(float(arr.mean()), 4),
        "cal_std"      : round(float(arr.std()),  4),
        "cal_min"      : round(float(arr.min()),  4),
        "cal_max"      : round(float(arr.max()),  4),
        "local_p90"    : round(float(np.percentile(arr, 90)), 6),
        "local_p99"    : round(float(np.percentile(arr, 99)), 6),
    })
    print(f"  {cond_name}  local_p90={rows[-1]['local_p90']:.3f}  "
          f"local_p99={rows[-1]['local_p99']:.3f}  "
          f"cal_mean={rows[-1]['cal_mean']:.3f}", flush=True)

df = pd.DataFrame(rows)
df.to_csv(OUT, index=False)
print(f"\nSaved: {OUT}", flush=True)
print(df[["condition","local_p90","local_p99","cal_mean","cal_std"]].to_string(), flush=True)
