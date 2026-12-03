"""
Dump per-condition raw calibration scores for the 7 brightness conditions.
Uses ONLY the 45 held-out normal calibration images (same set as
local_threshold.py). No test images are touched -> no data leakage.
Output: experiments/threshold_fusion/condition_calibration_scores.csv
"""
import warnings; warnings.filterwarnings("ignore")
import torch, numpy as np, pandas as pd
from pathlib import Path
from PIL import Image, ImageEnhance
from anomalib.models import Patchcore

ROOT = Path(__file__).parent.parent.parent
CKPT    = ROOT / "cable_patchcore_approx.ckpt"
CAL_CSV = ROOT / "results" / "cable_calibration_scores_approx.csv"
TRAIN_DIR = ROOT / "cable" / "train" / "good"
OUT = Path(__file__).parent / "condition_calibration_scores.csv"
assert not OUT.exists(), f"CONFLICT: {OUT} already exists"

FACTORS = [0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6]

print("Loading model...", flush=True)
ckpt  = torch.load(CKPT, map_location="cpu", weights_only=False)
model = Patchcore(backbone="wide_resnet50_2", layers=["layer2","layer3"],
                  pre_trained=False, coreset_sampling_ratio=0.1, num_neighbors=9)
model.load_state_dict(ckpt, strict=True)
model.eval()
print("Model ready.", flush=True)

cal_csv = pd.read_csv(CAL_CSV)
cal_paths = []
for img_path in cal_csv["image_path"]:
    fname = Path(img_path).name
    local = TRAIN_DIR / fname
    assert local.exists(), f"Missing: {local}"
    cal_paths.append(local)
assert len(cal_paths) == 45

def score(pil_img):
    arr = np.asarray(pil_img.convert("RGB"), dtype=np.float32) / 255.0
    t   = torch.from_numpy(arr.transpose(2,0,1)).float().unsqueeze(0)
    with torch.inference_mode():
        out = model.model(t)
    return float(out.pred_score.detach().cpu().reshape(-1)[0])

rows = []
for factor in FACTORS:
    for p in cal_paths:
        with Image.open(p) as img:
            img.load()
            if factor == 1.0:
                transformed = img.copy()
            else:
                transformed = ImageEnhance.Brightness(img).enhance(factor)
            s = score(transformed)
        rows.append({"condition": f"brightness_{factor:.1f}", "factor": factor,
                     "image": p.name, "anomaly_score": s})
    print(f"  brightness_{factor:.1f} done: "
          f"mean={np.mean([r['anomaly_score'] for r in rows if r['factor']==factor]):.3f}", flush=True)

df = pd.DataFrame(rows)
df.to_csv(OUT, index=False)
print(f"Saved {len(df)} rows -> {OUT}")
