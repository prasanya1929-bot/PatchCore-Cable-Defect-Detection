"""Inspect the model output structure to find the anomaly map field."""
import warnings; warnings.filterwarnings("ignore")
import torch, numpy as np
from pathlib import Path
from PIL import Image
from anomalib.models import Patchcore

ROOT = Path(__file__).resolve().parents[3]
CKPT = ROOT / "webapp" / "models" / "cable_patchcore_approx.ckpt"

ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
model = Patchcore(backbone="wide_resnet50_2", layers=["layer2","layer3"],
                  pre_trained=False, coreset_sampling_ratio=0.1, num_neighbors=9)
model.load_state_dict(ckpt, strict=True)
model.eval()

# Use a local calibration image
cal_img_path = ROOT / "cable" / "train" / "good" / "003.png"
img = Image.open(cal_img_path).convert("RGB")
arr = np.array(img, dtype=np.float32) / 255.0
t   = torch.from_numpy(arr).permute(2,0,1).unsqueeze(0)

with torch.inference_mode():
    out = model.model(t)

print("Output type:", type(out).__name__)
score = float(out.pred_score.detach().cpu().reshape(-1)[0])
print("pred_score:", score)

for attr in sorted(dir(out)):
    if attr.startswith("_"): continue
    try:
        v = getattr(out, attr)
        if isinstance(v, torch.Tensor):
            print(f"  {attr}: shape={tuple(v.shape)} dtype={v.dtype} "
                  f"min={float(v.min()):.3f} max={float(v.max()):.3f}")
        elif v is not None and not callable(v):
            print(f"  {attr}: {type(v).__name__} = {v}")
    except Exception as e:
        print(f"  {attr}: ERROR {e}")
