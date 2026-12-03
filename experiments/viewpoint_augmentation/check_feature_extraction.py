"""Verify feature extraction pipeline matches original scoring exactly."""
import warnings; warnings.filterwarnings("ignore")
import torch, numpy as np, inspect
from pathlib import Path
from PIL import Image
from anomalib.models import Patchcore

ROOT = Path(__file__).resolve().parents[2]
CKPT = ROOT / "cable_patchcore_approx.ckpt"

# Load original model
ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
orig = Patchcore(backbone="wide_resnet50_2", layers=["layer2","layer3"],
                 pre_trained=False, coreset_sampling_ratio=0.1, num_neighbors=9)
orig.load_state_dict(ckpt, strict=True)
orig.eval()

# Score a training image using the EXACT webapp/research pipeline
img_path = ROOT / "cable" / "train" / "good" / "003.png"
img  = Image.open(img_path).convert("RGB")
arr  = np.array(img, dtype=np.float32) / 255.0
t    = torch.from_numpy(arr).permute(2,0,1).unsqueeze(0)

with torch.inference_mode():
    out = orig.model(t)
score = float(out.pred_score.detach().cpu().reshape(-1)[0])
print(f"Reference score for 003.png: {score:.6f}  (expected: 45.075630)")

# Check what feature_extractor.layers are
print(f"\nFeature extractor layers: {orig.model.feature_extractor.layers}")
print(f"Backbone: {orig.model.backbone}")

# Check how features flow through model in forward pass
src = inspect.getsource(orig.model.forward)
print("\n=== PatchcoreModel.forward source ===")
print(src)
