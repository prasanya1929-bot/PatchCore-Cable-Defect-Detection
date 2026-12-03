"""
Forensic investigation: what causes high anomaly scores under rotation?
Tests three hypotheses:
  H1: Grey fill border patches drive the score up
  H2: Content change (cable moved away from centre) drives the score
  H3: Interpolation artefacts on the cable edge drive the score
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, torch
from pathlib import Path
from PIL import Image as PILImage

ROOT = Path(__file__).resolve().parents[2]
CKPT = ROOT / "cable_patchcore_approx.ckpt"

from anomalib.models import Patchcore
ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
model = Patchcore(backbone="wide_resnet50_2", layers=["layer2","layer3"],
                  pre_trained=False, coreset_sampling_ratio=0.1, num_neighbors=9)
model.load_state_dict(ckpt, strict=True)
model.eval()

def score_arr(arr):
    t = torch.from_numpy(arr.astype(np.float32)/255.0).permute(2,0,1).unsqueeze(0)
    with torch.inference_mode():
        out = model.model(t)
    return float(out.pred_score.detach().cpu().reshape(-1)[0]), \
           out.anomaly_map.squeeze().cpu().numpy()

def rotate_img(arr, angle, fill=(128,128,128)):
    pil = PILImage.fromarray(arr)
    return np.array(pil.rotate(angle, resample=PILImage.BILINEAR,
                                expand=False, fillcolor=fill))

# Use one normal training image (not calibration, not test)
cal_df = __import__("pandas").read_csv(ROOT/"results"/"cable_calibration_scores_approx.csv")
cal_names = set(Path(r).name for r in cal_df["image_path"])
train_all = sorted((ROOT/"cable"/"train"/"good").glob("*.png"))
train_only = [p for p in train_all if p.name not in cal_names]
src_path = train_only[0]  # first non-calibration training image

arr_orig = np.array(PILImage.open(src_path).convert("RGB"))
h, w = arr_orig.shape[:2]
print(f"Source image: {src_path.name}  size: {w}×{h}")

score_orig, map_orig = score_arr(arr_orig)
print(f"Score at 0°: {score_orig:.4f}")

SEP = "-" * 65
print()
print("="*65)
print("EXPERIMENT 1: Fill colour at angle=20°")
print("="*65)
# Rotate with different fill colours — if score changes with fill,
# the border IS driving the score. If not, it's the content shift.
arr_20_grey  = rotate_img(arr_orig, 20, fill=(128,128,128))
arr_20_black = rotate_img(arr_orig, 20, fill=(0,0,0))
arr_20_white = rotate_img(arr_orig, 20, fill=(255,255,255))

# Also try: rotate with expand=True (no border, image grows)
pil = PILImage.fromarray(arr_orig)
arr_20_expand = np.array(pil.rotate(20, resample=PILImage.BILINEAR, expand=True))

s_grey,  _ = score_arr(arr_20_grey)
s_black, _ = score_arr(arr_20_black)
s_white, _ = score_arr(arr_20_white)
# crop expand to original size (centre crop)
cy,cx = arr_20_expand.shape[0]//2, arr_20_expand.shape[1]//2
crop = arr_20_expand[cy-h//2:cy+h//2, cx-w//2:cx+w//2]
s_expand, _ = score_arr(crop)

print(f"  Rotate 20°  fill=grey(128):  {s_grey:.4f}")
print(f"  Rotate 20°  fill=black(0):   {s_black:.4f}")
print(f"  Rotate 20°  fill=white(255): {s_white:.4f}")
print(f"  Rotate 20°  expand+crop:     {s_expand:.4f}")
print()
print("  Interpretation:")
if max(s_grey,s_black,s_white) - min(s_grey,s_black,s_white) > 2.0:
    print("  Fill colour SIGNIFICANTLY changes score => border drives the score")
elif max(s_grey,s_black,s_white) - min(s_grey,s_black,s_white) > 0.5:
    print("  Fill colour MODERATELY changes score => border contributes")
else:
    print("  Fill colour barely changes score => content shift drives the score")

print()
print("="*65)
print("EXPERIMENT 2: Border mask test at angle=20°")
print("="*65)
# Replace border region with the original pixel values, leave cable region rotated
# If this restores score toward 0°, border IS the problem
def border_fraction(arr, fill=(128,128,128), tol=5):
    diff = np.abs(arr.astype(int) - np.array(fill)[None,None,:])
    return float((diff.max(axis=2)<=tol).sum()/(arr.shape[0]*arr.shape[1]))

bf_20 = border_fraction(arr_20_grey)
print(f"  Border fraction at 20°: {bf_20*100:.1f}%")

# Replace border pixels with original image pixels
mask = np.abs(arr_20_grey.astype(int) - np.array([128,128,128])[None,None,:]).max(axis=2) <= 5
arr_border_restored = arr_20_grey.copy()
arr_border_restored[mask] = arr_orig[mask]
s_restored, _ = score_arr(arr_border_restored)
print(f"  Score with border replaced by original pixels: {s_restored:.4f}")
print(f"  Original score (0°): {score_orig:.4f}")
print(f"  Rotated score (grey border): {s_grey:.4f}")
delta_restored = s_restored - score_orig
print(f"  How much of the score increase is explained by border: "
      f"{(s_grey - s_restored):.4f} / {(s_grey - score_orig):.4f} = "
      f"{(s_grey - s_restored)/(s_grey - score_orig + 1e-9)*100:.0f}%")

print()
print("="*65)
print("EXPERIMENT 3: Heatmap spatial analysis")
print("="*65)
# Where does the anomaly map light up for a normal image under rotation?
_, map_0   = score_arr(arr_orig)
_, map_20g = score_arr(arr_20_grey)
_, map_20b = score_arr(arr_20_black)

# Compute border mask for 20° grey rotation
mask_20g = np.abs(arr_20_grey.astype(int) - 128).max(axis=2) <= 5

# Average anomaly score in border region vs interior
border_score_0   = map_0[mask_20g].mean()   # same pixels, unrotated
border_score_20g = map_20g[mask_20g].mean()
interior_score_0 = map_0[~mask_20g].mean()
interior_score_20g = map_20g[~mask_20g].mean()
print(f"  At 0°:  border-region anomaly={border_score_0:.3f}  interior={interior_score_0:.3f}")
print(f"  At 20°: border-region anomaly={border_score_20g:.3f}  interior={interior_score_20g:.3f}")
print(f"  Border region anomaly increase: {border_score_20g-border_score_0:.3f}")
print(f"  Interior region anomaly change: {interior_score_20g-interior_score_0:.3f}")
print()
if border_score_20g > interior_score_20g + 1.0:
    print("  Border pixels have HIGHER anomaly than interior => border IS the anomaly source")
else:
    print("  Border and interior have similar anomaly => content shift drives the score")

print()
print("="*65)
print("EXPERIMENT 4: Progressive rotation — score vs border%")
print("="*65)
print(f"  angle  score   border%  score_at_this_bf")
for ang in [0, 2, 5, 8, 10, 15, 20, 25, 30]:
    if ang == 0:
        arr_r = arr_orig.copy()
    else:
        arr_r = rotate_img(arr_orig, ang)
    s_r, _ = score_arr(arr_r)
    bf_r = border_fraction(arr_r) * 100
    print(f"  {ang:+4d}°  {s_r:.3f}  {bf_r:.1f}%")

print()
print("="*65)
print("EXPERIMENT 5: Pure border patch — does grey fill alone score high?")
print("="*65)
# Create a fully grey image (all border, no cable content)
arr_grey_full = np.full_like(arr_orig, 128)
s_grey_full, _ = score_arr(arr_grey_full)
print(f"  Fully grey 1024×1024 image score: {s_grey_full:.4f}")
# Create image with 20% grey border and original centre
arr_border_only = arr_orig.copy()
bw = int(0.10 * w); bh = int(0.10 * h)
arr_border_only[:bh, :] = 128
arr_border_only[-bh:, :] = 128
arr_border_only[:, :bw] = 128
arr_border_only[:, -bw:] = 128
s_border_only, _ = score_arr(arr_border_only)
print(f"  Original + 10% grey border on each side: {s_border_only:.4f}")
print(f"  Original score: {score_orig:.4f}")
print(f"  Score increase from adding rectangular grey border: {s_border_only-score_orig:.4f}")
