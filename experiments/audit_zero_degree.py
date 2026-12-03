"""
Deep audit of the 0-degree discrepancy between original rotation experiment
and border-crop experiment.
"""
import warnings; warnings.filterwarnings("ignore")
import hashlib
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from PIL import Image
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]

# ── Load both datasets ────────────────────────────────────────────────────────
rot_df = pd.read_csv(ROOT / "results/cable_rotation_scores.csv")
bc_df  = pd.read_csv(ROOT / "experiments/border_crop_experiment/results/border_crop_scores.csv")

rot_0  = rot_df[rot_df["angle_deg"] == 0].copy().reset_index(drop=True)
bc_0   = bc_df[bc_df["angle_deg"]   == 0].copy().reset_index(drop=True)

print("=" * 70)
print("STEP 1: Shape and column audit")
print("=" * 70)
print(f"  rot_0 shape:  {rot_0.shape}")
print(f"  bc_0  shape:  {bc_0.shape}")
print(f"  rot_0 cols: {list(rot_0.columns)}")
print(f"  bc_0  cols: {list(bc_0.columns)}")
print(f"\n  rot_0 source_image sample: {rot_0['source_image'].iloc[0]}")
print(f"  bc_0  source_image sample: {bc_0['source_image'].iloc[0]}")
print(f"\n  rot_0 unique images:  {rot_0['source_image'].apply(lambda x: Path(x).name).nunique()}")
print(f"  bc_0  unique images:  {bc_0['source_image'].nunique()}")

# ── Align correctly by (defect_type, image_name) ─────────────────────────────
rot_0["img_name"] = rot_0["source_image"].apply(lambda x: Path(x).name)
bc_0["img_name"]  = bc_0["source_image"]

print("\n" + "=" * 70)
print("STEP 2: Proper merge on (defect_type, img_name)")
print("=" * 70)
merged = rot_0[["defect_type","img_name","true_label","anomaly_score"]].merge(
    bc_0[["defect_type","img_name","true_label","score_no_crop","score_crop"]],
    on=["defect_type","img_name"], how="inner", suffixes=("_orig","_bc")
)
print(f"  Merged rows: {len(merged)}  (expected 150)")

diff_nc = (merged["anomaly_score"] - merged["score_no_crop"]).abs()
diff_c  = (merged["anomaly_score"] - merged["score_crop"]).abs()
print(f"\n  orig vs bc_no_crop: max|diff|={diff_nc.max():.6f}  mean={diff_nc.mean():.8f}")
print(f"  orig vs bc_crop:    max|diff|={diff_c.max():.6f}  mean={diff_c.mean():.8f}")

if diff_nc.max() < 0.01:
    print("  no_crop STATUS: MATCH")
else:
    print("  no_crop STATUS: MISMATCH — investigating further")

if diff_c.max() < 0.01:
    print("  crop    STATUS: MATCH (no-op at 0°)")
else:
    print("  crop    STATUS: MISMATCH — crop is NOT a no-op at 0°")
    # Show the worst cases
    worst = merged.nlargest(5, diff_c.name if hasattr(diff_c,'name') else 0)
    print("\n  Largest crop-vs-orig score diffs:")
    print(merged.assign(diff_c=diff_c).nlargest(5,"diff_c")
          [["defect_type","img_name","anomaly_score","score_no_crop","score_crop","diff_c"]].to_string(index=False))

# AUROC comparison
labels    = merged["true_label_orig"].values
auroc_orig= roc_auc_score(labels, merged["anomaly_score"])
auroc_nc  = roc_auc_score(labels, merged["score_no_crop"])
auroc_c   = roc_auc_score(labels, merged["score_crop"])
print(f"\n  AUROC  orig rot scores:    {auroc_orig:.6f}")
print(f"  AUROC  bc no_crop scores:  {auroc_nc:.6f}")
print(f"  AUROC  bc crop scores:     {auroc_c:.6f}")

print("\n" + "=" * 70)
print("STEP 3: Identify source of AUROC discrepancy")
print("=" * 70)
# The reported discrepancy: no_crop=0.8068, crop=0.8860
# If the scores are different, something in the border-crop experiment changed.
# Most likely cause: the border-crop experiment reads from cable_test_150/ directly
# while the original rotation experiment reads from rotation_dataset/ saved PNGs.
# At angle=0, rotation_dataset/cable/original/ should contain the same pixels.
# But the original rotation experiment used black fill (0,0,0).
# Let's check: does the border-crop experiment use a different source image path?

print("\n  Source path comparison:")
print(f"  Original rotation:  {rot_0.iloc[0]['saved_path']}")
print(f"  Border-crop:        cable_test_150/cable/test/<defect>/<name>.png")
print()

# Check if rotation_dataset images at angle=0 are identical to cable_test_150
test_base = ROOT / "cable_test_150/cable/test"
rot_dataset = ROOT / "rotation_dataset/cable/original"
sample_rows = rot_0[rot_0["defect_type"]=="good"].head(3)
print("  Content-hash check: rotation_dataset/original vs cable_test_150/test/good")
for _, row in sample_rows.iterrows():
    p_rot  = Path(row["saved_path"])
    p_test = test_base / "good" / Path(row["source_image"]).name
    h_rot  = hashlib.sha256(p_rot.read_bytes()).hexdigest()[:12] if p_rot.exists() else "MISSING"
    h_test = hashlib.sha256(p_test.read_bytes()).hexdigest()[:12] if p_test.exists() else "MISSING"
    same   = h_rot == h_test
    print(f"    {Path(row['source_image']).name}  rot_hash={h_rot}  test_hash={h_test}  same={same}")

# Score the same image TWICE with the same model using both source paths
print("\n  Scoring same image from both paths with the original checkpoint...")
from anomalib.models import Patchcore
ckpt = torch.load(ROOT / "cable_patchcore_approx.ckpt", map_location="cpu", weights_only=False)
model = Patchcore(backbone="wide_resnet50_2", layers=["layer2","layer3"],
                  pre_trained=False, coreset_sampling_ratio=0.1, num_neighbors=9)
model.load_state_dict(ckpt, strict=True)
model.eval()

def score_path(p):
    arr = np.array(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
    t   = torch.from_numpy(arr.transpose(2,0,1)).float().unsqueeze(0)
    with torch.inference_mode():
        return float(model.model(t).pred_score.detach().cpu().reshape(-1)[0])

for _, row in sample_rows.iterrows():
    p_rot  = Path(row["saved_path"])
    p_test = test_base / "good" / Path(row["source_image"]).name
    s_rot  = score_path(p_rot)  if p_rot.exists()  else float("nan")
    s_test = score_path(p_test) if p_test.exists() else float("nan")
    s_orig = float(row["anomaly_score"])
    print(f"    {Path(row['source_image']).name}:  "
          f"orig_csv={s_orig:.4f}  from_rot_dataset={s_rot:.4f}  from_test_150={s_test:.4f}")

print("\n" + "=" * 70)
print("STEP 4: Explain the AUROC difference no_crop=0.8068 vs crop=0.8860")
print("=" * 70)
# Check AUROC using ONLY test-normal images (not all 150)
normal_scores = merged[merged["true_label_orig"]==0]["anomaly_score"]
defect_scores = merged[merged["true_label_orig"]==1]["anomaly_score"]
print(f"  Normal scores: n={len(normal_scores)}  mean={normal_scores.mean():.3f}  std={normal_scores.std():.3f}")
print(f"  Defect scores: n={len(defect_scores)}  mean={defect_scores.mean():.3f}  std={defect_scores.std():.3f}")
# Note: test/good has 58 images, but cable_test_150 scores.csv has only those IDs in test/good
# The original rotation experiment loads from cable_test_150/ TEST CSV for labels
test_csv = pd.read_csv(ROOT / "results/cable_test_150_scores.csv")
print(f"\n  cable_test_150_scores.csv n={len(test_csv)}")
print(f"  Normal in test CSV: {int((test_csv['is_normal']).sum())}")
print(f"  Defect in test CSV: {int((~test_csv['is_normal']).sum())}")
print(f"  Test CSV source path sample: {test_csv.iloc[0]['image_path']}")
# The border-crop experiment reads directly from cable_test_150/cable/test/
# This may include different images if the directory structure differs
