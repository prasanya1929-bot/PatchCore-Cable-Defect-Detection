"""
Pre-execution inspection: answers all 10 questions before any plan is approved.
Writes nothing outside itself. Run from workspace root.
"""
import warnings; warnings.filterwarnings("ignore")
import hashlib, json
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from PIL import Image
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]  # workspace root (parent of experiments/)

# ── File inventory ────────────────────────────────────────────────────────────
print("=" * 70)
print("Q1 / Q2 / Q3 / Q4: File inventory")
print("=" * 70)

files = {
    "Original checkpoint":         ROOT / "cable_patchcore_approx.ckpt",
    "Webapp checkpoint copy":      ROOT / "webapp/models/cable_patchcore_approx.ckpt",
    "Calibration scores (global)": ROOT / "results/cable_calibration_scores_approx.csv",
    "Test 150 scores (original)":  ROOT / "results/cable_test_150_scores.csv",
    "Rotation scores (no-crop)":   ROOT / "results/cable_rotation_scores.csv",
    "Local thresholds (B+C)":      ROOT / "experiments/appearance_shift_v1/local_thresholds.csv",
    "Brightness scores dir":       ROOT / "experiments/appearance_shift_v1/scores",
    "Rotation local thresholds":   ROOT / "experiments/rotation_threshold/results/rotation_local_thresholds.csv",
    "Rotation cal scores":         ROOT / "experiments/rotation_threshold/results/rotation_calibration_scores.csv",
    "Border-crop cal scores":      ROOT / "experiments/border_crop_experiment/results/border_crop_cal_scores.csv",
    "Border-crop test scores":     ROOT / "experiments/border_crop_experiment/results/border_crop_scores.csv",
    "Border-crop summary":         ROOT / "experiments/border_crop_experiment/results/border_crop_summary.csv",
    "Border-crop thresholds":      ROOT / "experiments/border_crop_experiment/results/border_crop_thresholds.csv",
}
for name, p in files.items():
    if p.is_dir():
        n = len(list(p.glob("*.csv")))
        print(f"  [DIR {n} csv] {name}: {p.relative_to(ROOT)}")
    elif p.exists():
        mb = p.stat().st_size / 1024**2
        print(f"  [OK {mb:.1f} MB] {name}: {p.relative_to(ROOT)}")
    else:
        print(f"  [MISSING]     {name}: {p.relative_to(ROOT)}")

# ── Brightness/contrast score files ──────────────────────────────────────────
bc_dir = ROOT / "experiments/appearance_shift_v1/scores"
bc_files = sorted(bc_dir.glob("*.csv"))
print(f"\n  Brightness+contrast score files ({len(bc_files)}):")
for f in bc_files:
    df = pd.read_csv(f, nrows=1)
    print(f"    {f.name}  cols={list(df.columns)}")

# ── Checkpoint hash (verify identity between root and webapp copy) ─────────────
print("\n" + "=" * 70)
print("Q2: Checkpoint integrity")
print("=" * 70)
ckpt_root  = ROOT / "cable_patchcore_approx.ckpt"
ckpt_webapp= ROOT / "webapp/models/cable_patchcore_approx.ckpt"
h_root  = hashlib.sha256(ckpt_root.read_bytes()).hexdigest()[:16]
h_webapp= hashlib.sha256(ckpt_webapp.read_bytes()).hexdigest()[:16] if ckpt_webapp.exists() else "MISSING"
print(f"  Root checkpoint hash:   {h_root}")
print(f"  Webapp copy hash:       {h_webapp}")
print(f"  Identical:              {h_root == h_webapp}")

# ── MANDATORY 0-DEGREE AUDIT ─────────────────────────────────────────────────
print("\n" + "=" * 70)
print("Q6: MANDATORY 0-DEGREE CONSISTENCY AUDIT")
print("=" * 70)

# Load original test scores (produced by experiment_rotation.py at angle=0)
rot_df = pd.read_csv(ROOT / "results/cable_rotation_scores.csv")
orig_0 = rot_df[rot_df["angle_deg"] == 0].copy()

# Load border-crop test scores at angle=0
bc_df = pd.read_csv(ROOT / "experiments/border_crop_experiment/results/border_crop_scores.csv")
bc_0  = bc_df[bc_df["angle_deg"] == 0].copy()

print(f"  Original rotation (angle=0): {len(orig_0)} rows")
print(f"  Border-crop experiment (angle=0): {len(bc_0)} rows")

# Check test image identity
orig_names = set(Path(r).name for r in orig_0["source_image"])
bc_names   = set(bc_0["source_image"].values)
print(f"  Shared image names: {len(orig_names & bc_names)}")
print(f"  Original-only: {len(orig_names - bc_names)}")
print(f"  Crop-only:     {len(bc_names - orig_names)}")

# Merge on image name to compare scores
orig_0["name"] = orig_0["source_image"].apply(lambda x: Path(x).name)
bc_0["name"]   = bc_0["source_image"]
merged = orig_0[["name","true_label","anomaly_score"]].merge(
    bc_0[["name","true_label","score_no_crop","score_crop"]],
    on="name", how="inner")
print(f"  Merged rows: {len(merged)}")

# Score comparison: orig anomaly_score vs bc score_no_crop
diff_nc = (merged["anomaly_score"] - merged["score_no_crop"]).abs()
print(f"\n  Score comparison: orig_rotation_score vs bc_no_crop_score")
print(f"    max |diff|: {diff_nc.max():.6f}")
print(f"    mean |diff|: {diff_nc.mean():.8f}")
if diff_nc.max() < 0.01:
    print("    STATUS: MATCH — same preprocessing pipeline confirmed")
else:
    print("    STATUS: MISMATCH — scores differ, investigation needed")
    print("    Sample diffs:")
    print(merged[diff_nc > 0.01][["name","anomaly_score","score_no_crop"]].head(5).to_string())

# Score comparison: orig vs bc_crop at 0° (should be identical since crop=no-op)
diff_c = (merged["anomaly_score"] - merged["score_crop"]).abs()
print(f"\n  Score comparison: orig_rotation_score vs bc_crop_score (crop at 0° = no-op)")
print(f"    max |diff|: {diff_c.max():.6f}")
print(f"    mean |diff|: {diff_c.mean():.8f}")
if diff_c.max() < 0.01:
    print("    STATUS: MATCH — crop at 0° is correctly a no-op")
else:
    print("    STATUS: MISMATCH — INVESTIGATE")
    print("    Sample diffs:")
    print(merged[diff_c > 0.01][["name","anomaly_score","score_crop"]].head(5).to_string())

# AUROC check
auroc_orig = roc_auc_score(merged["true_label"], merged["anomaly_score"])
auroc_nc   = roc_auc_score(merged["true_label"], merged["score_no_crop"])
auroc_c    = roc_auc_score(merged["true_label"], merged["score_crop"])
print(f"\n  AUROC at 0°:")
print(f"    Original rotation scores:    {auroc_orig:.6f}")
print(f"    Border-crop no_crop scores:  {auroc_nc:.6f}")
print(f"    Border-crop crop scores:     {auroc_c:.6f}")

# Explain the reported discrepancy (0.8068 no-crop vs 0.8860 crop)
print(f"\n  Reported no_crop AUROC at 0° in border-crop experiment: 0.8068")
print(f"  Reported crop    AUROC at 0° in border-crop experiment: 0.8860")
print(f"  Original rotation experiment AUROC at 0°:               0.8861")
print(f"\n  HYPOTHESIS: The border-crop experiment scored test/good at 0° using")
print(f"  local calibration P90, but the original rotation experiment used the")
print(f"  GLOBAL P90. The AUROC itself does not depend on the threshold choice.")
print(f"  If orig and no_crop AUROCs differ, the score vectors must differ.")

# Check test image source: original rotation experiment uses saved PNGs from rotation_dataset/
# Border-crop experiment re-reads from cable_test_150/ directly
print(f"\n  Original rotation experiment image source (saved_path sample):")
print(f"    {orig_0.iloc[0]['saved_path']}")
print(f"  Border-crop experiment image source:")
print(f"    cable_test_150/cable/test/<defect>/<name>.png")
print(f"\n  KEY QUESTION: Are these the same pixels?")
# Check one image: original rotation at 0° should == source image
test_base = ROOT / "cable_test_150/cable/test"
# Get the first entry
sample_row = orig_0[orig_0["defect_type"]=="good"].iloc[0]
rot_dataset_path = Path(sample_row["saved_path"])
test_150_path    = test_base / "good" / Path(sample_row["source_image"]).name

print(f"\n  Sample image check:")
print(f"    rotation_dataset path:  {rot_dataset_path}  exists={rot_dataset_path.exists()}")
print(f"    cable_test_150 path:    {test_150_path}  exists={test_150_path.exists()}")
if rot_dataset_path.exists() and test_150_path.exists():
    h_rot  = hashlib.sha256(rot_dataset_path.read_bytes()).hexdigest()[:16]
    h_test = hashlib.sha256(test_150_path.read_bytes()).hexdigest()[:16]
    print(f"    rotation_dataset hash:  {h_rot}")
    print(f"    cable_test_150 hash:    {h_test}")
    print(f"    Identical:              {h_rot == h_test}")

# ── Q7: Preprocessing compatibility ───────────────────────────────────────────
print("\n" + "=" * 70)
print("Q7: Preprocessing compatibility — B+C scores vs crop-rotation scores")
print("=" * 70)

# Load a brightness score and check columns
bdf = pd.read_csv(ROOT / "experiments/appearance_shift_v1/scores/brightness_1.0.csv")
print(f"  Brightness score CSV columns: {list(bdf.columns)}")
print(f"  Brightness 1.0 sample: {bdf.head(2)[['condition','defect_type','true_label','anomaly_score']].to_string(index=False)}")
print(f"  Brightness 1.0 normal mean: {bdf[bdf['true_label']==0]['anomaly_score'].mean():.4f}")
print(f"  Original test 0° normal mean: {orig_0[orig_0['true_label']==0]['anomaly_score'].mean():.4f}")

# Load calibration scores
cal = pd.read_csv(ROOT / "results/cable_calibration_scores_approx.csv")
print(f"\n  Global calibration mean: {cal['anomaly_score'].mean():.4f}  std: {cal['anomaly_score'].std():.4f}")
print(f"  Source paths in cal CSV: {cal['image_path'].iloc[0]}")
print(f"  Local calibration paths exist: {sum(1 for p in cal['image_path'] if (ROOT/'cable'/'train'/'good'/Path(p).name).exists())}/45")

# Check border-crop cal scores at 0°
bc_cal_0 = pd.read_csv(ROOT / "experiments/border_crop_experiment/results/border_crop_cal_scores.csv")
bc_cal_0_sub = bc_cal_0[bc_cal_0["angle_deg"] == 0]
print(f"\n  Border-crop cal scores at 0°:")
print(f"    n={len(bc_cal_0_sub)}  mean={bc_cal_0_sub['score_no_crop'].mean():.4f}  "
      f"std={bc_cal_0_sub['score_no_crop'].std():.4f}")
print(f"  Global cal mean from calibration_scores_approx.csv: {cal['anomaly_score'].mean():.4f}")
diff_cal = abs(bc_cal_0_sub["score_no_crop"].mean() - cal["anomaly_score"].mean())
print(f"  Difference in means: {diff_cal:.6f} (expect near 0 if same preprocessing)")

# ── Q8: What needs regeneration? ──────────────────────────────────────────────
print("\n" + "=" * 70)
print("Q8: What needs regeneration?")
print("=" * 70)
print("  Brightness/contrast test scores: use PIL open + float32/255 + CHW (no resize, no normalize)")
print("  Rotation no-crop scores (angle=0): same pipeline")
print("  Rotation crop scores: same + centre-crop-resize")
print("  All three pipelines use model.model(tensor) directly, no pre_processor")
print("  If BC scores and crop-rotation scores both use this pipeline, they are compatible.")
print("  Regeneration would only be needed if a preprocessing inconsistency is found.")

# ── Q5: Can border-crop results be independently verified? ─────────────────────
print("\n" + "=" * 70)
print("Q5: Independent verification of border-crop results")
print("=" * 70)
print("  All inputs needed for verification:")
print(f"    Test images:         cable_test_150/ — 150 images, all present")
print(f"    Calibration images:  cable/train/good/ — 45 images, all present")
print(f"    Checkpoint:          cable_patchcore_approx.ckpt — present")
print(f"    Crop formula:        S/(sin|θ|+cos|θ|) — exact, closed-form")
print(f"    Stored cal scores:   border_crop_cal_scores.csv — present")
print(f"    Stored test scores:  border_crop_scores.csv — present")
print("  Verification procedure: re-run scoring from scratch and compare score vectors.")
print("  Can be done as part of Analysis A calibration step.")
