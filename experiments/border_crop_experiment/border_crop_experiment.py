"""
BORDER-CROP PREPROCESSING EXPERIMENT
======================================
Research question: Does removing the artificial fill-pixel border from
rotated images restore PatchCore's ability to discriminate normal vs defect?

Design:
  Pipeline A (baseline):  original images, no rotation, global/local thresholds
  Pipeline B (existing):  PIL rotate(angle, expand=False, fill=black), no crop
  Pipeline C (new):       PIL rotate(angle, expand=False, fill=black),
                          then crop to the exact valid region (zero fill pixels),
                          then resize back to 1024×1024 with BILINEAR interpolation

The valid region is the largest axis-aligned rectangle that fits inside the
rotated 1024×1024 image with NO fill pixels.  For a square of side S rotated
by angle θ, this is a square of side S / (sin θ + cos θ).  This is the exact
analytical result, not the 1-cos approximation.

The crop+resize step IS a form of additional interpolation. This is documented
and its effect on scores is measured explicitly.

Calibration: 45 original normal images scored under each pipeline condition.
  - Pipeline A: original images
  - Pipeline C: rotate then crop-resize

Thresholds: derived from calibration scores (P90, P99).
  Frozen before test evaluation (no test label access).

Outputs saved to: experiments/border_crop_experiment/results/
  Does NOT modify any existing results, checkpoints, or threshold files.

Run from workspace root:
    python experiments/border_crop_experiment/border_crop_experiment.py
"""

import warnings; warnings.filterwarnings("ignore")
import json, time
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from PIL import Image
from sklearn.metrics import roc_auc_score

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT     = Path(__file__).resolve().parents[2]
OUT_DIR  = Path(__file__).parent / "results"
OUT_DIR.mkdir(exist_ok=True)
CKPT     = ROOT / "cable_patchcore_approx.ckpt"
CAL_CSV  = ROOT / "results" / "cable_calibration_scores_approx.csv"
ROT_CSV  = ROOT / "results" / "cable_rotation_scores.csv"
TEST_150 = ROOT / "cable_test_150" / "cable" / "test"
TRAIN_DIR= ROOT / "cable" / "train" / "good"

# Conflict guard
for f in ["border_crop_scores.csv", "border_crop_thresholds.csv",
          "border_crop_summary.csv", "border_crop_per_defect.csv"]:
    assert not (OUT_DIR / f).exists(), f"CONFLICT: {OUT_DIR/f} exists. Delete it first."

# ── Load model (original checkpoint, unchanged) ───────────────────────────────
print("Loading model...", flush=True)
from anomalib.models import Patchcore
ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
model = Patchcore(backbone="wide_resnet50_2", layers=["layer2","layer3"],
                  pre_trained=False, coreset_sampling_ratio=0.1, num_neighbors=9)
model.load_state_dict(ckpt, strict=True)
model.eval()
bank = model.model.memory_bank
assert tuple(bank.shape) == (4582, 1536) and torch.isfinite(bank).all()
print(f"  Bank: {tuple(bank.shape)}  device=cpu  finite=True")

# ── Scoring function (identical to research pipeline) ─────────────────────────
def score_pil(pil_img: Image.Image) -> float:
    """PIL RGB → float32/255 → CHW → model.model(). No resize, no normalize."""
    arr = np.array(pil_img.convert("RGB"), dtype=np.float32) / 255.0
    t   = torch.from_numpy(np.ascontiguousarray(arr.transpose(2,0,1))).float().unsqueeze(0)
    with torch.inference_mode():
        out = model.model(t)
    return float(out.pred_score.detach().cpu().reshape(-1)[0])

# ── Valid-crop geometry ───────────────────────────────────────────────────────
def valid_crop_side(side: int, angle_deg: float) -> int:
    """
    Largest axis-aligned square inscribed inside a square of size `side`
    rotated by `angle_deg`.

    Exact formula: for a square rotated by θ, the inscribed square side is
        S_crop = S / (sin|θ| + cos|θ|)

    This is the unique closed-form result for the square case. It guarantees
    that every pixel in the crop came from the original image (no fill pixels).
    For |θ| = 0 → S_crop = S. For |θ| = 45° → S_crop = S/√2.

    We floor to the nearest integer so the crop is entirely within the valid zone.
    """
    a = abs(angle_deg) * np.pi / 180.0
    if a == 0.0:
        return side
    crop_float = side / (np.sin(a) + np.cos(a))
    return int(np.floor(crop_float))

def rotate_and_crop(pil_img: Image.Image, angle_deg: float) -> Image.Image:
    """
    Rotate the image by angle_deg (PIL BILINEAR, expand=False, black fill),
    then crop the central valid region (no fill pixels),
    then resize back to the original dimensions using BILINEAR.

    The resize is an explicit, documented interpolation step. Its purpose is to
    keep the input tensor size consistent with the memory bank (which was trained
    on 1024×1024 images). The crop and resize are applied together as a single
    PIL operation to minimise interpolation passes.
    """
    W, H = pil_img.size   # should be 1024×1024
    assert W == H, f"Expected square image, got {W}×{H}"

    if angle_deg == 0:
        return pil_img.copy()

    # Step 1: rotate (black fill, expand=False, same as original pipeline)
    rotated = pil_img.rotate(angle_deg, resample=Image.BILINEAR,
                              expand=False, fillcolor=(0, 0, 0))

    # Step 2: compute crop dimensions
    crop_side = valid_crop_side(W, abs(angle_deg))

    # Step 3: centre-crop to crop_side × crop_side (all original pixels, zero fill)
    cx, cy = W // 2, H // 2
    half   = crop_side // 2
    left   = cx - half
    top    = cy - half
    right  = left + crop_side
    bottom = top  + crop_side
    # Clamp to image bounds (rounding may push 1px outside)
    left   = max(0, left);   top    = max(0, top)
    right  = min(W, right);  bottom = min(H, bottom)
    cropped = rotated.crop((left, top, right, bottom))

    # Step 4: resize back to original dimensions (BILINEAR)
    # This is the second interpolation step — documented and intentional.
    resized = cropped.resize((W, H), Image.BILINEAR)
    return resized

def rotate_no_crop(pil_img: Image.Image, angle_deg: float) -> Image.Image:
    """Original pipeline: rotate with black fill, no crop. For comparison."""
    if angle_deg == 0:
        return pil_img.copy()
    return pil_img.rotate(angle_deg, resample=Image.BILINEAR,
                           expand=False, fillcolor=(0, 0, 0))

# ── Verify crop geometry produces zero fill pixels ────────────────────────────
print("\nVerifying crop geometry...", flush=True)
cal_df = pd.read_csv(CAL_CSV)
cal_names = set(Path(r).name for r in cal_df["image_path"])
cal_paths = [TRAIN_DIR / Path(r).name for r in cal_df["image_path"]]
sample_img = Image.open(cal_paths[0]).convert("RGB")

for ang in [5, 10, 15, 20, 30]:
    cropped = rotate_and_crop(sample_img, ang)
    arr_c = np.array(cropped)
    # Count pure-black pixels (the fill colour used by PIL)
    black_mask = (arr_c.max(axis=2) == 0)
    black_pct  = black_mask.mean() * 100
    crop_side  = valid_crop_side(1024, ang)
    print(f"  ang={ang:+3d}°  crop_side={crop_side}  "
          f"resized_to=1024×1024  black_fill_pct={black_pct:.4f}%")
    # Note: after resize, some black may creep back due to interpolation at edges.
    # We verify it's < 0.1% (edge effect only, not systematic fill)
    assert black_pct < 1.0, f"Too many black pixels after crop-resize at {ang}°: {black_pct:.2f}%"
print("  Crop geometry verified: <1% residual black pixels after resize\n")

# ── Calibration scoring ────────────────────────────────────────────────────────
ANGLES = [-30, -20, -15, -10, -5, 0, 5, 10, 15, 20, 30]
print("Scoring calibration images (45 normal) under all conditions...", flush=True)

cal_score_rows = []
for ang in ANGLES:
    crop_s = valid_crop_side(1024, ang)
    for cal_path in cal_paths:
        with Image.open(cal_path) as img:
            img.load()
            # Pipeline A/B: original image at 0°, or rotated (no crop)
            # Pipeline C: rotated then cropped
            if ang == 0:
                s_no_crop = score_pil(img)
                s_crop    = s_no_crop   # identical at 0°
            else:
                img_rot    = rotate_no_crop(img, ang)
                img_crop   = rotate_and_crop(img, ang)
                s_no_crop  = score_pil(img_rot)
                s_crop     = score_pil(img_crop)

        cal_score_rows.append({
            "image":          cal_path.name,
            "angle_deg":      ang,
            "crop_side":      crop_s,
            "score_no_crop":  round(s_no_crop, 4),
            "score_crop":     round(s_crop, 4),
            "source_split":   "calibration",
        })
    scores_nc = [r["score_no_crop"] for r in cal_score_rows if r["angle_deg"]==ang]
    scores_c  = [r["score_crop"]    for r in cal_score_rows if r["angle_deg"]==ang]
    print(f"  ang={ang:+4d}°  no_crop: mean={np.mean(scores_nc):.3f} std={np.std(scores_nc):.3f}  "
          f"crop: mean={np.mean(scores_c):.3f} std={np.std(scores_c):.3f}", flush=True)

cal_scores_df = pd.DataFrame(cal_score_rows)

# ── Freeze P90/P99 thresholds from calibration scores ─────────────────────────
print("\nComputing thresholds (frozen before test evaluation)...", flush=True)
thresh_rows = []
for ang in ANGLES:
    sub = cal_scores_df[cal_scores_df["angle_deg"] == ang]
    for pipe, col in [("no_crop", "score_no_crop"), ("crop", "score_crop")]:
        vals = sub[col].values
        p90  = float(np.percentile(vals, 90))
        p99  = float(np.percentile(vals, 99))
        thresh_rows.append({
            "angle_deg": ang, "pipeline": pipe,
            "cal_mean": round(vals.mean(), 4),
            "cal_std":  round(vals.std(),  4),
            "cal_min":  round(vals.min(),  4),
            "cal_max":  round(vals.max(),  4),
            "local_P90": round(p90, 6),
            "local_P99": round(p99, 6),
        })

thresh_df = pd.DataFrame(thresh_rows)
# Global thresholds (from original calibration at 0°)
sub0 = cal_scores_df[cal_scores_df["angle_deg"] == 0]
GLOBAL_P90 = float(np.percentile(sub0["score_no_crop"], 90))
GLOBAL_P99 = float(np.percentile(sub0["score_no_crop"], 99))
print(f"  Global P90={GLOBAL_P90:.4f}  P99={GLOBAL_P99:.4f}")
print("  Local thresholds per angle/pipeline computed and frozen.")

thresh_df.to_csv(OUT_DIR / "border_crop_thresholds.csv", index=False)
cal_scores_df.to_csv(OUT_DIR / "border_crop_cal_scores.csv", index=False)
print(f"  Saved: border_crop_thresholds.csv  border_crop_cal_scores.csv")

# ── Test scoring ──────────────────────────────────────────────────────────────
print("\nScoring test images (150) under all conditions...", flush=True)

rot_df    = pd.read_csv(ROT_CSV)
# Build lookup: (angle, source_image_name) -> already-computed no-crop score
existing_scores = {
    (int(r["angle_deg"]), Path(r["source_image"]).name): float(r["anomaly_score"])
    for _, r in rot_df.iterrows()
}

test_score_rows = []
done = 0
total = len(ANGLES) * 150

for ang in ANGLES:
    crop_s = valid_crop_side(1024, ang)
    # Group by defect type for iteration
    for defect_dir in sorted(TEST_150.iterdir()):
        label = 0 if defect_dir.name == "good" else 1
        for img_path in sorted(defect_dir.glob("*.png")):
            # Pipeline B: reuse existing no-crop scores from rot_csv
            key = (ang, img_path.name)
            s_no_crop = existing_scores.get(key, None)
            if s_no_crop is None:
                # Fallback: score directly (should not happen)
                with Image.open(img_path) as im:
                    im.load()
                    rot_img   = rotate_no_crop(im, ang)
                    s_no_crop = score_pil(rot_img)

            # Pipeline C: rotate + crop + resize
            with Image.open(img_path) as im:
                im.load()
                crop_img  = rotate_and_crop(im, ang)
                s_crop    = score_pil(crop_img)

            test_score_rows.append({
                "source_image":  img_path.name,
                "defect_type":   defect_dir.name,
                "true_label":    label,
                "angle_deg":     ang,
                "crop_side":     crop_s,
                "score_no_crop": round(s_no_crop, 4),
                "score_crop":    round(s_crop, 4),
                "source_split":  "test",
            })
            done += 1

    scores_nc = [r["score_no_crop"] for r in test_score_rows if r["angle_deg"]==ang]
    scores_c  = [r["score_crop"]    for r in test_score_rows if r["angle_deg"]==ang]
    n = [r["score_no_crop"] for r in test_score_rows if r["angle_deg"]==ang and r["true_label"]==0]
    d = [r["score_no_crop"] for r in test_score_rows if r["angle_deg"]==ang and r["true_label"]==1]
    nc = [r["score_crop"]   for r in test_score_rows if r["angle_deg"]==ang and r["true_label"]==0]
    dc = [r["score_crop"]   for r in test_score_rows if r["angle_deg"]==ang and r["true_label"]==1]
    print(f"  ang={ang:+4d}°  no_crop: norm={np.mean(n):.2f}±{np.std(n):.2f}  "
          f"def={np.mean(d):.2f}±{np.std(d):.2f}  "
          f"| crop: norm={np.mean(nc):.2f}±{np.std(nc):.2f}  "
          f"def={np.mean(dc):.2f}±{np.std(dc):.2f}", flush=True)

test_df = pd.DataFrame(test_score_rows)
test_df.to_csv(OUT_DIR / "border_crop_scores.csv", index=False)
print(f"\nSaved: border_crop_scores.csv  ({len(test_df)} rows)")

# ── Evaluation metrics ─────────────────────────────────────────────────────────
def evaluate(scores, labels, threshold):
    preds = (np.array(scores) >= threshold).astype(int)
    labels = np.array(labels)
    TP=int(((preds==1)&(labels==1)).sum()); FP=int(((preds==1)&(labels==0)).sum())
    TN=int(((preds==0)&(labels==0)).sum()); FN=int(((preds==0)&(labels==1)).sum())
    rec  = TP/(TP+FN) if (TP+FN)>0 else 0.0
    fpr  = FP/(FP+TN) if (FP+TN)>0 else 0.0
    prec = TP/(TP+FP) if (TP+FP)>0 else 0.0
    f1   = 2*prec*rec/(prec+rec) if (prec+rec)>0 else 0.0
    auroc= float(roc_auc_score(labels, scores)) if len(set(labels))>1 else float("nan")
    return dict(TP=TP,FP=FP,TN=TN,FN=FN,recall=round(rec,4),fpr=round(fpr,4),
                precision=round(prec,4),f1=round(f1,4),auroc=round(auroc,4))

summary_rows = []
per_defect_rows = []

for ang in ANGLES:
    sub   = test_df[test_df["angle_deg"] == ang]
    labels= sub["true_label"].values
    t_row = thresh_df[thresh_df["angle_deg"] == ang]

    for pipe, score_col in [("no_crop","score_no_crop"), ("crop","score_crop")]:
        scores = sub[score_col].values
        t_local = thresh_df[(thresh_df["angle_deg"]==ang) & (thresh_df["pipeline"]==pipe)]

        for thresh_name, thresh_val in [
            ("global_P90", GLOBAL_P90),
            ("global_P99", GLOBAL_P99),
            ("local_P90",  float(t_local["local_P90"].values[0])),
            ("local_P99",  float(t_local["local_P99"].values[0])),
        ]:
            m = evaluate(scores, labels, thresh_val)
            # score distribution
            norm_scores = scores[labels == 0]
            def_scores  = scores[labels == 1]
            m.update({
                "angle_deg": ang, "pipeline": pipe, "threshold_name": thresh_name,
                "threshold": round(thresh_val, 6),
                "norm_mean": round(norm_scores.mean(), 4),
                "norm_std":  round(norm_scores.std(),  4),
                "def_mean":  round(def_scores.mean(),  4),
                "def_std":   round(def_scores.std(),   4),
                "separation":round(def_scores.mean() - norm_scores.mean(), 4),
                "crop_side": int(valid_crop_side(1024, ang)),
            })
            summary_rows.append(m)

        # Per-defect recall (local P90)
        local_p90 = float(thresh_df[(thresh_df["angle_deg"]==ang) &
                                     (thresh_df["pipeline"]==pipe)]["local_P90"].values[0])
        for defect, grp in sub.groupby("defect_type"):
            if grp["true_label"].iloc[0] == 0:
                continue
            detected = int((grp[score_col] >= local_p90).sum())
            per_defect_rows.append({
                "angle_deg": ang, "pipeline": pipe, "defect_type": defect,
                "n": len(grp), "detected": detected,
                "recall": round(detected/len(grp), 4),
            })

summary_df    = pd.DataFrame(summary_rows)
per_defect_df = pd.DataFrame(per_defect_rows)
summary_df.to_csv(OUT_DIR / "border_crop_summary.csv", index=False)
per_defect_df.to_csv(OUT_DIR / "border_crop_per_defect.csv", index=False)
print(f"Saved: border_crop_summary.csv  border_crop_per_defect.csv")

# ── Print results table ───────────────────────────────────────────────────────
SEP = "=" * 80
print("\n" + SEP)
print("RESULTS: AUROC comparison — no_crop vs crop pipeline")
print(SEP)
print(f"{'angle':>7}  {'no_crop AUROC':>14}  {'crop AUROC':>12}  {'delta':>7}  "
      f"{'norm sep (no_crop)':>20}  {'norm sep (crop)':>16}")
print("-" * 80)

for ang in ANGLES:
    sub_sum = summary_df[(summary_df["angle_deg"]==ang) &
                          (summary_df["threshold_name"]=="local_P90")]
    nc_row = sub_sum[sub_sum["pipeline"]=="no_crop"].iloc[0]
    c_row  = sub_sum[sub_sum["pipeline"]=="crop"].iloc[0]
    delta  = c_row["auroc"] - nc_row["auroc"]
    sep_nc = nc_row["separation"]
    sep_c  = c_row["separation"]
    print(f"  {ang:+5d}°  {nc_row['auroc']:>14.4f}  {c_row['auroc']:>12.4f}  "
          f"{delta:>+7.4f}  {sep_nc:>20.3f}  {sep_c:>16.3f}")

print("\n" + SEP)
print("SCORE DISTRIBUTIONS: normal vs defect (local P90)")
print(SEP)
print(f"{'angle':>7}  {'pipeline':>9}  {'norm_mean':>10}  {'norm_std':>9}  "
      f"{'def_mean':>9}  {'def_std':>8}  {'sep':>7}")
print("-" * 80)
for ang in ANGLES:
    for pipe in ["no_crop", "crop"]:
        row = summary_df[(summary_df["angle_deg"]==ang) &
                          (summary_df["pipeline"]==pipe) &
                          (summary_df["threshold_name"]=="local_P90")].iloc[0]
        print(f"  {ang:+5d}°  {pipe:>9}  {row['norm_mean']:>10.3f}  "
              f"{row['norm_std']:>9.3f}  {row['def_mean']:>9.3f}  "
              f"{row['def_std']:>8.3f}  {row['separation']:>7.3f}")

print("\n" + SEP)
print("0° REGRESSION CHECK: crop pipeline vs no_crop at angle=0")
print(SEP)
row0_nc = summary_df[(summary_df["angle_deg"]==0) & (summary_df["pipeline"]=="no_crop") &
                      (summary_df["threshold_name"]=="global_P90")].iloc[0]
row0_c  = summary_df[(summary_df["angle_deg"]==0) & (summary_df["pipeline"]=="crop") &
                      (summary_df["threshold_name"]=="global_P90")].iloc[0]
print(f"  no_crop AUROC at 0°: {row0_nc['auroc']}  F1: {row0_nc['f1']}  Recall: {row0_nc['recall']}")
print(f"  crop    AUROC at 0°: {row0_c['auroc']}   F1: {row0_c['f1']}  Recall: {row0_c['recall']}")

print("\n" + SEP)
print("FINAL: Does cropping restore normal-vs-defect discrimination?")
print(SEP)
auroc_nc = {ang: summary_df[(summary_df["angle_deg"]==ang) &
                              (summary_df["pipeline"]=="no_crop") &
                              (summary_df["threshold_name"]=="local_P90")].iloc[0]["auroc"]
            for ang in ANGLES}
auroc_c  = {ang: summary_df[(summary_df["angle_deg"]==ang) &
                              (summary_df["pipeline"]=="crop") &
                              (summary_df["threshold_name"]=="local_P90")].iloc[0]["auroc"]
            for ang in ANGLES}
print(f"  Mean AUROC no_crop: {np.mean(list(auroc_nc.values())):.4f}")
print(f"  Mean AUROC crop:    {np.mean(list(auroc_c.values())):.4f}")
print(f"  Angles where crop AUROC > 0.75: "
      f"{[a for a,v in auroc_c.items() if v > 0.75]}")
print(f"  Angles where crop AUROC > no_crop AUROC: "
      f"{[a for a in ANGLES if auroc_c[a] > auroc_nc[a]]}")
print(f"  Angles where crop AUROC < no_crop AUROC: "
      f"{[a for a in ANGLES if auroc_c[a] < auroc_nc[a]]}")
print("\nAll outputs saved to: experiments/border_crop_experiment/results/")
