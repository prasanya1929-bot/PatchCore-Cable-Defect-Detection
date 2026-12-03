"""
SYNTHETIC IN-PLANE ROTATION ROBUSTNESS EXPERIMENT
==================================================
Category    : cable (MVTec AD)
Model       : cable_patchcore_approx.ckpt  WideResNet50-2 approx coreset
Test set    : cable_test_150/cable/test/  150 images (58 normal, 92 defect)
              Labels from results/cable_test_150_scores.csv

Scoring     : EXACT reuse of verified pipeline (Untitled1.ipynb cell 44):
                PIL -> rotate -> np/255 -> CHW tensor -> model.model(tensor)
                NO pre_processor, NO ImageNet normalize, NO resize

Rotation    : PIL.Image.rotate(angle, resample=BILINEAR, expand=False,
              fillcolor=(0,0,0)) — bilinear interpolation, black constant
              fill for exposed corners, original image dimensions preserved

Angles (°)  : 0 (original), -30,-20,-15,-10,-5, +5,+10,+15,+20,+30

Thresholds  : P99=55.906873  P90=51.171347  — FIXED, not tuned here

Saved images: rotation_dataset/cable/<condition>/<defect_type>/<filename>
Results     : results/cable_rotation_scores.csv
              results/cable_rotation_summary.csv
              results/figures/cable_rotation_examples.png

CAUTION: Synthetic in-plane PIL rotation only.
NOT a real physical camera-viewpoint experiment.
"""

import warnings
warnings.filterwarnings("ignore")

import sys
import shutil
import torch
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from sklearn.metrics import roc_auc_score, confusion_matrix
from anomalib.models import Patchcore

# ── Configuration ─────────────────────────────────────────────────────────────
CKPT            = Path("cable_patchcore_approx.ckpt")
TEST_CSV        = Path("results/cable_test_150_scores.csv")
RESULTS_DIR     = Path("results")
FIGURES_DIR     = RESULTS_DIR / "figures"
DATASET_DIR     = Path("rotation_dataset/cable")
SCORES_OUT      = RESULTS_DIR / "cable_rotation_scores.csv"
SUMMARY_OUT     = RESULTS_DIR / "cable_rotation_summary.csv"
FIGURE_OUT      = FIGURES_DIR / "cable_rotation_examples.png"

THRESHOLD_P99   = 55.906873
THRESHOLD_P90   = 51.171347

ANGLES          = [0, -30, -20, -15, -10, -5, 5, 10, 15, 20, 30]
FILL_COLOR      = (0, 0, 0)
INTERPOLATION   = Image.BILINEAR
EXPAND          = False

# ── Conflict check — abort rather than overwrite ──────────────────────────────
for p in (SCORES_OUT, SUMMARY_OUT, FIGURE_OUT):
    if p.exists():
        sys.exit(f"CONFLICT: {p} already exists. Move it before re-running.")
if DATASET_DIR.exists() and any(DATASET_DIR.iterdir()):
    sys.exit(f"CONFLICT: {DATASET_DIR} already contains files.")

_, _, free = shutil.disk_usage(".")
needed_bytes = 150 * 11 * 1_400_000   # ~1.4 MB avg per PNG
if free < needed_bytes * 1.2:
    sys.exit(f"DISK: need ~{needed_bytes/1024**3:.1f} GB, only {free/1024**3:.1f} GB free.")

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
DATASET_DIR.mkdir(parents=True, exist_ok=True)

# ── Load model ────────────────────────────────────────────────────────────────
print("Loading model...")
ckpt  = torch.load(CKPT, map_location="cpu", weights_only=False)
model = Patchcore(
    backbone="wide_resnet50_2", layers=["layer2", "layer3"],
    pre_trained=False, coreset_sampling_ratio=0.1, num_neighbors=9,
)
res = model.load_state_dict(ckpt, strict=True)
assert not res.missing_keys and not res.unexpected_keys
model.eval()
bank = model.model.memory_bank
assert tuple(bank.shape) == (4582, 1536) and torch.isfinite(bank).all().item()
print(f"  {CKPT.name}  bank={tuple(bank.shape)}  device=cpu")

# ── Scoring function — exact notebook pipeline ────────────────────────────────
def score_image(pil_img: Image.Image) -> float:
    """Raw float CHW -> model.model directly. No pre_processor."""
    arr    = np.asarray(pil_img.convert("RGB"), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(
        np.ascontiguousarray(arr.transpose(2, 0, 1))
    ).float().unsqueeze(0)
    with torch.inference_mode():
        out = model.model(tensor)
    return float(out.pred_score.detach().cpu().reshape(-1)[0])

# ── Load test manifest ────────────────────────────────────────────────────────
test_df = pd.read_csv(TEST_CSV)
assert len(test_df) == 150
assert test_df["anomaly_score"].notna().all()
missing = [p for p in test_df["image_path"] if not Path(p).exists()]
assert not missing, f"{len(missing)} images missing. First: {missing[0]}"

n_normal = int(test_df["is_normal"].sum())
n_defect = int((~test_df["is_normal"]).sum())
print(f"\nTest set : {len(test_df)} images  (normal={n_normal}, defect={n_defect})")
print(f"Angles   : {ANGLES}")
print(f"Rotation : BILINEAR, expand=False, fill={FILL_COLOR}")
print(f"Outputs  : {SCORES_OUT}, {SUMMARY_OUT}, {FIGURE_OUT}")
print()

# ── Condition label helper ────────────────────────────────────────────────────
def condition_name(angle: int) -> str:
    return "original" if angle == 0 else f"angle_{angle:+d}"

# ── Main loop — save images + score ──────────────────────────────────────────
score_rows   = []
summary_rows = []
saved_counts = {}      # condition -> count
total_saved  = 0
total_errors = []

total_ops = len(ANGLES) * len(test_df)
done = 0

for angle in ANGLES:
    cname = condition_name(angle)
    saved_counts[cname] = 0

    for _, row in test_df.iterrows():
        src_path   = Path(row["image_path"])
        defect_cat = row["defect_type"]

        # Destination: rotation_dataset/cable/<condition>/<defect_cat>/<filename>
        dest_dir  = DATASET_DIR / cname / defect_cat
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / src_path.name

        try:
            with Image.open(src_path) as pil_img:
                pil_img.load()
                # Apply rotation (angle=0 uses original pixels unchanged)
                if angle != 0:
                    rotated = pil_img.rotate(
                        angle,
                        resample=INTERPOLATION,
                        expand=EXPAND,
                        fillcolor=FILL_COLOR,
                    )
                else:
                    rotated = pil_img.copy()

                # Save rotated image
                rotated.save(dest_path, format="PNG")
                saved_counts[cname] += 1
                total_saved += 1

                # Score
                score = score_image(rotated)

        except Exception as exc:
            score = float("nan")
            total_errors.append(f"angle={angle}  {src_path.name}: {exc}")

        score_rows.append({
            "source_image"  : str(src_path),
            "source_id"     : src_path.stem,
            "defect_type"   : defect_cat,
            "is_normal"     : bool(row["is_normal"]),
            "true_label"    : int(row["true_label"]),
            "angle_deg"     : angle,
            "condition"     : cname,
            "anomaly_score" : score,
            "saved_path"    : str(dest_path),
        })

        done += 1

    # Progress
    finite = sum(1 for r in score_rows if r["condition"] == cname
                 and np.isfinite(r["anomaly_score"]))
    print(f"  {cname:<18}  saved={saved_counts[cname]:3d}  "
          f"scored={finite:3d}/{len(test_df)}  "
          f"({done}/{total_ops})")

    # ── Metrics for this angle ────────────────────────────────────────────────
    angle_rows  = [r for r in score_rows if r["condition"] == cname]
    y_true      = np.array([r["true_label"]    for r in angle_rows])
    y_scores    = np.array([r["anomaly_score"] for r in angle_rows])
    mask        = np.isfinite(y_scores)
    y_true_v    = y_true[mask];  y_scores_v = y_scores[mask]

    auroc = roc_auc_score(y_true_v, y_scores_v) if mask.all() else float("nan")

    for tname, thresh in [("P90", THRESHOLD_P90), ("P99", THRESHOLD_P99)]:
        y_pred          = (y_scores_v >= thresh).astype(int)
        tn, fp, fn, tp  = confusion_matrix(y_true_v, y_pred, labels=[0,1]).ravel()
        n_norm          = tn + fp
        n_def           = tp + fn
        prec  = tp/(tp+fp)       if (tp+fp) else float("nan")
        rec   = tp/n_def         if n_def   else float("nan")
        spec  = tn/n_norm        if n_norm  else float("nan")
        fpr   = fp/n_norm        if n_norm  else float("nan")
        f1    = 2*prec*rec/(prec+rec) if (prec+rec) > 0 else float("nan")

        summary_rows.append({
            "condition"      : cname,
            "angle_deg"      : angle,
            "threshold_name" : tname,
            "threshold"      : thresh,
            "n_total"        : int(mask.sum()),
            "n_normal"       : int(n_norm),
            "n_defect"       : int(n_def),
            "n_errors"       : int((~mask).sum()),
            "auroc"          : round(auroc, 4),
            "recall"         : round(rec,   4),
            "fpr"            : round(fpr,   4),
            "precision"      : round(prec,  4),
            "specificity"    : round(spec,  4),
            "f1"             : round(f1,    4),
            "TP"             : int(tp), "FP": int(fp),
            "TN"             : int(tn), "FN": int(fn),
        })

# ── Save CSVs ─────────────────────────────────────────────────────────────────
scores_df  = pd.DataFrame(score_rows)
summary_df = pd.DataFrame(summary_rows)
scores_df.to_csv(SCORES_OUT,  index=False)
summary_df.to_csv(SUMMARY_OUT, index=False)
print(f"\nSaved: {SCORES_OUT}  ({len(scores_df)} rows)")
print(f"Saved: {SUMMARY_OUT} ({len(summary_df)} rows)")

# ── Visual comparison sheet ───────────────────────────────────────────────────
print("\nGenerating visual comparison sheet...")

# Pick one normal image and one defective image for the panel
normal_path = Path(
    test_df[test_df["is_normal"]]["image_path"].iloc[0]
)
# Pick a bent_wire defect (highest recall — most visible)
defect_row = test_df[test_df["defect_type"] == "bent_wire"].iloc[0]
defect_path = Path(defect_row["image_path"])

PANEL_ANGLES  = [0, -20, -10, 10, 20, 30]
THUMB_SIZE    = (256, 256)
n_rows, n_cols = 2, len(PANEL_ANGLES)

fig, axes = plt.subplots(
    n_rows, n_cols,
    figsize=(n_cols * 2.8, n_rows * 3.2),
    tight_layout=True,
)
fig.suptitle(
    "Synthetic in-plane rotation — cable PatchCore\n"
    "(PIL BILINEAR, expand=False, black fill — NOT a real camera-view experiment)",
    fontsize=9, y=1.02,
)

for col_idx, angle in enumerate(PANEL_ANGLES):
    for row_idx, (img_path, row_label) in enumerate([
        (normal_path, "Normal"),
        (defect_path, f"Defect ({defect_row['defect_type']})"),
    ]):
        ax = axes[row_idx][col_idx]
        with Image.open(img_path) as pil_img:
            img = pil_img.convert("RGB")
            if angle != 0:
                img = img.rotate(angle, resample=INTERPOLATION,
                                 expand=EXPAND, fillcolor=FILL_COLOR)
            thumb = img.resize(THUMB_SIZE, Image.BILINEAR)

        # Lookup score from summary
        cname = condition_name(angle)
        match = scores_df[
            (scores_df["condition"] == cname) &
            (scores_df["source_image"] == str(img_path))
        ]
        score_str = (f"score={match['anomaly_score'].iloc[0]:.2f}"
                     if len(match) else "n/a")
        verdict_p99 = (
            "DEFECT" if (len(match) and
                         match["anomaly_score"].iloc[0] >= THRESHOLD_P99)
            else "PASS"
        )

        ax.imshow(np.array(thumb))
        ax.set_title(
            f"{row_label}\n{'+' if angle > 0 else ''}{angle}°  {score_str}\n"
            f"P99→{verdict_p99}",
            fontsize=7,
        )
        ax.axis("off")

plt.savefig(FIGURE_OUT, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {FIGURE_OUT}")

# ── Print results ─────────────────────────────────────────────────────────────
print()
print("=" * 76)
print("RESULTS — Synthetic in-plane rotation, cable, 150 test images")
print("Threshold fixed (NOT tuned on rotated images).")
print("=" * 76)

for tname in ["P99", "P90"]:
    sub = summary_df[summary_df["threshold_name"] == tname]
    tval = THRESHOLD_P99 if tname == "P99" else THRESHOLD_P90
    print(f"\nThreshold {tname} = {tval}")
    print(f"  {'Condition':<20} {'Angle':>6}  {'AUROC':>6}  "
          f"{'Recall':>7}  {'FPR':>6}  {'F1':>6}  TP   FP   TN   FN")
    print("  " + "-" * 76)
    for _, r in sub.iterrows():
        sign = "+" if r["angle_deg"] > 0 else ""
        print(f"  {r['condition']:<20} {sign}{r['angle_deg']:>5}°  "
              f"{r['auroc']:>6.4f}  {r['recall']:>7.4f}  "
              f"{r['fpr']:>6.4f}  {r['f1']:>6.4f}  "
              f"{r['TP']:>3}  {r['FP']:>3}  {r['TN']:>3}  {r['FN']:>3}")

# ── Final report ──────────────────────────────────────────────────────────────
print()
print("=" * 76)
print("FILE SUMMARY")
print("=" * 76)
print(f"  Rotated images saved  : {total_saved}")
for cname, cnt in saved_counts.items():
    print(f"    {cname:<20} {cnt:3d} images")
print(f"  Per-image scores CSV  : {SCORES_OUT}  "
      f"({SCORES_OUT.stat().st_size//1024} KB)")
print(f"  Summary CSV           : {SUMMARY_OUT}  "
      f"({SUMMARY_OUT.stat().st_size//1024} KB)")
print(f"  Visual comparison     : {FIGURE_OUT}  "
      f"({FIGURE_OUT.stat().st_size//1024} KB)")
print(f"  Dataset folder        : {DATASET_DIR}")
print(f"  Errors                : {len(total_errors)}")
if total_errors:
    for e in total_errors:
        print(f"    {e}")
print()
print("Threshold P99=55.907 is PROVISIONAL — not tuned here.")
print("Model, preprocessing, checkpoint, and source images unchanged.")
if total_errors:
    print(f"\nWARNING: {len(total_errors)} errors — experiment INCOMPLETE.")
    sys.exit(1)
else:
    print("Experiment completed successfully.")
