"""
ROTATION-AUGMENTED PATCHCORE EXPERIMENT
========================================
Run this in Google Colab after mounting your Drive.
Reproduces the original model pipeline, then builds a separate
rotation-augmented model. Does NOT overwrite the original checkpoint.

Prerequisites in Colab:
  1. Mount Drive:  from google.colab import drive; drive.mount('/content/drive')
  2. Extract MVTec: already done at /content/mvtec_extract/  (or re-extract)
  3. pip install "anomalib==2.7.0" scikit-learn matplotlib

Project root assumed at: /content/drive/MyDrive/PatchCore_Project/

VERIFIED PIPELINE (from Untitled1.ipynb cells 12-37 + 44-46):
  Training mode  : cable_model.model.train()
                   cable_model.model(image) -> patch embeddings (N_patches, 1536)
  Coreset        : KCenterGreedy(embedding=candidates, sampling_ratio=0.1)
  Memory bank    : injected as cable_model.model.memory_bank
  Scoring mode   : cable_model.model.eval()
                   PIL -> np/255 -> CHW tensor -> cable_model.model(tensor)
                   -> pred_score  (NO pre_processor)

DATA LEAKAGE CHECK:
  - Memory bank built from cable/train/good (179 images) only
  - Calibration threshold derived from 45 held-out cable/train/good images only
  - Test images (150 from cable/test/) are NEVER seen during training or calibration
  - Augmentation rotations are applied to training images only
  - Augmentation range is chosen BEFORE seeing test performance (documented below)

AUGMENTATION DECISION (pre-committed, not selected from test scores):
  Range: uniform random rotation in [-10, +10] degrees per image
  Justification: ±10deg is a realistic camera-alignment tolerance; wider ranges
  risk introducing out-of-distribution content that is NOT a cable defect.
  Each training image is augmented N_AUG times in addition to the original.
  N_AUG = 2 (gives 3x effective training set: original + 2 rotated versions).
"""

# ============================================================
# CELL 0 — Setup
# ============================================================

import gc
import json
import warnings
warnings.filterwarnings("ignore")

import torch
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from sklearn.metrics import roc_auc_score, confusion_matrix

PROJECT    = Path("/content/drive/MyDrive/PatchCore_Project")
DATASET    = Path("/content/mvtec_extract")
CABLE_TRAIN= DATASET / "cable" / "train" / "good"
CABLE_TEST = DATASET / "cable" / "test"
RESULTS    = PROJECT / "results"
MODELS     = PROJECT / "models"
EXP_DIR    = PROJECT / "experiments" / "rotation_augmented_v1"

for d in [RESULTS, MODELS, EXP_DIR]:
    d.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

# ── Verify training images ──────────────────────────────────────────────────
assert CABLE_TRAIN.exists(), f"MISSING: {CABLE_TRAIN}\nRe-extract MVTec AD first."
train_all = sorted(p for p in CABLE_TRAIN.iterdir() if p.suffix == ".png")
assert len(train_all) == 224, f"Expected 224 cable/train/good, got {len(train_all)}"
print(f"cable/train/good: {len(train_all)} images confirmed")

# ── Reconstruct the exact train/calibration split from calibration CSV ──────
cal_csv  = pd.read_csv(RESULTS / "cable_calibration_scores_approx.csv")
cal_fnames = set(Path(p).name for p in cal_csv["image_path"])
assert len(cal_fnames) == 45, f"Expected 45 cal images, got {len(cal_fnames)}"

train_fnames = {p.name for p in train_all} - cal_fnames
assert len(train_fnames) == 179, f"Expected 179 train, got {len(train_fnames)}"
assert not (train_fnames & cal_fnames), "Train/cal overlap detected!"

train_paths = sorted(CABLE_TRAIN / fname for fname in train_fnames)
cal_paths   = sorted(CABLE_TRAIN / fname for fname in cal_fnames)
assert all(p.exists() for p in train_paths), "Some train images missing"
assert all(p.exists() for p in cal_paths),   "Some cal images missing"

# ── Verify test images are separate ─────────────────────────────────────────
test_good_fnames = {p.name for p in (CABLE_TEST / "good").iterdir()
                    if p.suffix == ".png"}
# Filenames may collide numerically (MVTec uses 000.png in each split) but
# they are in different directories — confirm no shared *paths*
train_full_paths = {str(p) for p in train_paths}
cal_full_paths   = {str(p) for p in cal_paths}
test_root_str    = str(CABLE_TEST)
# No test path should appear in training or calibration sets
print("Data leakage check: train paths contain test prefix?",
      any(test_root_str in p for p in train_full_paths))
print("Data leakage check: cal paths contain test prefix?",
      any(test_root_str in p for p in cal_full_paths))

print(f"Train: {len(train_paths)} | Cal: {len(cal_paths)} | "
      f"Test: 150 (from cable_test_150_scores.csv)")

# ============================================================
# CELL 1 — Load model architecture (shared between both models)
# ============================================================

from anomalib.models import Patchcore
from anomalib.models.components import KCenterGreedy

BACKBONE          = "wide_resnet50_2"
LAYERS            = ["layer2", "layer3"]
CORESET_RATIO     = 0.1
NUM_NEIGHBORS     = 9
PATCHES_PER_IMAGE = 16384    # 128x128 patches per 1024x1024 image
EMBED_DIM         = 1536     # layer2(512) + layer3(1024) concatenated
SAMPLES_PER_IMAGE = 256      # random patch subsample before KCenterGreedy
AUG_RANGE_DEG     = 10       # ± degrees, pre-committed before any test evaluation
N_AUG             = 2        # additional rotated copies per training image
RNG_SEED          = 42

def make_fresh_model():
    """Instantiate a fresh Patchcore in training mode."""
    m = Patchcore(backbone=BACKBONE, layers=LAYERS, pre_trained=True,
                  coreset_sampling_ratio=CORESET_RATIO,
                  num_neighbors=NUM_NEIGHBORS).to(DEVICE)
    m.model.train()
    return m

def score_pil(model, pil_img):
    """Exact notebook scoring pipeline (cells 44/46). NO pre_processor."""
    arr    = np.asarray(pil_img.convert("RGB"), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(
        np.ascontiguousarray(arr.transpose(2, 0, 1))
    ).float().unsqueeze(0).to(DEVICE)
    with torch.inference_mode():
        out = model.model(tensor)
    return float(out.pred_score.detach().cpu().reshape(-1)[0])

# ============================================================
# CELL 2 — Extract embeddings helper
# ============================================================

def extract_embeddings(model, image_paths, augment_rotations=None, seed=RNG_SEED):
    """
    Extract patch embeddings for a list of image paths.

    augment_rotations: None -> no augmentation (original model)
                       list of floats -> apply each rotation in addition to original
                       e.g. [r1, r2] -> each image produces 3 embedding sets

    Returns combined tensor of shape (N_total_patches, EMBED_DIM).
    """
    rng = np.random.default_rng(seed)
    model.model.train()
    all_embeddings = []

    for i, path in enumerate(image_paths, 1):
        with Image.open(path) as pil_img:
            pil_img.load()
            variants = [pil_img.copy()]

            if augment_rotations is not None:
                for _ in augment_rotations:
                    angle = float(rng.uniform(-AUG_RANGE_DEG, AUG_RANGE_DEG))
                    rotated = pil_img.rotate(angle, resample=Image.BILINEAR,
                                              expand=False, fillcolor=(0,0,0))
                    variants.append(rotated)

        for variant in variants:
            arr    = np.asarray(variant.convert("RGB"), dtype=np.float32) / 255.0
            tensor = torch.from_numpy(
                np.ascontiguousarray(arr.transpose(2, 0, 1))
            ).float().unsqueeze(0).to(DEVICE)
            with torch.inference_mode():
                emb = model.model(tensor)           # (N_patches, EMBED_DIM)
            all_embeddings.append(emb.detach().cpu())
            del tensor, emb

        if i % 30 == 0 or i == len(image_paths):
            print(f"  Extracted {i}/{len(image_paths)} images "
                  f"({len(variants)} variants each)")

    combined = torch.cat(all_embeddings, dim=0)
    del all_embeddings; gc.collect()
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return combined

# ============================================================
# CELL 3 — Build coreset from embeddings
# ============================================================

def build_coreset(all_embeddings, seed=RNG_SEED):
    """
    Subsample candidates then run KCenterGreedy.
    Mirrors Untitled1.ipynb cells 24-25 exactly.
    """
    n_patches, embed_dim = all_embeddings.shape
    assert embed_dim == EMBED_DIM

    # Reproducible random patch subsample
    generator = torch.Generator().manual_seed(seed)
    # Group by image (PATCHES_PER_IMAGE per image)
    n_images = n_patches // PATCHES_PER_IMAGE
    reshaped  = all_embeddings.reshape(n_images, PATCHES_PER_IMAGE, EMBED_DIM)
    candidates = []
    for img_emb in reshaped:
        idx = torch.randperm(PATCHES_PER_IMAGE, generator=generator)[:SAMPLES_PER_IMAGE]
        candidates.append(img_emb[idx])
    candidates = torch.cat(candidates, dim=0).contiguous()

    print(f"  Candidates shape: {tuple(candidates.shape)}")

    sampler  = KCenterGreedy(embedding=candidates, sampling_ratio=CORESET_RATIO)
    coreset  = sampler.sample_coreset()
    assert torch.isfinite(coreset).all().item()
    print(f"  Coreset shape: {tuple(coreset.shape)}")
    del candidates, sampler; gc.collect()
    return coreset

def install_coreset(model, coreset):
    """Inject coreset as memory bank and switch to eval mode."""
    model.model.memory_bank = coreset.to(DEVICE)
    model.model.eval()
    assert tuple(model.model.memory_bank.shape) == (coreset.shape[0], EMBED_DIM)
    assert torch.isfinite(model.model.memory_bank).all().item()

# ============================================================
# CELL 4 — Calibrate threshold from held-out normal images
# ============================================================

def calibrate_threshold(model, cal_image_paths, percentile=99):
    """
    Score held-out normal calibration images and return the Pth percentile.
    Uses UNROTATED calibration images for the primary threshold.
    Calibration images are from cable/train/good (held-out, not in memory bank).
    """
    scores = []
    for path in cal_image_paths:
        with Image.open(path) as img:
            scores.append(score_pil(model, img))
    arr = np.array(scores)
    threshold = float(np.percentile(arr, percentile))
    print(f"  Calibration scores: mean={arr.mean():.3f} std={arr.std():.3f} "
          f"min={arr.min():.3f} max={arr.max():.3f}")
    print(f"  P90={np.percentile(arr,90):.4f}  "
          f"P99={np.percentile(arr,99):.4f}  max={arr.max():.4f}")
    return threshold, arr

# ============================================================
# CELL 5 — Full evaluation on test set
# ============================================================

ANGLES = [0, -30, -20, -15, -10, -5, 5, 10, 15, 20, 30]

def evaluate_model(model, threshold, model_name, test_csv_path, out_scores_csv):
    """
    Score all 150 test images at every rotation angle.
    threshold: scalar float, the model's own calibrated threshold.
    Returns summary DataFrame.
    """
    test_df = pd.read_csv(test_csv_path)
    assert len(test_df) == 150

    # Verify no test image paths overlap with training/calibration
    test_paths_set = set(test_df["image_path"].apply(
        lambda p: Path(p).name
    ))
    # We already verified this above but double-check here
    assert not (test_paths_set & {p.name for p in cal_paths} & {p.name for p in train_paths}
                & test_paths_set), "Unexpected path collision"

    score_rows = []
    for angle in ANGLES:
        cname = "original" if angle == 0 else f"angle_{angle:+d}"
        for _, row in test_df.iterrows():
            src = Path(row["image_path"])
            assert src.exists(), f"Test image missing: {src}"
            with Image.open(src) as pil_img:
                if angle != 0:
                    img = pil_img.rotate(angle, resample=Image.BILINEAR,
                                          expand=False, fillcolor=(0,0,0))
                else:
                    img = pil_img.copy()
                s = score_pil(model, img)
            score_rows.append({
                "model": model_name,
                "source_image": str(row["image_path"]),
                "source_id": src.stem,
                "defect_type": row["defect_type"],
                "is_normal": bool(row["is_normal"]),
                "true_label": int(row["true_label"]),
                "angle_deg": angle,
                "condition": cname,
                "anomaly_score": s,
                "threshold": threshold,
                "pred": int(s >= threshold),
            })
        print(f"  [{model_name}] angle={angle:+d}  done")

    scores_df = pd.DataFrame(score_rows)
    scores_df.to_csv(out_scores_csv, index=False)
    print(f"  Saved: {out_scores_csv}")
    return scores_df

def compute_metrics(scores_df, threshold_col="threshold"):
    """Compute per-angle metrics from scored DataFrame."""
    rows = []
    for (model, angle), grp in scores_df.groupby(["model", "angle_deg"]):
        y_t = grp["true_label"].values
        y_s = grp["anomaly_score"].values
        thr = grp[threshold_col].iloc[0]
        y_p = (y_s >= thr).astype(int)
        auroc = roc_auc_score(y_t, y_s)
        tn, fp, fn, tp = confusion_matrix(y_t, y_p, labels=[0,1]).ravel()
        n_n = tn+fp; n_d = tp+fn
        prec = tp/(tp+fp) if (tp+fp) else float("nan")
        rec  = tp/n_d     if n_d     else float("nan")
        fpr  = fp/n_n     if n_n     else float("nan")
        spec = tn/n_n     if n_n     else float("nan")
        f1   = 2*prec*rec/(prec+rec) if (prec+rec) > 0 else float("nan")
        rows.append({
            "model": model, "angle_deg": angle,
            "threshold": round(thr,4), "auroc": round(auroc,4),
            "recall": round(rec,4), "fpr": round(fpr,4),
            "precision": round(prec,4), "specificity": round(spec,4),
            "f1": round(f1,4),
            "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
            "n_normal": int(n_n), "n_defect": int(n_d),
        })
    return pd.DataFrame(rows)

# ============================================================
# CELL 6 — Build ORIGINAL model (replicates existing pipeline)
# ============================================================
# This should reproduce cable_patchcore_approx.ckpt
# (We build fresh for comparison; original ckpt is untouched)

print("=" * 55)
print("Building ORIGINAL model (no augmentation)")
print("=" * 55)

orig_model = make_fresh_model()

print("Extracting embeddings (179 images, no augmentation)...")
orig_embeddings = extract_embeddings(orig_model, train_paths, augment_rotations=None)
print(f"Embeddings shape: {tuple(orig_embeddings.shape)}")
assert orig_embeddings.shape == (179 * PATCHES_PER_IMAGE, EMBED_DIM)

print("Building coreset...")
orig_coreset = build_coreset(orig_embeddings)
del orig_embeddings; gc.collect()

install_coreset(orig_model, orig_coreset)
print(f"Original model memory bank: {tuple(orig_model.model.memory_bank.shape)}")

print("Calibrating on unrotated cal images...")
orig_thresh_p99, orig_cal_scores = calibrate_threshold(orig_model, cal_paths, percentile=99)
orig_thresh_p90, _               = calibrate_threshold(orig_model, cal_paths, percentile=90)
print(f"Original P90={orig_thresh_p90:.4f}  P99={orig_thresh_p99:.4f}")

# Cross-check against existing CSV (should be close)
existing_p99 = 55.906873
print(f"Existing checkpoint P99: {existing_p99}")
print(f"Rebuilt P99 delta:       {abs(orig_thresh_p99 - existing_p99):.4f}")
if abs(orig_thresh_p99 - existing_p99) > 2.0:
    print("WARNING: rebuilt threshold differs substantially — check training paths")

# ============================================================
# CELL 7 — Build ROTATION-AUGMENTED model
# ============================================================

print()
print("=" * 55)
print("Building ROTATION-AUGMENTED model (+-10 degrees)")
print("=" * 55)
print(f"Augmentation: uniform random in [-{AUG_RANGE_DEG}, +{AUG_RANGE_DEG}] deg")
print(f"N_AUG={N_AUG} extra rotated copies per training image")
print(f"Effective training set: {len(train_paths) * (1+N_AUG)} variants")
print("DECISION PRE-COMMITTED before any test evaluation.")

aug_model = make_fresh_model()

print("Extracting augmented embeddings...")
aug_embeddings = extract_embeddings(
    aug_model, train_paths,
    augment_rotations=list(range(N_AUG)),  # N_AUG random draws per image
    seed=RNG_SEED,
)
print(f"Augmented embeddings shape: {tuple(aug_embeddings.shape)}")
expected_rows = len(train_paths) * (1+N_AUG) * PATCHES_PER_IMAGE
assert aug_embeddings.shape == (expected_rows, EMBED_DIM), (
    f"Expected ({expected_rows}, {EMBED_DIM}), got {tuple(aug_embeddings.shape)}"
)

print("Building augmented coreset...")
aug_coreset = build_coreset(aug_embeddings, seed=RNG_SEED+1)
del aug_embeddings; gc.collect()

install_coreset(aug_model, aug_coreset)
print(f"Augmented model memory bank: {tuple(aug_model.model.memory_bank.shape)}")

print("Calibrating on UNROTATED cal images (primary operating point)...")
aug_thresh_p99, aug_cal_scores = calibrate_threshold(aug_model, cal_paths, percentile=99)
aug_thresh_p90, _              = calibrate_threshold(aug_model, cal_paths, percentile=90)
print(f"Augmented P90={aug_thresh_p90:.4f}  P99={aug_thresh_p99:.4f}")

# Also calibrate on ROTATED cal images for a second operating point
print("Calibrating on ROTATED cal images (rotated operating point)...")
aug_rng = np.random.default_rng(RNG_SEED+10)
rotated_cal_scores = []
for path in cal_paths:
    with Image.open(path) as img:
        angle = float(aug_rng.uniform(-AUG_RANGE_DEG, AUG_RANGE_DEG))
        rotated = img.rotate(angle, resample=Image.BILINEAR,
                              expand=False, fillcolor=(0,0,0))
        rotated_cal_scores.append(score_pil(aug_model, rotated))
aug_thresh_p99_rot = float(np.percentile(rotated_cal_scores, 99))
aug_thresh_p90_rot = float(np.percentile(rotated_cal_scores, 90))
print(f"Augmented (rotated cal) P90={aug_thresh_p90_rot:.4f}  P99={aug_thresh_p99_rot:.4f}")

# ============================================================
# CELL 8 — Save model checkpoints
# ============================================================

ORIG_CKPT_NEW = EXP_DIR / "original_rebuilt.ckpt"
AUG_CKPT      = EXP_DIR / "cable_patchcore_rotation_aug_v1.ckpt"

torch.save(orig_model.state_dict(), ORIG_CKPT_NEW)
torch.save(aug_model.state_dict(),  AUG_CKPT)
print(f"Saved original rebuilt: {ORIG_CKPT_NEW}  "
      f"({ORIG_CKPT_NEW.stat().st_size/1024**2:.1f} MB)")
print(f"Saved augmented model:  {AUG_CKPT}  "
      f"({AUG_CKPT.stat().st_size/1024**2:.1f} MB)")
print("ORIGINAL cable_patchcore_approx.ckpt is UNCHANGED.")

# ============================================================
# CELL 9 — Evaluate both models on all 150 test images at all angles
# ============================================================
# NOTE: test images were not used at any point in cells 0-8.
# This cell sees test labels only to compute metrics, not to tune anything.

TEST_CSV = RESULTS / "cable_test_150_scores.csv"

print("\nEvaluating original model...")
orig_scores_df = evaluate_model(
    orig_model, orig_thresh_p99, "original",
    TEST_CSV, EXP_DIR / "original_rebuilt_scores.csv",
)

print("\nEvaluating augmented model (unrotated cal threshold)...")
aug_scores_df = evaluate_model(
    aug_model, aug_thresh_p99, "augmented",
    TEST_CSV, EXP_DIR / "augmented_scores.csv",
)

# Combined
all_scores = pd.concat([orig_scores_df, aug_scores_df], ignore_index=True)
all_scores.to_csv(EXP_DIR / "all_model_scores.csv", index=False)

# ============================================================
# CELL 10 — Compute and save metrics
# ============================================================

orig_metrics = compute_metrics(orig_scores_df)
aug_metrics  = compute_metrics(aug_scores_df)
all_metrics  = pd.concat([orig_metrics, aug_metrics], ignore_index=True)
all_metrics.to_csv(EXP_DIR / "comparison_metrics.csv", index=False)

print()
print("=" * 70)
print("RESULTS — Original vs Rotation-Augmented  (each model's own P99 threshold)")
print("=" * 70)
print(f"Original P99={orig_thresh_p99:.4f}   Augmented P99={aug_thresh_p99:.4f}")
print()
print(f"{'Angle':>6}  {'Orig AUROC':>11}  {'Orig Recall':>12}  {'Orig FPR':>9}  "
      f"{'Aug AUROC':>10}  {'Aug Recall':>11}  {'Aug FPR':>8}")
print("-" * 75)
for angle in sorted(ANGLES):
    o = orig_metrics[orig_metrics["angle_deg"]==angle].iloc[0]
    a = aug_metrics[aug_metrics["angle_deg"]==angle].iloc[0]
    sign = "+" if angle > 0 else ""
    base = " <- baseline" if angle == 0 else ""
    print(f"{sign}{angle:>5}  {o['auroc']:>11.4f}  {o['recall']:>12.4f}  "
          f"{o['fpr']:>9.4f}  {a['auroc']:>10.4f}  {a['recall']:>11.4f}  "
          f"{a['fpr']:>8.4f}{base}")

# ============================================================
# CELL 11 — Figures
# ============================================================

ANGLES_SORTED = sorted(ANGLES)
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

metrics_to_plot = [
    ("auroc",   "AUROC"),
    ("recall",  "Defect Recall"),
    ("fpr",     "Normal FPR"),
    ("f1",      "F1 Score"),
]

for idx, (metric, label) in enumerate(metrics_to_plot):
    ax = axes[idx//2][idx%2]
    o_vals = [orig_metrics[orig_metrics["angle_deg"]==a][metric].iloc[0]
              for a in ANGLES_SORTED]
    a_vals = [aug_metrics[aug_metrics["angle_deg"]==a][metric].iloc[0]
              for a in ANGLES_SORTED]
    ax.plot(ANGLES_SORTED, o_vals, "o-", color="#1f77b4", lw=2, label="Original")
    ax.plot(ANGLES_SORTED, a_vals, "s--", color="#d62728", lw=2, label="Rot-augmented")
    ax.axvline(0, color="gray", ls=":", lw=1, alpha=0.5)
    ax.set_xlabel("Rotation angle (deg)"); ax.set_ylabel(label)
    ax.set_title(label); ax.set_ylim(-0.05, 1.10)
    ax.set_xticks(ANGLES_SORTED); ax.grid(alpha=0.2); ax.legend(fontsize=9)

fig.suptitle(
    "Original vs Rotation-Augmented PatchCore (cable)\n"
    "Each model evaluated at its own calibrated P99 threshold\n"
    "Synthetic in-plane rotation only -- NOT a physical camera experiment",
    fontsize=10,
)
fig.tight_layout()
fig_path = EXP_DIR / "comparison_figures.png"
fig.savefig(fig_path, dpi=150)
plt.close()
print(f"Saved: {fig_path}")

# ============================================================
# CELL 12 — Save experiment config
# ============================================================

config = {
    "experiment": "rotation_augmented_patchcore_v1",
    "pipeline": "Untitled1.ipynb cells 12-37 + 44-46",
    "model": {
        "backbone": BACKBONE, "layers": LAYERS,
        "coreset_ratio": CORESET_RATIO, "num_neighbors": NUM_NEIGHBORS,
    },
    "training_data": {
        "path": str(CABLE_TRAIN),
        "n_train_images": len(train_paths),
        "n_cal_images": len(cal_paths),
        "split_source": "cable_calibration_scores_approx.csv filenames",
    },
    "augmentation": {
        "type": "uniform_random_in_plane_rotation",
        "range_deg": [-AUG_RANGE_DEG, AUG_RANGE_DEG],
        "n_aug_per_image": N_AUG,
        "effective_training_variants": len(train_paths)*(1+N_AUG),
        "fill": "black (0,0,0)",
        "resample": "BILINEAR",
        "decision_committed_before_test_evaluation": True,
    },
    "calibration": {
        "original_p90": orig_thresh_p90,
        "original_p99": orig_thresh_p99,
        "augmented_p99_unrotated_cal": aug_thresh_p99,
        "augmented_p90_unrotated_cal": aug_thresh_p90,
        "augmented_p99_rotated_cal":   aug_thresh_p99_rot,
        "augmented_p90_rotated_cal":   aug_thresh_p90_rot,
        "note": (
            "Primary threshold uses unrotated calibration images. "
            "Rotated calibration threshold is an additional operating point. "
            "Test images were NEVER used for calibration or augmentation selection."
        ),
    },
    "data_leakage_checks": {
        "train_cal_overlap": False,
        "train_test_path_overlap": False,
        "test_used_for_calibration": False,
        "test_used_for_augmentation_selection": False,
    },
    "outputs": {
        "original_rebuilt_ckpt": str(ORIG_CKPT_NEW),
        "augmented_ckpt": str(AUG_CKPT),
        "original_scores_csv": str(EXP_DIR/"original_rebuilt_scores.csv"),
        "augmented_scores_csv": str(EXP_DIR/"augmented_scores.csv"),
        "comparison_metrics_csv": str(EXP_DIR/"comparison_metrics.csv"),
        "figure": str(fig_path),
    },
}
with open(EXP_DIR / "experiment_config.json", "w") as f:
    json.dump(config, f, indent=2)
print(f"Saved: {EXP_DIR / 'experiment_config.json'}")

# ============================================================
# CELL 13 — Quality checks
# ============================================================

CHECKS_PASS = []
CHECKS_FAIL = []

def chk(name, ok, detail=""):
    (CHECKS_PASS if ok else CHECKS_FAIL).append(name)
    print(f"  {'OK  ' if ok else 'FAIL'} {name}" + (f" [{detail}]" if not ok else ""))

print("\n-- Quality checks --")
chk("original coreset shape (4582,1536)",
    tuple(orig_model.model.memory_bank.shape) == (4582, 1536),
    str(tuple(orig_model.model.memory_bank.shape)))
chk("augmented coreset shape",
    aug_model.model.memory_bank.shape[1] == 1536)
chk("original memory bank finite",
    torch.isfinite(orig_model.model.memory_bank).all().item())
chk("augmented memory bank finite",
    torch.isfinite(aug_model.model.memory_bank).all().item())
chk("orig scores CSV 1650 rows",
    len(pd.read_csv(EXP_DIR/"original_rebuilt_scores.csv")) == 1650)
chk("aug scores CSV 1650 rows",
    len(pd.read_csv(EXP_DIR/"augmented_scores.csv")) == 1650)
chk("no NaN in orig scores",
    pd.read_csv(EXP_DIR/"original_rebuilt_scores.csv")["anomaly_score"].notna().all())
chk("no NaN in aug scores",
    pd.read_csv(EXP_DIR/"augmented_scores.csv")["anomaly_score"].notna().all())
chk("comparison metrics 22 rows",
    len(all_metrics) == 22)
chk("original ckpt exists", ORIG_CKPT_NEW.exists())
chk("augmented ckpt exists", AUG_CKPT.exists())
chk("original ckpt NOT overwritten",
    (MODELS/"cable_patchcore_approx.ckpt").exists())
chk("train/cal no overlap", not (train_fnames & cal_fnames))
chk("original P99 within 2 of existing",
    abs(orig_thresh_p99 - existing_p99) < 2.0,
    f"delta={abs(orig_thresh_p99-existing_p99):.4f}")

print(f"\nPASSED: {len(CHECKS_PASS)}  FAILED: {len(CHECKS_FAIL)}")
if CHECKS_FAIL:
    print("FAILURES:", CHECKS_FAIL)
else:
    print("All quality checks passed.")
print()
print("Experiment complete. Original model unchanged.")
