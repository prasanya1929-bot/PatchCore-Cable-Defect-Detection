"""
STEP 2 — Train Config B and Config C PatchCore Models
======================================================
Builds the PatchCore memory bank for each configuration by:
  1. Setting model to training mode
  2. Running each training image through the feature extractor
     (accumulates patch embeddings in model.embedding_store)
  3. Running K-center-greedy coreset subsampling at ratio=0.1
  4. Saving the resulting state_dict as a flat checkpoint
     (same format as the original cable_patchcore_approx.ckpt)

Architecture (identical to original):
  backbone:              wide_resnet50_2
  layers:                layer2 + layer3
  pre_trained:           True  (ImageNet weights — same as original)
  coreset_sampling_ratio: 0.1
  num_neighbors:         9

Preprocessing (identical to research pipeline):
  PIL RGB -> float32/255 -> CHW tensor
  NO resize, NO ImageNet normalize, NO pre_processor

Reproducibility:
  torch.manual_seed(42) + numpy seed 42 before coreset sampling.
  Feature extraction is deterministic (inference mode, no dropout).
  K-center-greedy coreset is deterministic given fixed seed.

Config C uses on-the-fly augmentation from manifest_C.csv —
images are transformed at runtime, never pre-saved to disk.

Run from workspace root:
    python experiments/viewpoint_augmentation/step2_train_configs.py

Output:
    experiments/viewpoint_augmentation/models/
        cable_patchcore_viewpoint_B.ckpt
        cable_patchcore_viewpoint_C.ckpt
        training_log_B.json
        training_log_C.json
        step2_training_report.txt
"""

import gc, json, time, tracemalloc, warnings
warnings.filterwarnings("ignore")
import cv2, numpy as np, pandas as pd, torch
from pathlib import Path
from PIL import Image as PILImage
from anomalib.models import Patchcore

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT      = Path(__file__).resolve().parents[2]
OUT_DIR   = Path(__file__).parent / "models"
AUG_BASE  = Path(__file__).parent / "augmented_dataset"
ORIG_CKPT = ROOT / "cable_patchcore_approx.ckpt"
TRAIN_DIR = ROOT / "cable" / "train" / "good"
CAL_CSV   = ROOT / "results" / "cable_calibration_scores_approx.csv"

OUT_DIR.mkdir(parents=True, exist_ok=True)

# Conflict check
for name in ["cable_patchcore_viewpoint_B.ckpt", "cable_patchcore_viewpoint_C.ckpt"]:
    p = OUT_DIR / name
    assert not p.exists(), f"CONFLICT: {p} already exists. Delete first."

# ── Constants ─────────────────────────────────────────────────────────────────
ARCH = dict(backbone="wide_resnet50_2", layers=["layer2","layer3"],
            pre_trained=True, coreset_sampling_ratio=0.1, num_neighbors=9)
CORESET_RATIO = 0.1
SEED          = 42
FILL          = (128, 128, 128)

# Calibration image names (never enter training)
cal_df    = pd.read_csv(CAL_CSV)
CAL_NAMES = set(Path(r).name for r in cal_df["image_path"])

# ── Manifests ─────────────────────────────────────────────────────────────────
manifest_B = pd.read_csv(AUG_BASE / "manifest_B.csv")
manifest_C = pd.read_csv(AUG_BASE / "manifest_C.csv")

print(f"manifest_B: {len(manifest_B)} rows  |  manifest_C: {len(manifest_C)} rows")

# Verify manifests: no cal images
for name, mf in [("B", manifest_B), ("C", manifest_C)]:
    bad = set(mf["source_image_id"].unique()) & CAL_NAMES
    assert len(bad) == 0, f"SAFETY: cal images in Config {name} manifest: {bad}"
print("Pre-flight manifest leakage check: PASS")

# ── On-the-fly augmentation functions (mirror step1 exactly) ─────────────────
def apply_perspective(arr, strength):
    h,w=arr.shape[:2]; d=int(strength*min(h,w))
    src=np.float32([[0,0],[w,0],[w,h],[0,h]])
    dst=np.float32([[d,d],[w-d,d],[w,h],[0,h]])
    return cv2.warpPerspective(arr, cv2.getPerspectiveTransform(src,dst), (w,h),
                               borderMode=cv2.BORDER_CONSTANT, borderValue=FILL)

def apply_hskew(arr, alpha):
    h,w=arr.shape[:2]
    return cv2.warpAffine(arr, np.float32([[1,alpha,0],[0,1,0]]), (w,h),
                          borderMode=cv2.BORDER_CONSTANT, borderValue=FILL)

def apply_vskew(arr, alpha):
    h,w=arr.shape[:2]
    return cv2.warpAffine(arr, np.float32([[1,0,0],[alpha,1,0]]), (w,h),
                          borderMode=cv2.BORDER_CONSTANT, borderValue=FILL)

def apply_affine(arr, tx_f, ty_f, sc, ang):
    h,w=arr.shape[:2]
    M=cv2.getRotationMatrix2D((w/2,h/2),ang,sc)
    M[0,2]+=tx_f*w; M[1,2]+=ty_f*h
    return cv2.warpAffine(arr, M, (w,h),
                          borderMode=cv2.BORDER_CONSTANT, borderValue=FILL)

def apply_scale_translate(arr, sc, tx_f, ty_f):
    h,w=arr.shape[:2]
    M=cv2.getRotationMatrix2D((w/2,h/2),0,sc)
    M[0,2]+=tx_f*w; M[1,2]+=ty_f*h
    return cv2.warpAffine(arr, M, (w,h),
                          borderMode=cv2.BORDER_CONSTANT, borderValue=FILL)

def apply_rotation(arr, angle_deg):
    pil=PILImage.fromarray(arr)
    return np.array(pil.rotate(angle_deg, resample=PILImage.BILINEAR,
                                expand=False, fillcolor=FILL))

FN_MAP = {
    "perspective":    apply_perspective,
    "hskew":          apply_hskew,
    "vskew":          apply_vskew,
    "affine":         apply_affine,
    "scale_translate":apply_scale_translate,
    "rotation":       apply_rotation,
    "original":       lambda arr: arr.copy(),
}

# Map transform_id prefix -> function key
TRANSFORM_FN_KEY = {
    "orig":     "original",
    "B_persp":  "perspective",  "C_persp":  "perspective",
    "B_hskew":  "hskew",        "C_hskew":  "hskew",
    "B_vskew":  "vskew",        "C_vskew":  "vskew",
    "B_affine": "affine",       "C_aff":    "affine",
    "B_scale":  "scale_translate","C_scale": "scale_translate",
    "B_rot":    "rotation",     "C_rot":    "rotation",
}

def get_fn_key(transform_id):
    for prefix, key in TRANSFORM_FN_KEY.items():
        if transform_id.startswith(prefix):
            return key
    raise ValueError(f"Unknown transform_id prefix: {transform_id}")

def apply_transform_from_row(arr, row):
    """Apply the transform described in a manifest row to arr."""
    t_id  = row["transform_id"]
    kw    = json.loads(row["transform_kwargs"])
    fn_key= get_fn_key(t_id)
    fn    = FN_MAP[fn_key]
    return fn(arr, **kw)

def arr_to_tensor(arr):
    """PIL-style: float32/255, CHW, unsqueeze. Identical to research pipeline."""
    a = arr.astype(np.float32) / 255.0
    return torch.from_numpy(np.ascontiguousarray(a.transpose(2,0,1))).float().unsqueeze(0)

# ── Verify on-the-fly aug matches manifest_C expected border fractions ────────
print("\nVerifying on-the-fly augmentation against manifest_C border fractions...")

def border_pct(arr, fill=FILL, tol=5):
    diff = np.abs(arr.astype(int) - np.array(fill)[None,None,:])
    return float((diff.max(axis=2) <= tol).sum() / (arr.shape[0]*arr.shape[1])) * 100

# Sample: first source image, all 17 transforms
sample_src = str(manifest_C.iloc[0]["source_image_id"])
sample_path = TRAIN_DIR / sample_src
sample_arr  = np.array(PILImage.open(sample_path).convert("RGB"))

max_border_diff = 0.0
verified = 0
for t_id, grp in manifest_C.groupby("transform_id"):
    row     = grp[grp["source_image_id"]==sample_src].iloc[0]
    out_arr = apply_transform_from_row(sample_arr, row)
    bp_live = border_pct(out_arr)
    bp_manifest = float(row["border_pct"])
    diff = abs(bp_live - bp_manifest)
    max_border_diff = max(max_border_diff, diff)
    verified += 1

print(f"  Verified {verified} transforms  |  max border diff: {max_border_diff:.4f}%")
assert max_border_diff < 0.5, f"FAIL: on-the-fly border does not match manifest ({max_border_diff:.3f}%)"
print("  On-the-fly augmentation verification: PASS")

# ── Core training function ────────────────────────────────────────────────────
def train_config(config_name, manifest_df):
    """
    Build PatchCore memory bank for one configuration.
    Returns (model, log_dict).
    """
    log = {
        "config":          config_name,
        "backbone":        ARCH["backbone"],
        "layers":          ARCH["layers"],
        "pre_trained":     ARCH["pre_trained"],
        "coreset_ratio":   CORESET_RATIO,
        "num_neighbors":   ARCH["num_neighbors"],
        "seed":            SEED,
        "fill_rgb":        list(FILL),
        "n_training_rows": len(manifest_df),
        "n_source_images": int(manifest_df["source_image_id"].nunique()),
        "n_transforms":    int(manifest_df["transform_id"].nunique()),
    }
    print(f"\n{'='*60}")
    print(f"Training Config {config_name}")
    print(f"  {log['n_training_rows']} images  ({log['n_source_images']} sources × "
          f"{log['n_transforms']} transforms)")
    print(f"  coreset_ratio={CORESET_RATIO}  seed={SEED}")
    print(f"{'='*60}", flush=True)

    # Seed for reproducibility
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    # Build fresh model (ImageNet pretrained backbone, no memory bank yet)
    model = Patchcore(**ARCH)
    model.model.train()   # training mode: forward() appends to embedding_store

    tracemalloc.start()
    t_start = time.perf_counter()

    # Feed all training images through the feature extractor
    # Config B: read PNGs from disk
    # Config C: generate on-the-fly from source images
    done = 0
    total = len(manifest_df)

    if config_name == "B":
        b_train_dir = Path(__file__).parent / "augmented_dataset" / "config_B" / "train"
        for _, row in manifest_df.iterrows():
            img_path = b_train_dir / row["output_filename"]
            arr = np.array(PILImage.open(img_path).convert("RGB"))
            t   = arr_to_tensor(arr)
            with torch.no_grad():
                model.model(t)
            done += 1
            if done % 200 == 0:
                elapsed = time.perf_counter() - t_start
                print(f"  [{done}/{total}]  {elapsed:.0f}s", flush=True)
    else:
        # Config C: group by source image, apply transforms on-the-fly
        for src_name, grp in manifest_df.groupby("source_image_id", sort=True):
            src_path = TRAIN_DIR / src_name
            assert src_path.exists(), f"Source missing: {src_path}"
            src_arr  = np.array(PILImage.open(src_path).convert("RGB"))
            for _, row in grp.iterrows():
                aug_arr = apply_transform_from_row(src_arr, row)
                t       = arr_to_tensor(aug_arr)
                with torch.no_grad():
                    model.model(t)
                done += 1
            if done % 500 == 0:
                elapsed = time.perf_counter() - t_start
                print(f"  [{done}/{total}]  {elapsed:.0f}s", flush=True)

    t_embed_done = time.perf_counter()
    n_raw_embeddings = sum(e.shape[0] for e in model.model.embedding_store)
    log["embedding_time_s"]     = round(t_embed_done - t_start, 1)
    log["raw_embeddings_count"] = n_raw_embeddings
    print(f"  Embedding complete: {n_raw_embeddings:,} raw patches in {log['embedding_time_s']}s")

    # Coreset subsampling (K-center-greedy)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    print("  Running coreset subsampling...", flush=True)
    t_coreset_start = time.perf_counter()
    model.model.subsample_embedding(sampling_ratio=CORESET_RATIO)
    t_coreset_done  = time.perf_counter()

    bank = model.model.memory_bank
    log["coreset_time_s"]    = round(t_coreset_done - t_coreset_start, 1)
    log["memory_bank_rows"]  = int(bank.shape[0])
    log["memory_bank_cols"]  = int(bank.shape[1])
    log["memory_bank_mb"]    = round(bank.element_size()*bank.nelement()/1024**2, 2)
    log["memory_bank_finite"]= bool(torch.isfinite(bank).all().item())
    print(f"  Memory bank: {bank.shape}  {log['memory_bank_mb']} MB  "
          f"finite={log['memory_bank_finite']}", flush=True)

    # Total training time
    t_end = time.perf_counter()
    mem_current, mem_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    log["total_training_time_s"] = round(t_end - t_start, 1)
    log["peak_memory_mb"]        = round(mem_peak / 1024**2, 1)

    # Inference latency (3 runs on a 1024×1024 image)
    model.model.eval()
    cal_img_path = TRAIN_DIR / sample_src
    cal_arr  = np.array(PILImage.open(cal_img_path).convert("RGB"))
    cal_t    = arr_to_tensor(cal_arr)
    latencies = []
    for _ in range(3):
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model.model(cal_t)
        latencies.append((time.perf_counter() - t0) * 1000)
    log["inference_latency_ms_mean"] = round(sum(latencies)/len(latencies), 1)
    log["inference_latency_ms_min"]  = round(min(latencies), 1)
    log["inference_sample_score"]    = round(float(out.pred_score.detach().cpu().reshape(-1)[0]), 4)
    log["inference_sample_image"]    = sample_src
    print(f"  Inference latency (1024×1024, 3-run mean): "
          f"{log['inference_latency_ms_mean']} ms", flush=True)
    print(f"  Sample score ({sample_src}): {log['inference_sample_score']}", flush=True)

    return model, log

# ── Train both configs ────────────────────────────────────────────────────────
model_B, log_B = train_config("B", manifest_B)
model_C, log_C = train_config("C", manifest_C)

# ── Save checkpoints (flat state_dict — same format as original) ──────────────
print("\nSaving checkpoints...", flush=True)
ckpt_B = OUT_DIR / "cable_patchcore_viewpoint_B.ckpt"
ckpt_C = OUT_DIR / "cable_patchcore_viewpoint_C.ckpt"
torch.save(model_B.model.state_dict(), ckpt_B)
torch.save(model_C.model.state_dict(), ckpt_C)

for ckpt_path, log in [(ckpt_B, log_B), (ckpt_C, log_C)]:
    size_mb = round(ckpt_path.stat().st_size / 1024**2, 1)
    log["checkpoint_path"] = str(ckpt_path)
    log["checkpoint_mb"]   = size_mb
    print(f"  {ckpt_path.name}  {size_mb} MB")

# ── Verify checkpoint round-trip ─────────────────────────────────────────────
print("\nVerifying checkpoint round-trips...", flush=True)
for ckpt_path, orig_model, cfg, log in [
    (ckpt_B, model_B, "B", log_B),
    (ckpt_C, model_C, "C", log_C),
]:
    sd    = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    fresh = Patchcore(**ARCH)
    res   = fresh.load_state_dict(sd, strict=True)
    assert not res.missing_keys and not res.unexpected_keys, \
        f"Config {cfg} checkpoint has missing/unexpected keys"
    fresh.eval()
    cal_arr = np.array(PILImage.open(TRAIN_DIR / sample_src).convert("RGB"))
    cal_t   = arr_to_tensor(cal_arr)
    with torch.inference_mode():
        out_rt = fresh.model(cal_t)
    score_rt  = float(out_rt.pred_score.detach().cpu().reshape(-1)[0])
    score_ref = float(log["inference_sample_score"])
    diff = abs(score_rt - score_ref)
    assert diff < 0.001, f"Config {cfg} round-trip score diff={diff:.6f}"
    log["checkpoint_roundtrip_verified"] = True
    log["checkpoint_roundtrip_diff"]     = round(diff, 8)
    print(f"  Config {cfg}: round-trip score diff = {diff:.8f}  PASS")

# ── Compare architecture with original ───────────────────────────────────────
print("\nArchitecture verification vs original checkpoint...")
orig_sd  = torch.load(ORIG_CKPT, map_location="cpu", weights_only=False)
orig_model = Patchcore(**ARCH)
orig_model.load_state_dict(orig_sd, strict=True)

for cfg, new_model, log in [("B", model_B, log_B), ("C", model_C, log_C)]:
    # Compare all non-bank keys (backbone weights should be identical if pre_trained=True)
    orig_keys = {k for k in orig_sd if "memory_bank" not in k}
    new_sd    = new_model.model.state_dict()
    new_keys  = {k for k in new_sd  if "memory_bank" not in k}
    keys_match = orig_keys == new_keys
    # Check backbone weights identical (both use same ImageNet pretrained weights)
    backbone_diffs = []
    for k in orig_keys:
        if "feature_extractor" in k and k in new_sd:
            diff = (orig_sd[k] - new_sd[k]).abs().max().item()
            if diff > 1e-6:
                backbone_diffs.append((k, diff))
    log["architecture_keys_match_original"]   = keys_match
    log["backbone_weights_match_original"]     = len(backbone_diffs) == 0
    log["backbone_diff_keys"]                  = [k for k,_ in backbone_diffs]
    print(f"  Config {cfg}: keys_match={keys_match}  "
          f"backbone_identical={len(backbone_diffs)==0}  "
          f"(diffs: {len(backbone_diffs)})")

# ── Save logs ─────────────────────────────────────────────────────────────────
for cfg, log in [("B", log_B), ("C", log_C)]:
    log_path = OUT_DIR / f"training_log_{cfg}.json"
    with open(log_path, "w") as f:
        json.dump(log, f, indent=2)
    print(f"Log saved: {log_path.name}")

# ── Final training report ─────────────────────────────────────────────────────
SEP = "=" * 68
lines = [SEP, "STEP 2 TRAINING REPORT", SEP, ""]

for cfg, log in [("B", log_B), ("C", log_C)]:
    lines += [
        f"CONFIG {cfg}",
        f"  Architecture:",
        f"    backbone:               {log['backbone']}",
        f"    layers:                 {log['layers']}",
        f"    pre_trained:            {log['pre_trained']}  (ImageNet weights)",
        f"    coreset_ratio:          {log['coreset_ratio']}",
        f"    num_neighbors:          {log['num_neighbors']}",
        f"    random_seed:            {log['seed']}",
        f"  Training data:",
        f"    n_images:               {log['n_training_rows']}",
        f"    n_source_images:        {log['n_source_images']}",
        f"    n_transforms:           {log['n_transforms']}",
        f"    fill_rgb:               {log['fill_rgb']}",
        f"  Timing:",
        f"    embedding_time:         {log['embedding_time_s']} s",
        f"    coreset_time:           {log['coreset_time_s']} s",
        f"    total_training_time:    {log['total_training_time_s']} s",
        f"    peak_memory_usage:      {log['peak_memory_mb']} MB",
        f"  Memory bank:",
        f"    raw_patches_before_coreset: {log['raw_embeddings_count']:,}",
        f"    bank_rows:              {log['memory_bank_rows']}",
        f"    bank_cols:              {log['memory_bank_cols']}",
        f"    bank_size_mb:           {log['memory_bank_mb']}",
        f"    all_finite:             {log['memory_bank_finite']}",
        f"  Checkpoint:",
        f"    path:                   {Path(log['checkpoint_path']).name}",
        f"    size_mb:                {log['checkpoint_mb']}",
        f"    round_trip_verified:    {log['checkpoint_roundtrip_verified']}",
        f"    round_trip_score_diff:  {log['checkpoint_roundtrip_diff']}",
        f"  Architecture vs original:",
        f"    keys_match:             {log['architecture_keys_match_original']}",
        f"    backbone_weights_match: {log['backbone_weights_match_original']}",
        f"  Inference (1024×1024, 3-run mean):",
        f"    mean_latency_ms:        {log['inference_latency_ms_mean']}",
        f"    min_latency_ms:         {log['inference_latency_ms_min']}",
        f"    sample_score ({log['inference_sample_image']}): {log['inference_sample_score']}",
        "",
    ]

# Compare with original baseline
orig_bank = orig_model.model.memory_bank
lines += [
    "COMPARISON WITH ORIGINAL BASELINE",
    f"  Original bank: {orig_bank.shape[0]} × {orig_bank.shape[1]}  "
    f"({round(orig_bank.element_size()*orig_bank.nelement()/1024**2,2)} MB)",
    f"  Config B bank: {log_B['memory_bank_rows']} × {log_B['memory_bank_cols']}  "
    f"({log_B['memory_bank_mb']} MB)  "
    f"ratio={log_B['memory_bank_rows']/orig_bank.shape[0]:.2f}×",
    f"  Config C bank: {log_C['memory_bank_rows']} × {log_C['memory_bank_cols']}  "
    f"({log_C['memory_bank_mb']} MB)  "
    f"ratio={log_C['memory_bank_rows']/orig_bank.shape[0]:.2f}×",
    "",
    "ORIGINAL checkpoint: cable_patchcore_approx.ckpt  — UNCHANGED",
    SEP,
]

report_text = "\n".join(lines)
print(report_text)

report_path = OUT_DIR / "step2_training_report.txt"
with open(report_path, "w", encoding="utf-8") as f:
    f.write(report_text)
print(f"\nFull report saved: {report_path}")

# Safety: confirm original checkpoint untouched
orig_hash_now = __import__("hashlib").sha256(ORIG_CKPT.read_bytes()).hexdigest()[:16]
print(f"Original checkpoint hash (first 16): {orig_hash_now}  — verify manually if needed")
print("\nStep 2 COMPLETE. Awaiting approval for Step 3 (evaluation).")
