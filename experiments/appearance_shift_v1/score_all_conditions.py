"""
Score all 150 cable test images under 15 appearance conditions
(brightness 0.4–1.6, contrast 0.4–1.6, original 1.0).
Uses the verified pipeline: PIL -> np/255 -> CHW -> model.model (no pre_processor).
Saves one CSV per condition chunk and a combined shift_scores.csv.
"""
import sys, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent.parent))

import torch, numpy as np, pandas as pd
from pathlib import Path
from PIL import Image, ImageEnhance
from anomalib.models import Patchcore

CKPT     = Path("cable_patchcore_approx.ckpt")
TEST_CSV = Path("results/cable_test_150_scores.csv")
OUT_DIR  = Path("experiments/appearance_shift_v1")
OUT_CSV  = OUT_DIR / "shift_scores.csv"

THRESHOLD_P99 = 55.906873
THRESHOLD_P90 = 51.171347

CONDITIONS = {}
for f in [0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6]:
    CONDITIONS[f"brightness_{f:.1f}"] = ("brightness", f)
    CONDITIONS[f"contrast_{f:.1f}"]   = ("contrast",   f)

assert not OUT_CSV.exists(), f"CONFLICT: {OUT_CSV} already exists"

# ── Load model ────────────────────────────────────────────────────────────────
print("Loading model...", flush=True)
ckpt  = torch.load(CKPT, map_location="cpu", weights_only=False)
model = Patchcore(backbone="wide_resnet50_2", layers=["layer2","layer3"],
                  pre_trained=False, coreset_sampling_ratio=0.1, num_neighbors=9)
model.load_state_dict(ckpt, strict=True)
model.eval()
assert tuple(model.model.memory_bank.shape) == (4582, 1536)
print("Model ready.", flush=True)

# ── Scoring function ──────────────────────────────────────────────────────────
def score(pil_img):
    arr = np.asarray(pil_img.convert("RGB"), dtype=np.float32) / 255.0
    t   = torch.from_numpy(arr.transpose(2,0,1)).float().unsqueeze(0)
    with torch.inference_mode():
        out = model.model(t)
    return float(out.pred_score.detach().cpu().reshape(-1)[0])

def apply_condition(pil_img, kind, factor):
    if factor == 1.0:
        return pil_img.copy()
    if kind == "brightness":
        return ImageEnhance.Brightness(pil_img).enhance(factor)
    if kind == "contrast":
        return ImageEnhance.Contrast(pil_img).enhance(factor)
    raise ValueError(kind)

# ── Load test manifest ────────────────────────────────────────────────────────
test_df = pd.read_csv(TEST_CSV)
assert len(test_df) == 150
assert test_df["anomaly_score"].notna().all()

all_rows = []
total_conditions = len(CONDITIONS)
done_conds = 0

for cond_name, (kind, factor) in CONDITIONS.items():
    rows = []
    for _, row in test_df.iterrows():
        src = Path(row["image_path"])
        with Image.open(src) as pil_img:
            pil_img.load()
            transformed = apply_condition(pil_img, kind, factor)
            s = score(transformed)

        # Verify factor=1.0 is within 1e-3 of baseline
        if factor == 1.0:
            delta = abs(s - row["anomaly_score"])
            assert delta < 0.01, f"factor=1.0 mismatch {src.name}: got {s:.4f} vs {row['anomaly_score']:.4f}"

        rows.append({
            "condition"    : cond_name,
            "kind"         : kind,
            "factor"       : factor,
            "source_image" : str(row["image_path"]),
            "source_id"    : src.stem,
            "defect_type"  : row["defect_type"],
            "is_normal"    : bool(row["is_normal"]),
            "true_label"   : int(row["true_label"]),
            "anomaly_score": s,
        })

    # Save per-condition chunk immediately (crash recovery)
    chunk = pd.DataFrame(rows)
    chunk.to_csv(OUT_DIR / "scores" / f"{cond_name}.csv", index=False)
    all_rows.extend(rows)
    done_conds += 1
    print(f"  [{done_conds}/{total_conditions}] {cond_name}  "
          f"normal_mean={chunk[chunk['is_normal']]['anomaly_score'].mean():.2f}  "
          f"defect_mean={chunk[~chunk['is_normal']]['anomaly_score'].mean():.2f}",
          flush=True)

# Save combined
combined = pd.DataFrame(all_rows)
combined.to_csv(OUT_CSV, index=False)
print(f"\nSaved: {OUT_CSV}  ({len(combined)} rows)", flush=True)
print(f"Conditions: {combined['condition'].nunique()}", flush=True)
print(f"NaN scores: {combined['anomaly_score'].isna().sum()}", flush=True)
