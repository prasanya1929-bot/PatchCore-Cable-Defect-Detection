"""
Smoke test: real MVTec AD cable images.
=======================================
Run from workspace root:
    python webapp/backend/tests/smoke_real_images.py --cable-dir /path/to/mvtec/cable

Expects the standard MVTec AD cable directory layout:
    cable/
        test/
            good/          ← normal images
            bent_wire/     ← defective
            cable_swap/    ← defective
            combined/      ← defective
            cut_inner_insulation/
            cut_outer_insulation/
            missing_cable/
            missing_wire/
            poke_insulation/
        train/
            good/

If the directory is not provided or does not exist this script reports
exactly that and exits without fabricating results.

This is a SMOKE TEST on a small sample (≥3 normal, ≥3 defective).
It is NOT a full evaluation and does NOT establish production readiness.
Threshold 55.906873 is PROVISIONAL.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
from PIL import Image

warnings.filterwarnings("ignore")

THRESHOLD_P99: float = 55.906873
THRESHOLD_LABEL: str = "provisional_p99_approx"
EXPECTED_BANK_SHAPE: tuple = (4582, 1536)

# Resolve checkpoint relative to this file's location
_HERE = Path(__file__).parent
CKPT_DEFAULT = _HERE.parent.parent / "models" / "cable_patchcore_approx.ckpt"


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(ckpt_path: Path):
    from anomalib.models import Patchcore  # noqa

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = Patchcore(
        backbone="wide_resnet50_2",
        layers=["layer2", "layer3"],
        pre_trained=False,
        coreset_sampling_ratio=0.1,
        num_neighbors=9,
    )
    result = model.load_state_dict(ckpt, strict=True)
    assert not result.missing_keys, f"Missing keys: {result.missing_keys}"
    assert not result.unexpected_keys, f"Unexpected: {result.unexpected_keys}"
    model.eval()
    bank = model.model.memory_bank
    assert tuple(bank.shape) == EXPECTED_BANK_SHAPE, (
        f"Bank shape {tuple(bank.shape)} != expected {EXPECTED_BANK_SHAPE}"
    )
    assert torch.isfinite(bank).all().item(), "Memory bank has non-finite values"
    return model


# ---------------------------------------------------------------------------
# Preprocessing — mirrors notebook cells 44/46/48/52/68/73 exactly
# ---------------------------------------------------------------------------

def score_image(model, pil_img: Image.Image) -> float:
    """
    Exact notebook pipeline (Untitled1.ipynb cells 44/46):
      raw float pixels [0,1] fed directly to inner PatchcoreModel.
      NO pre_processor — no ImageNet normalization, no resize.
    """
    arr = np.array(pil_img.convert("RGB"), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)  # (1,C,H,W)
    with torch.inference_mode():
        out = model.model(tensor)   # inner model directly, no pre_processor
    score = float(out.pred_score.detach().cpu().reshape(-1)[0])
    assert torch.isfinite(torch.tensor(score)).item(), (
        f"Non-finite score: {score}"
    )
    return score



# ---------------------------------------------------------------------------
# Image discovery
# ---------------------------------------------------------------------------

def collect_images(cable_dir: Path, label: str, n: int) -> list[tuple[Path, str]]:
    """
    label = 'normal' or defect subfolder name.
    Returns up to n (path, label) pairs.
    """
    if label == "normal":
        folder = cable_dir / "test" / "good"
    else:
        folder = cable_dir / "test" / label

    if not folder.exists():
        return []

    images = sorted(
        p for p in folder.iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
    )
    return [(p, label) for p in images[:n]]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(cable_dir: Path, ckpt_path: Path, n_each: int = 3) -> int:
    """Returns exit code: 0=all assertions passed, 1=errors or missing images."""

    print("=" * 60)
    print("Cable PatchCore — real-image smoke test")
    print(f"Threshold : {THRESHOLD_P99}  ({THRESHOLD_LABEL})")
    print("NOTE: SMOKE TEST ONLY — not a full evaluation.")
    print("=" * 60)

    # --- check checkpoint ---
    if not ckpt_path.exists():
        print(f"\n[ERROR] Checkpoint not found: {ckpt_path}")
        return 1
    print(f"\nCheckpoint : {ckpt_path.name}  "
          f"({ckpt_path.stat().st_size / 1024**2:.1f} MB)")

    # --- check cable directory ---
    if not cable_dir.exists():
        print(f"\n[MISSING] Cable directory not found: {cable_dir}")
        print("\nTo run this test, provide the MVTec AD cable directory:")
        print("  cable/")
        print("    test/")
        print("      good/          ← ≥3 normal PNG images")
        print("      bent_wire/     ← ≥1 defective PNG image")
        print("      cable_swap/    ← ≥1 defective PNG image")
        print("      missing_cable/ ← ≥1 defective PNG image")
        print("\nMinimum files needed:")
        print("  cable/test/good/001.png  (and 2 more)")
        print("  cable/test/bent_wire/001.png")
        print("  cable/test/cable_swap/001.png")
        print("  cable/test/missing_cable/001.png")
        return 1

    # --- collect images ---
    defect_types = [
        "bent_wire", "cable_swap", "combined",
        "cut_inner_insulation", "cut_outer_insulation",
        "missing_cable", "missing_wire", "poke_insulation",
    ]

    normal_images = collect_images(cable_dir, "normal", n_each)
    defect_images: list[tuple[Path, str]] = []
    for dt in defect_types:
        defect_images.extend(collect_images(cable_dir, dt, 1))
        if len(defect_images) >= n_each:
            break

    defect_images = defect_images[:n_each]

    if len(normal_images) < n_each:
        print(f"\n[MISSING] Only {len(normal_images)} normal images found "
              f"(need ≥{n_each}) in {cable_dir / 'test' / 'good'}")
        return 1

    if len(defect_images) < n_each:
        print(f"\n[MISSING] Only {len(defect_images)} defective images found "
              f"(need ≥{n_each} across defect subfolders)")
        return 1

    # --- load model ---
    print("\nLoading model...")
    try:
        model = load_model(ckpt_path)
    except Exception as e:
        print(f"\n[ERROR] Model load failed: {e}")
        return 1
    print(f"Memory bank : {tuple(model.model.memory_bank.shape)}  finite=True")

    # --- run inference ---
    rows: list[dict] = []
    errors: list[str] = []

    all_images = normal_images + defect_images
    print(f"\n{'Image':<35} {'True label':<22} {'Score':>8}  {'Decision':>7}  Correct?")
    print("-" * 82)

    for path, label in all_images:
        true_class = "normal" if label == "normal" else "defect"
        try:
            img = Image.open(path)
            score = score_image(model, img)
            decision = "DEFECT" if score >= THRESHOLD_P99 else "PASS"
            expected = "DEFECT" if true_class == "defect" else "PASS"
            correct = decision == expected
            rows.append({
                "path": str(path),
                "true_label": true_class,
                "defect_type": label,
                "score": score,
                "decision": decision,
                "correct": correct,
            })
            marker = "✓" if correct else "✗"
            print(f"{path.name:<35} {label:<22} {score:>8.4f}  {decision:>7}  {marker}")
        except Exception as e:
            errors.append(f"{path.name}: {e}")
            print(f"{path.name:<35} {'ERROR':<22} {'':>8}  {'':>7}  ! {e}")

    # --- summary ---
    n_total   = len(rows)
    n_normal  = sum(1 for r in rows if r["true_label"] == "normal")
    n_defect  = sum(1 for r in rows if r["true_label"] == "defect")
    tp = sum(1 for r in rows if r["true_label"] == "defect" and r["decision"] == "DEFECT")
    fn = sum(1 for r in rows if r["true_label"] == "defect" and r["decision"] == "PASS")
    tn = sum(1 for r in rows if r["true_label"] == "normal" and r["decision"] == "PASS")
    fp = sum(1 for r in rows if r["true_label"] == "normal" and r["decision"] == "DEFECT")

    print()
    print(f"{'Normal images scored':<35} {n_normal}")
    print(f"{'Defective images scored':<35} {n_defect}")
    print(f"{'True positives (defect caught)':<35} {tp}")
    print(f"{'False negatives (defect missed)':<35} {fn}")
    print(f"{'True negatives (normal correct)':<35} {tn}")
    print(f"{'False positives (normal flagged)':<35} {fp}")
    print(f"{'Inference errors':<35} {len(errors)}")

    if errors:
        print("\nErrors:")
        for e in errors:
            print(f"  {e}")

    print()
    print("IMPORTANT: These results are from a smoke test on a small sample.")
    print("Threshold is PROVISIONAL — approximate calibration, 45 normal images.")
    print("This does NOT establish production readiness or validated performance.")

    return 0 if len(errors) == 0 else 1


def main():
    parser = argparse.ArgumentParser(
        description="Real-image smoke test for cable PatchCore inference."
    )
    parser.add_argument(
        "--cable-dir",
        type=Path,
        default=None,
        help="Path to MVTec AD cable/ directory",
    )
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=CKPT_DEFAULT,
        help=f"Path to checkpoint (default: {CKPT_DEFAULT})",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=3,
        help="Minimum images per class to score (default: 3)",
    )
    args = parser.parse_args()

    if args.cable_dir is None:
        # Try common locations in the workspace
        candidates = [
            Path("cable"),
            Path("mvtec_data/cable"),
            Path("data/cable"),
            Path("dataset/cable"),
        ]
        for c in candidates:
            if c.exists():
                args.cable_dir = c
                break

    if args.cable_dir is None:
        print("[MISSING] No MVTec AD cable directory found in workspace.")
        print("\nReal cable test images are NOT present.")
        print("Inference on real images cannot be performed without them.")
        print("\nSmallest file set needed to run this test:")
        print("  cable/test/good/001.png  (+ 2 more good images)")
        print("  cable/test/bent_wire/001.png")
        print("  cable/test/cable_swap/001.png")
        print("  cable/test/missing_cable/001.png")
        print("\nThen run:")
        print("  python webapp/backend/tests/smoke_real_images.py --cable-dir cable/")
        sys.exit(0)   # not an error — just missing data

    sys.exit(run(args.cable_dir, args.ckpt, args.n))


if __name__ == "__main__":
    main()
