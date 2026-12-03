"""
Smoke test: real inference with cable_patchcore_approx.ckpt.
Run from workspace root: python webapp/backend/tests/smoke_inference.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
from PIL import Image

warnings.filterwarnings("ignore")

CKPT = Path("cable_patchcore_approx.ckpt")
THRESHOLD_P99 = 55.906873


def load_model():
    from anomalib.models import Patchcore  # noqa

    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = Patchcore(
        backbone="wide_resnet50_2",
        layers=["layer2", "layer3"],
        pre_trained=False,
        coreset_sampling_ratio=0.1,
        num_neighbors=9,
    )
    result = model.load_state_dict(ckpt, strict=True)
    assert not result.missing_keys, f"Missing keys: {result.missing_keys}"
    assert not result.unexpected_keys, f"Unexpected keys: {result.unexpected_keys}"
    model.eval()
    return model


def score_image(model, pil_img):
    arr = np.array(pil_img.convert("RGB"), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    processed = model.pre_processor(tensor)
    if isinstance(processed, dict):
        processed = processed["image"]
    with torch.inference_mode():
        out = model.model(processed)
    return float(out.pred_score.detach().cpu().reshape(-1)[0])


def main():
    print("=" * 55)
    print("Cable PatchCore — real inference smoke test")
    print("=" * 55)

    # --- artifact checks ---
    assert CKPT.exists(), f"Checkpoint not found: {CKPT}"
    print(f"Checkpoint : {CKPT}  ({CKPT.stat().st_size / 1024**2:.1f} MB)")

    coreset = Path("cable_coreset_approx.pt")
    if coreset.exists():
        ct = torch.load(coreset, map_location="cpu", weights_only=False)
        print(f"Coreset    : {coreset}  shape={tuple(ct.shape)}")
    else:
        print(f"Coreset    : NOT PRESENT (not required — bank embedded in ckpt)")

    # --- load ---
    print("\nLoading model...")
    model = load_model()
    bank = model.model.memory_bank
    print(f"Memory bank shape : {tuple(bank.shape)}")
    print(f"Memory bank finite: {torch.isfinite(bank).all().item()}")

    # Confirm coreset matches checkpoint bank
    if coreset.exists():
        ct = torch.load(coreset, map_location="cpu", weights_only=False)
        match = torch.allclose(bank.cpu(), ct, atol=1e-5)
        print(f"Coreset == checkpoint bank: {match}")

    # --- inference on synthetic images ---
    print("\n--- Synthetic image inference ---")

    # 1) Uniform grey (cable-like solid colour — likely low score)
    img_grey = Image.new("RGB", (224, 224), (128, 128, 128))
    s_grey = score_image(model, img_grey)
    ok_grey = torch.isfinite(torch.tensor(s_grey)).item()
    verdict_grey = "DEFECT" if s_grey >= THRESHOLD_P99 else "PASS"
    print(f"Uniform grey   score={s_grey:.4f}  finite={ok_grey}  verdict={verdict_grey}")

    # 2) Random noise (should appear anomalous)
    rng = np.random.default_rng(42)
    noise = rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)
    img_noise = Image.fromarray(noise)
    s_noise = score_image(model, img_noise)
    ok_noise = torch.isfinite(torch.tensor(s_noise)).item()
    verdict_noise = "DEFECT" if s_noise >= THRESHOLD_P99 else "PASS"
    print(f"Random noise   score={s_noise:.4f}  finite={ok_noise}  verdict={verdict_noise}")

    # 3) Cable calibration score range sanity check
    # Normal cable calibration scores were ~43–58 (from cable_calibration_scores_approx.csv)
    # Normal score should be in that rough range; noise may be outside
    print(f"\nThreshold (P99 provisional): {THRESHOLD_P99}")
    print(f"Expected normal cable score range: ~43–58")

    # --- assertions ---
    assert ok_grey, "Uniform grey produced non-finite score — inference broken"
    assert ok_noise, "Noise image produced non-finite score — inference broken"

    print("\n[OK] Real inference works. Both images produced finite scores.")
    print("[NOTE] Verdicts on synthetic images do not validate the threshold.")
    return s_grey, s_noise


if __name__ == "__main__":
    main()
