"""
Generate sample viewpoint-simulated images for visual inspection.
Saves a figure grid for each transformation type.
Run from workspace root: python experiments/viewpoint_simulation/generate_samples.py
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
import cv2

ROOT    = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).parent / "sample_figures"
OUT_DIR.mkdir(exist_ok=True)

TRAIN_DIR = ROOT / "cable" / "train" / "good"
# pick 2 normal + 1 defect for the grid
normal_paths = sorted(TRAIN_DIR.glob("*.png"))[:2]
defect_path  = ROOT / "cable_test_150" / "cable" / "test" / "bent_wire" / "000.png"
sample_paths = list(normal_paths) + ([defect_path] if defect_path.exists() else [])

FILL = (128, 128, 128)   # mid-grey fill for exposed borders

def load(p):
    return np.array(Image.open(p).convert("RGB"))

# ── Helpers ───────────────────────────────────────────────────────────────────

def apply_perspective(img_arr, strength):
    """
    Simulate camera tilt by shifting one pair of corners inward.
    strength ∈ [0, 1] — fraction of image dimension to shift.
    Mimics looking at the cable from a slight angle (keystone effect).
    """
    h, w = img_arr.shape[:2]
    d = int(strength * min(h, w))
    # source corners: TL, TR, BR, BL
    src = np.float32([[0,0],[w,0],[w,h],[0,h]])
    # destination: top edge compressed (top-view tilt)
    dst = np.float32([[d,d],[w-d,d],[w,h],[0,h]])
    M   = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(img_arr, M, (w,h),
                              borderMode=cv2.BORDER_CONSTANT,
                              borderValue=FILL)
    return out

def apply_hskew(img_arr, alpha):
    """
    Horizontal shear — simulates camera rotated around vertical axis.
    alpha: shear factor (pixels shift per row).
    """
    h, w = img_arr.shape[:2]
    M = np.float32([[1, alpha, 0],
                    [0, 1,     0]])
    out = cv2.warpAffine(img_arr, M, (w, h),
                         borderMode=cv2.BORDER_CONSTANT,
                         borderValue=FILL)
    return out

def apply_vskew(img_arr, alpha):
    """
    Vertical shear — simulates camera rotated around horizontal axis.
    """
    h, w = img_arr.shape[:2]
    M = np.float32([[1,     0, 0],
                    [alpha, 1, 0]])
    out = cv2.warpAffine(img_arr, M, (w, h),
                         borderMode=cv2.BORDER_CONSTANT,
                         borderValue=FILL)
    return out

def apply_affine(img_arr, tx_frac, ty_frac, scale, angle_deg):
    """
    Combined affine: translate + scale + small in-plane rotation.
    Simulates imprecise camera mounting / slight misalignment.
    """
    h, w = img_arr.shape[:2]
    cx, cy = w / 2, h / 2
    tx = tx_frac * w
    ty = ty_frac * h
    # rotation + scale around centre
    M  = cv2.getRotationMatrix2D((cx, cy), angle_deg, scale)
    # add translation
    M[0, 2] += tx
    M[1, 2] += ty
    out = cv2.warpAffine(img_arr, M, (w, h),
                         borderMode=cv2.BORDER_CONSTANT,
                         borderValue=FILL)
    return out

def apply_scale_translate(img_arr, scale, tx_frac, ty_frac):
    """
    Scale and translate — simulates camera zoom + slight pan.
    """
    h, w = img_arr.shape[:2]
    cx, cy = w / 2, h / 2
    tx = tx_frac * w
    ty = ty_frac * h
    M  = cv2.getRotationMatrix2D((cx, cy), 0, scale)
    M[0, 2] += tx
    M[1, 2] += ty
    out = cv2.warpAffine(img_arr, M, (w, h),
                         borderMode=cv2.BORDER_CONSTANT,
                         borderValue=FILL)
    return out

# ── Transformation conditions ─────────────────────────────────────────────────

TRANSFORMS = {
    "perspective": {
        "fn":     apply_perspective,
        "params": [
            {"strength": 0.03,  "label": "subtle\n(strength=0.03)"},
            {"strength": 0.07,  "label": "moderate\n(strength=0.07)"},
            {"strength": 0.12,  "label": "strong\n(strength=0.12)"},
            {"strength": 0.18,  "label": "extreme\n(strength=0.18)"},
        ],
    },
    "hskew": {
        "fn":     apply_hskew,
        "params": [
            {"alpha": 0.03,  "label": "alpha=0.03"},
            {"alpha": 0.07,  "label": "alpha=0.07"},
            {"alpha": 0.12,  "label": "alpha=0.12"},
            {"alpha": 0.20,  "label": "alpha=0.20"},
        ],
    },
    "vskew": {
        "fn":     apply_vskew,
        "params": [
            {"alpha": 0.03,  "label": "alpha=0.03"},
            {"alpha": 0.07,  "label": "alpha=0.07"},
            {"alpha": 0.12,  "label": "alpha=0.12"},
            {"alpha": 0.20,  "label": "alpha=0.20"},
        ],
    },
    "affine": {
        "fn":     apply_affine,
        "params": [
            {"tx_frac":0.02, "ty_frac":0.01, "scale":1.00, "angle_deg":1,  "label": "tx2%,ty1%\n1°"},
            {"tx_frac":0.04, "ty_frac":0.02, "scale":1.02, "angle_deg":3,  "label": "tx4%,ty2%\n3°,s=1.02"},
            {"tx_frac":0.06, "ty_frac":0.03, "scale":1.05, "angle_deg":5,  "label": "tx6%,ty3%\n5°,s=1.05"},
            {"tx_frac":0.08, "ty_frac":0.04, "scale":0.95, "angle_deg":7,  "label": "tx8%,ty4%\n7°,s=0.95"},
        ],
    },
    "scale_translate": {
        "fn":     apply_scale_translate,
        "params": [
            {"scale":1.05, "tx_frac":0.02, "ty_frac":0.01, "label": "zoom+5%\ntx2%,ty1%"},
            {"scale":1.10, "tx_frac":0.03, "ty_frac":0.02, "label": "zoom+10%\ntx3%,ty2%"},
            {"scale":0.95, "tx_frac":0.03, "ty_frac":0.02, "label": "zoom-5%\ntx3%,ty2%"},
            {"scale":0.90, "tx_frac":0.05, "ty_frac":0.03, "label": "zoom-10%\ntx5%,ty3%"},
        ],
    },
}

# ── Generate figures ──────────────────────────────────────────────────────────

for tname, tdef in TRANSFORMS.items():
    fn     = tdef["fn"]
    params = tdef["params"]
    n_imgs = len(sample_paths)
    n_vars = len(params)

    fig, axes = plt.subplots(n_imgs, n_vars + 1,
                             figsize=((n_vars + 1) * 2.8, n_imgs * 3.0))
    # ensure 2-D axes array
    if n_imgs == 1:
        axes = axes[np.newaxis, :]
    if n_vars + 1 == 1:
        axes = axes[:, np.newaxis]

    for row, sp in enumerate(sample_paths):
        arr = load(sp)
        label_type = "normal" if "train" in str(sp) else "defect"
        # original
        axes[row, 0].imshow(arr)
        axes[row, 0].set_title(f"Original\n({label_type})", fontsize=7)
        axes[row, 0].axis("off")
        # variants
        for col, p in enumerate(params):
            kw  = {k: v for k, v in p.items() if k != "label"}
            out = fn(arr, **kw)
            axes[row, col + 1].imshow(out)
            axes[row, col + 1].set_title(p["label"], fontsize=7)
            axes[row, col + 1].axis("off")

    fig.suptitle(f"Viewpoint simulation: {tname.replace('_',' ').title()}",
                 fontsize=11, fontweight="bold")
    plt.tight_layout()
    out_path = OUT_DIR / f"samples_{tname}.png"
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")

print("\nAll sample figures saved.")
