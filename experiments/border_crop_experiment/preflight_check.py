"""Pre-flight check: verify all data sources for the border-crop experiment."""
import pandas as pd, numpy as np
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]

# 1. Rotation test scores
rot = pd.read_csv(ROOT / "results" / "cable_rotation_scores.csv")
print("=== Rotation scores CSV ===")
print("Columns:", list(rot.columns))
print("Angles:", sorted(rot["angle_deg"].unique().tolist()))
print("Per angle (count / defect_count):")
print(rot.groupby("angle_deg")["true_label"].agg(["count","sum"]).to_string())

# 2. Saved rotated images still on disk?
print("\n=== Saved rotated image availability ===")
for ang in sorted(rot["angle_deg"].unique()):
    sub = rot[rot["angle_deg"] == ang]
    sample = sub.head(1).iloc[0]
    sp = Path(sample["saved_path"])
    local_sp = ROOT / sp.relative_to(sp.anchor) if sp.is_absolute() else ROOT / sp
    # try both absolute and relative
    exists_abs = sp.exists()
    exists_local = local_sp.exists()
    # also try treating saved_path as relative to ROOT
    rot_dataset = ROOT / "rotation_dataset" / "cable"
    example_cond = rot[rot["angle_deg"] == ang].iloc[0]["condition"]
    example_def  = rot[rot["angle_deg"] == ang].iloc[0]["defect_type"]
    example_name = Path(rot[rot["angle_deg"] == ang].iloc[0]["source_image"]).name
    rotated_path = rot_dataset / example_cond / example_def / example_name
    print(f"  angle={ang:+4d}  saved_path_abs={exists_abs}  "
          f"rotation_dataset_path={rotated_path.exists()}")

# 3. Source test images
print("\n=== Source test image availability (cable_test_150) ===")
test_150_base = ROOT / "cable_test_150" / "cable" / "test"
for defect_dir in sorted(test_150_base.iterdir()):
    imgs = list(defect_dir.glob("*.png"))
    print(f"  {defect_dir.name:<30} {len(imgs)} images")

# 4. Calibration images
print("\n=== Calibration images ===")
cal_df = pd.read_csv(ROOT / "results" / "cable_calibration_scores_approx.csv")
cal_names = set(Path(r).name for r in cal_df["image_path"])
cal_local = [ROOT / "cable" / "train" / "good" / n for n in sorted(cal_names)]
cal_exists = sum(p.exists() for p in cal_local)
print(f"  Calibration images available: {cal_exists}/45")

# 5. Image dimensions
sample_img = test_150_base / "good" / "000.png"
if sample_img.exists():
    with Image.open(sample_img) as im:
        print(f"\n=== Test image dimensions: {im.size} mode={im.mode} ===")

# 6. What the exact valid crop geometry should be for each angle
print("\n=== Exact valid crop geometry per rotation angle ===")
print("Using: largest axis-aligned rectangle inscribed in rotated 1024x1024 square")
print(f"{'angle':>7} {'crop_w':>8} {'crop_h':>8} {'border_pct':>12} {'scale_factor':>13}")

def valid_crop_dimensions(W, H, angle_deg):
    """
    Largest axis-aligned rectangle that fits inside the rotated W×H rectangle.
    Uses the exact formula for the inscribed rectangle of a rotated rectangle.
    Reference: Heckbert 1994, also known as the 'largest rectangle in rotated rectangle' problem.
    For W==H (square): w = h = side / (|sin(a)| + |cos(a)|)
    For W!=H: parametric solution.
    """
    a = abs(angle_deg) * np.pi / 180.0
    if a == 0:
        return W, H
    
    # For a square (W==H==side):
    if W == H:
        side = W
        # Inscribed rectangle when square rotated by angle a:
        # max square: side / (sin(a) + cos(a))
        crop_side = side / (np.sin(a) + np.cos(a))
        return int(np.floor(crop_side)), int(np.floor(crop_side))
    
    # General case: largest axis-aligned rect inscribed in rotated W×H
    # Long formula — use iterative approach for correctness
    # Width of inscribed rectangle:  w = (W*cos(a) - H*sin(a)) ... only if angle < atan(H/W)
    # This is the standard formula:
    if 2*a <= np.pi/2:
        if W/H >= np.sin(a)/np.cos(a):
            # width-constrained
            w = (W * np.cos(a) - H * np.sin(a))
            h = H / np.cos(a) - W * np.sin(a) / np.cos(a)**2 * np.sin(a)
        else:
            w = W / np.cos(a) - H * np.sin(a) / np.cos(a)**2 * np.sin(a)
            h = H * np.cos(a) - W * np.sin(a)
        return int(np.floor(max(w, 1))), int(np.floor(max(h, 1)))
    
    # Fallback for large angles
    return int(np.floor(W * np.cos(a))), int(np.floor(H * np.cos(a)))

W = H = 1024
for ang in [0, 5, 10, 15, 20, 30]:
    cw, ch = valid_crop_dimensions(W, H, ang)
    border_pct = 1 - (cw * ch) / (W * H)
    scale = cw / W
    print(f"  {ang:+6d}°  {cw:>8d}  {ch:>8d}  {border_pct*100:>11.1f}%  {scale:>12.4f}")
