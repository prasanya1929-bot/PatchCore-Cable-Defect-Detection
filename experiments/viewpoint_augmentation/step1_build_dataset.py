"""
STEP 1 — Build Augmented Training Dataset
==========================================
Strategy:
  Config B (1,253 images): images saved to disk as PNG for inspection + training.
  Config C (3,043 images): manifest CSV saved with all metadata; images are
    generated on-the-fly during training (avoids saving ~3 GB of PNG files).
    A sample of 50 images per transform is saved to disk for verification.

Safety guarantees:
  - 45 calibration images never enter training.
  - 150 test images (by content hash) never enter training.
  - Every image row has source_split='train_only'.
  - Conflict check: script aborts if output directories already exist.

Run from workspace root:
    python experiments/viewpoint_augmentation/step1_build_dataset.py
"""

import csv, hashlib, json, time, warnings
warnings.filterwarnings("ignore")
import cv2, numpy as np, pandas as pd
from pathlib import Path
from PIL import Image as PILImage

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT      = Path(__file__).resolve().parents[2]
OUT_BASE  = Path(__file__).parent / "augmented_dataset"
TRAIN_DIR = ROOT / "cable" / "train" / "good"
CAL_CSV   = ROOT / "results" / "cable_calibration_scores_approx.csv"
FILL      = (128, 128, 128)

# ── Load exclusion sets ───────────────────────────────────────────────────────
cal_df    = pd.read_csv(CAL_CSV)
CAL_NAMES = set(Path(r).name for r in cal_df["image_path"])

# Test images: use content hashes (filenames overlap with train by MVTec convention)
TEST_GOOD_DIR    = ROOT / "cable_test_150" / "cable" / "test" / "good"
TEST_DEFECT_BASE = ROOT / "cable_test_150" / "cable" / "test"
print("Building test-image hash index...", flush=True)
_test_hashes = set()
for _p in TEST_GOOD_DIR.glob("*.png"):
    _test_hashes.add(hashlib.sha256(_p.read_bytes()).hexdigest())
for _d in TEST_DEFECT_BASE.iterdir():
    if _d.name == "good": continue
    for _p in _d.glob("*.png"):
        _test_hashes.add(hashlib.sha256(_p.read_bytes()).hexdigest())
print(f"  {len(_test_hashes)} test image hashes indexed.", flush=True)

# 179 training-only images
all_train    = sorted(TRAIN_DIR.glob("*.png"))
SOURCE_PATHS = [p for p in all_train if p.name not in CAL_NAMES]
assert len(SOURCE_PATHS) == 179
SOURCE_NAMES = {p.name for p in SOURCE_PATHS}
assert len(CAL_NAMES & SOURCE_NAMES) == 0

# ── Conflict check ────────────────────────────────────────────────────────────
for subdir in ["config_B/train", "config_C/samples"]:
    p = OUT_BASE / subdir
    assert not p.exists(), f"CONFLICT: {p} exists. Delete it first."
OUT_BASE.mkdir(parents=True, exist_ok=True)

# ── Transformation functions ──────────────────────────────────────────────────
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
    return np.array(pil.rotate(angle_deg,resample=PILImage.BILINEAR,
                                expand=False, fillcolor=FILL))

def identity(arr): return arr.copy()

def border_pct(arr, fill=FILL, tol=5):
    diff=np.abs(arr.astype(int)-np.array(fill)[None,None,:])
    return float((diff.max(axis=2)<=tol).sum()/(arr.shape[0]*arr.shape[1]))*100

# ── Schedules ─────────────────────────────────────────────────────────────────
ORIG = ("orig","original",identity,{},"No transform")
CONFIG_B_AUGS=[
    ("B_persp_003","perspective_s003",   apply_perspective, {"strength":0.03},"Perspective s=0.03"),
    ("B_hskew_003","hskew_a003",          apply_hskew,      {"alpha":0.03},   "H-shear a=0.03"),
    ("B_vskew_003","vskew_a003",          apply_vskew,      {"alpha":0.03},   "V-shear a=0.03"),
    ("B_affine_1", "affine_tx2ty1_1deg",  apply_affine,     {"tx_f":0.02,"ty_f":0.01,"sc":1.00,"ang":1},"Affine level 1"),
    ("B_scale_105","scale_s105_tx2ty1",   apply_scale_translate,{"sc":1.05,"tx_f":0.02,"ty_f":0.01},"Scale 1.05"),
    ("B_rot_5",    "rotation_5deg",       apply_rotation,   {"angle_deg":5},  "Rotation 5°"),
]
CONFIG_C_AUGS=[
    ("C_persp_003","perspective_s003",   apply_perspective, {"strength":0.03},"Perspective s=0.03"),
    ("C_persp_005","perspective_s005",   apply_perspective, {"strength":0.05},"Perspective s=0.05"),
    ("C_hskew_003","hskew_a003",          apply_hskew,      {"alpha":0.03},   "H-shear a=0.03"),
    ("C_hskew_005","hskew_a005",          apply_hskew,      {"alpha":0.05},   "H-shear a=0.05"),
    ("C_hskew_008","hskew_a008",          apply_hskew,      {"alpha":0.08},   "H-shear a=0.08"),
    ("C_hskew_012","hskew_a012",          apply_hskew,      {"alpha":0.12},   "H-shear a=0.12"),
    ("C_vskew_003","vskew_a003",          apply_vskew,      {"alpha":0.03},   "V-shear a=0.03"),
    ("C_vskew_005","vskew_a005",          apply_vskew,      {"alpha":0.05},   "V-shear a=0.05"),
    ("C_vskew_008","vskew_a008",          apply_vskew,      {"alpha":0.08},   "V-shear a=0.08"),
    ("C_aff_1",    "affine_tx2ty1_1d",    apply_affine,     {"tx_f":0.02,"ty_f":0.01,"sc":1.00,"ang":1},"Affine L1"),
    ("C_aff_2",    "affine_tx4ty2_3d",    apply_affine,     {"tx_f":0.04,"ty_f":0.02,"sc":1.02,"ang":3},"Affine L2"),
    ("C_aff_3",    "affine_tx6ty3_5d",    apply_affine,     {"tx_f":0.06,"ty_f":0.03,"sc":1.05,"ang":5},"Affine L3"),
    ("C_scale_105","scale_s105_tx2ty1",   apply_scale_translate,{"sc":1.05,"tx_f":0.02,"ty_f":0.01},"Scale 1.05"),
    ("C_scale_110","scale_s110_tx3ty2",   apply_scale_translate,{"sc":1.10,"tx_f":0.03,"ty_f":0.02},"Scale 1.10"),
    ("C_rot_5",    "rotation_5deg",       apply_rotation,   {"angle_deg":5},  "Rotation 5°"),
    ("C_rot_10",   "rotation_10deg",      apply_rotation,   {"angle_deg":10}, "Rotation 10°"),
]
SCHEDULES = {"B":[ORIG]+CONFIG_B_AUGS, "C":[ORIG]+CONFIG_C_AUGS}
EXPECTED  = {"B":179*len(SCHEDULES["B"]), "C":179*len(SCHEDULES["C"])}
print(f"Config B: {len(SCHEDULES['B'])} versions × 179 = {EXPECTED['B']} images")
print(f"Config C: {len(SCHEDULES['C'])} versions × 179 = {EXPECTED['C']} images (manifest only)")

# ── Build Config B — save all images to disk ──────────────────────────────────
print("\n--- Building Config B (saving all images) ---", flush=True)
b_dir = OUT_BASE / "config_B" / "train"
b_dir.mkdir(parents=True)
rows_B = []
t0 = time.perf_counter()
done = 0
for src in SOURCE_PATHS:
    src_hash = hashlib.sha256(src.read_bytes()).hexdigest()
    assert src_hash not in _test_hashes, f"SAFETY: {src.name} matches test content"
    arr = np.array(PILImage.open(src).convert("RGB"))
    for t_id,t_name,fn,kw,desc in SCHEDULES["B"]:
        out = fn(arr, **kw)
        fname = f"{src.stem}__{t_id}.png"
        PILImage.fromarray(out).save(b_dir/fname, format="PNG")
        rows_B.append({"source_image_id":src.name,"source_hash":src_hash[:16],
                        "source_split":"train_only","config":"B",
                        "transform_id":t_id,"transform_name":t_name,
                        "transform_kwargs":json.dumps(kw),"description":desc,
                        "border_pct":round(border_pct(out),3),"fill_rgb":"128,128,128",
                        "output_filename":fname,"saved_to_disk":True,
                        "image_width":out.shape[1],"image_height":out.shape[0]})
        done += 1
        if done % 200 == 0:
            print(f"  B: {done}/{EXPECTED['B']}  {time.perf_counter()-t0:.0f}s", flush=True)

t_B = time.perf_counter()-t0
mf_B = pd.DataFrame(rows_B)
mf_B.to_csv(OUT_BASE/"manifest_B.csv", index=False)
print(f"Config B done: {len(mf_B)} rows  {t_B:.1f}s", flush=True)

# ── Build Config C — manifest only + 50-image samples per transform ──────────
print("\n--- Building Config C (manifest + samples) ---", flush=True)
sample_dir = OUT_BASE / "config_C" / "samples"
sample_dir.mkdir(parents=True)
SAMPLE_N = 3   # save first 3 source images per transform for visual verification
rows_C = []
t0 = time.perf_counter()
done = 0
for src in SOURCE_PATHS:
    src_hash = hashlib.sha256(src.read_bytes()).hexdigest()
    assert src_hash not in _test_hashes
    arr = np.array(PILImage.open(src).convert("RGB"))
    for t_id,t_name,fn,kw,desc in SCHEDULES["C"]:
        out      = fn(arr, **kw)
        bp       = round(border_pct(out), 3)
        save_sample = (SOURCE_PATHS.index(src) < SAMPLE_N)
        fname    = f"{src.stem}__{t_id}.png"
        if save_sample:
            PILImage.fromarray(out).save(sample_dir/fname, format="PNG")
        rows_C.append({"source_image_id":src.name,"source_hash":src_hash[:16],
                        "source_split":"train_only","config":"C",
                        "transform_id":t_id,"transform_name":t_name,
                        "transform_kwargs":json.dumps(kw),"description":desc,
                        "border_pct":bp,"fill_rgb":"128,128,128",
                        "output_filename":fname,
                        "saved_to_disk":save_sample,
                        "image_width":out.shape[1],"image_height":out.shape[0]})
        done += 1
        if done % 500 == 0:
            print(f"  C: {done}/{EXPECTED['C']}  {time.perf_counter()-t0:.0f}s", flush=True)

t_C = time.perf_counter()-t0
mf_C = pd.DataFrame(rows_C)
mf_C.to_csv(OUT_BASE/"manifest_C.csv", index=False)
print(f"Config C done: {len(mf_C)} rows  {t_C:.1f}s", flush=True)

# ── Verification ──────────────────────────────────────────────────────────────
print("\n--- Running verification checks ---", flush=True)
rep = []; all_pass = True
SEP=("="*68); sep2=("-"*68)

def chk(label, cond, detail=""):
    global all_pass
    s = "PASS" if cond else "FAIL"
    if not cond: all_pass = False
    msg = f"  [{s}] {label}" + (f"  — {detail}" if detail else "")
    print(msg); rep.append(msg)

rep.append(SEP); rep.append("STEP 1 VERIFICATION REPORT"); rep.append(SEP)

rep.append("\nSECTION A — Row counts")
chk("Config B row count", len(mf_B)==EXPECTED["B"], f"{len(mf_B)}=={EXPECTED['B']}")
chk("Config C row count", len(mf_C)==EXPECTED["C"], f"{len(mf_C)}=={EXPECTED['C']}")

rep.append("\nSECTION B — Source image coverage (179 unique sources)")
for cfg,mf in [("B",mf_B),("C",mf_C)]:
    chk(f"Config {cfg} distinct sources", mf["source_image_id"].nunique()==179,
        str(mf["source_image_id"].nunique()))

rep.append("\nSECTION C — Leakage: no calibration source IDs")
for cfg,mf in [("B",mf_B),("C",mf_C)]:
    bad = set(mf["source_image_id"].unique()) & CAL_NAMES
    chk(f"Config {cfg} 0 cal images", len(bad)==0, str(bad if bad else "none"))

rep.append("\nSECTION D — Leakage: source_split='train_only' for all rows")
for cfg,mf in [("B",mf_B),("C",mf_C)]:
    bad = mf[mf["source_split"]!="train_only"]
    chk(f"Config {cfg} all rows train_only", len(bad)==0, f"{len(bad)} bad")

rep.append("\nSECTION E — Leakage: no test image content in source hashes")
for cfg,mf in [("B",mf_B),("C",mf_C)]:
    test_hit = mf[mf["source_hash"].apply(
        lambda h16: any(th.startswith(h16) for th in _test_hashes))]
    chk(f"Config {cfg} 0 test hashes", len(test_hit)==0, f"{len(test_hit)} hits")

rep.append("\nSECTION F — Unique (source, transform) pairs")
for cfg,mf in [("B",mf_B),("C",mf_C)]:
    dups=(mf.groupby(["source_image_id","transform_id"]).size()>1).sum()
    chk(f"Config {cfg} no duplicates", dups==0, f"{dups} dups")

rep.append("\nSECTION G — All transform IDs present")
for cfg,mf,sch in [("B",mf_B,SCHEDULES["B"]),("C",mf_C,SCHEDULES["C"])]:
    expected_ids={s[0] for s in sch}; found_ids=set(mf["transform_id"].unique())
    miss=expected_ids-found_ids
    chk(f"Config {cfg} all {len(expected_ids)} transforms", len(miss)==0, str(miss or "none"))

rep.append("\nSECTION H — Config B: images saved to disk")
disk_B = len(list(b_dir.glob("*.png")))
chk("Config B PNG count on disk", disk_B==EXPECTED["B"], f"{disk_B}=={EXPECTED['B']}")

rep.append("\nSECTION I — Image dimensions")
for cfg,mf in [("B",mf_B),("C",mf_C)]:
    all1024 = (set(mf["image_width"].unique())=={1024} and
               set(mf["image_height"].unique())=={1024})
    chk(f"Config {cfg} all 1024×1024", all1024)

rep.append("\nSECTION J — Fill colour")
for cfg,mf in [("B",mf_B),("C",mf_C)]:
    bad=mf[mf["fill_rgb"]!="128,128,128"]
    chk(f"Config {cfg} fill=128,128,128", len(bad)==0)

rep.append("\nSECTION K — Border pixel statistics per transform")
rep.append(f"  {'Transform ID':<20} {'Config B mean%':>15} {'Config C mean%':>15}")
rep.append(f"  {sep2}")
all_tids = sorted(set(mf_B["transform_id"].unique())|set(mf_C["transform_id"].unique()))
for tid in all_tids:
    bv = mf_B[mf_B["transform_id"]==tid]["border_pct"]
    cv_data = mf_C[mf_C["transform_id"]==tid]["border_pct"]
    bstr = f"{bv.mean():.2f}%" if len(bv)>0 else "—"
    cstr = f"{cv_data.mean():.2f}%" if len(cv_data)>0 else "—"
    rep.append(f"  {tid:<20} {bstr:>15} {cstr:>15}")

rep.append(f"\n{'OVERALL: ALL CHECKS PASSED' if all_pass else 'ONE OR MORE CHECKS FAILED'}")

rep.append(f"\nDATASET SUMMARY")
rep.append(sep2)
for cfg,mf,disk_sz,elapsed in [
    ("B",mf_B,sum(p.stat().st_size for p in b_dir.glob("*.png"))/1024**2, t_B),
    ("C",mf_C,sum(p.stat().st_size for p in sample_dir.glob("*.png"))/1024**2, t_C),
]:
    rep.append(f"  Config {cfg}:")
    rep.append(f"    Total images in manifest: {len(mf)}")
    rep.append(f"    Unique source images:      {mf['source_image_id'].nunique()}")
    rep.append(f"    Transform versions:        {mf['transform_id'].nunique()}")
    rep.append(f"    Images saved to disk:      {int(mf['saved_to_disk'].sum())}")
    rep.append(f"    Disk size (saved):         {disk_sz:.0f} MB")
    rep.append(f"    Build time:                {elapsed:.1f}s")

report_path = OUT_BASE / "step1_verification_report.txt"
with open(report_path,"w",encoding="utf-8") as f:
    f.write("\n".join(rep))

print("\n".join(rep[-20:]))   # print summary
print(f"\nFull report: {report_path}")
if not all_pass:
    raise SystemExit("STEP 1 FAILED")
print("Step 1 COMPLETE — dataset ready.")
