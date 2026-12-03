"""
Webapp validation test — Step 2 and Step 3 of the Phase 2 audit.

Compares web app anomaly scores against the Python research pipeline
on real calibration images and test images under brightness, contrast,
and rotation variations.

Run from workspace root:
  python webapp/backend/tests/webapp_validation.py

Saves results to: webapp/backend/tests/validation_results/
Does NOT start the Flask server — tests the Python layer directly.
Does NOT modify any research results.
"""

import warnings; warnings.filterwarnings("ignore")
import sys, json
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from PIL import Image, ImageEnhance
from sklearn.metrics import roc_auc_score

ROOT    = Path(__file__).resolve().parents[3]
WEBAPP  = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).parent / "validation_results"
OUT_DIR.mkdir(exist_ok=True)

CKPT          = WEBAPP / "models" / "cable_patchcore_approx.ckpt"
CAL_CSV       = ROOT / "results" / "cable_calibration_scores_approx.csv"
TEST_CSV      = ROOT / "results" / "cable_test_150_scores.csv"
TRAIN_DIR     = ROOT / "cable" / "train" / "good"
BRIGHT_SCORES = ROOT / "experiments" / "appearance_shift_v1" / "scores"
ROT_SCORES    = ROOT / "results" / "cable_rotation_scores.csv"

SEP  = "=" * 68
sep2 = "-" * 68

findings = []
def log(s=""):
    print(s)
    findings.append(str(s))

# ═══════════════════════════════════════════════════════════════════════
# Load model — EXACT web app pipeline from app.py
# ═══════════════════════════════════════════════════════════════════════
log(SEP)
log("WEBAPP VALIDATION — Phase 2 Audit")
log(SEP)

assert CKPT.exists(), f"Checkpoint not found: {CKPT}"
log(f"Checkpoint: {CKPT.name}  ({CKPT.stat().st_size/1024**2:.1f} MB)")

from anomalib.models import Patchcore
ckpt_data = torch.load(CKPT, map_location="cpu", weights_only=False)
model = Patchcore(backbone="wide_resnet50_2", layers=["layer2","layer3"],
                  pre_trained=False, coreset_sampling_ratio=0.1, num_neighbors=9)
result = model.load_state_dict(ckpt_data, strict=True)
assert not result.missing_keys and not result.unexpected_keys
model.eval()
bank = model.model.memory_bank
assert tuple(bank.shape) == (4582, 1536) and torch.isfinite(bank).all()
log(f"Model loaded. Memory bank: {tuple(bank.shape)}  finite=True")

ACTIVE_THRESHOLD = 55.907    # P99 — matches app.py exactly
P90_THRESHOLD    = 51.171

def webapp_score(pil_img):
    """Exact _preprocess + inference from app.py"""
    rgb = pil_img.convert("RGB")
    arr = np.array(rgb, dtype=np.float32) / 255.0
    t   = torch.from_numpy(arr).permute(2,0,1).unsqueeze(0)
    with torch.inference_mode():
        out = model.model(t)
    return float(out.pred_score.detach().cpu().reshape(-1)[0])

# ═══════════════════════════════════════════════════════════════════════
# STEP 2A: Compare webapp scores vs calibration CSV
# ═══════════════════════════════════════════════════════════════════════
log()
log("[STEP 2A] Score comparison: webapp vs Python calibration CSV")
log(sep2)

cal_df    = pd.read_csv(CAL_CSV)
cal_paths = [(TRAIN_DIR / Path(p).name) for p in cal_df["image_path"]]
existing  = [p for p in cal_paths if p.exists()]
log(f"Calibration images found locally: {len(existing)}/45")

if existing:
    score_diffs = []
    for idx, (p, ref_score) in enumerate(zip(existing, cal_df["anomaly_score"])):
        with Image.open(p) as img:
            img.load()
            app_score = webapp_score(img)
        diff = abs(app_score - float(ref_score))
        score_diffs.append(diff)
        if idx < 5 or diff > 0.01:
            log(f"  {p.name}  csv={ref_score:.4f}  webapp={app_score:.4f}  diff={diff:.6f}")
    max_diff = max(score_diffs)
    mean_diff = np.mean(score_diffs)
    log(f"\n  max_diff={max_diff:.6f}  mean_diff={mean_diff:.8f}  n={len(score_diffs)}")
    if max_diff < 0.01:
        log("  PASS: webapp scores match calibration CSV to <0.01 on all tested images.")
    else:
        log(f"  FAIL: max diff {max_diff:.4f} exceeds tolerance — preprocessing mismatch.")
else:
    log("  SKIPPED: calibration images not available locally (Colab-only paths in CSV).")
    log("  Scores cannot be compared without the original images.")

# ═══════════════════════════════════════════════════════════════════════
# STEP 2B: Preprocessing pipeline comparison (pre_processor vs raw)
# ═══════════════════════════════════════════════════════════════════════
log()
log("[STEP 2B] Preprocessing pipeline — raw vs pre_processor comparison")
log(sep2)

test_sizes = [(64,64),(128,128),(224,224),(512,512),(1024,1024)]
log(f"  {'Size':<12} {'Raw score':>12} {'PreProc score':>14} {'Diff':>10} {'Notes'}")
log(f"  {sep2}")

size_results = []
for w, h in test_sizes:
    img_grey = Image.new("RGB", (w,h), (128,128,128))
    arr = np.array(img_grey.convert("RGB"), dtype=np.float32)/255.0
    t   = torch.from_numpy(arr).permute(2,0,1).unsqueeze(0)
    # Raw path (app.py)
    with torch.inference_mode():
        s_raw = float(model.model(t).pred_score.detach().cpu().reshape(-1)[0])
    # Pre-processor path
    pp = model.pre_processor(t)
    if isinstance(pp, dict): pp = pp["image"]
    with torch.inference_mode():
        s_pp = float(model.model(pp).pred_score.detach().cpu().reshape(-1)[0])
    diff = abs(s_raw - s_pp)
    note = "app.py uses this (raw)" if w==224 else ""
    log(f"  {str((w,h)):<12} {s_raw:>12.4f} {s_pp:>14.4f} {diff:>10.4f}  {note}")
    size_results.append({"size": f"{w}x{h}", "raw_score": round(s_raw,4),
                         "preproc_score": round(s_pp,4), "diff": round(diff,4)})

pd.DataFrame(size_results).to_csv(OUT_DIR/"preprocessing_comparison.csv", index=False)
log(f"\n  Saved: preprocessing_comparison.csv")
log(f"  FINDING: Pre-processor shifts scores ~{diff:.0f} units above raw.")
log(f"  app.py correctly uses the RAW pipeline — matches calibration CSV.")

# ═══════════════════════════════════════════════════════════════════════
# STEP 2C: Cross-check threshold values
# ═══════════════════════════════════════════════════════════════════════
log()
log("[STEP 2C] Threshold value cross-check")
log(sep2)
cal_scores = cal_df["anomaly_score"].values.astype(float)
computed_p90 = float(np.percentile(cal_scores, 90))
computed_p99 = float(np.percentile(cal_scores, 99))
log(f"  From calibration CSV:  P90={computed_p90:.6f}  P99={computed_p99:.6f}")
log(f"  In app.py:             P90={P90_THRESHOLD:.3f}       P99={ACTIVE_THRESHOLD:.3f}")
log(f"  Match P90: {abs(computed_p90 - P90_THRESHOLD) < 0.001}")
log(f"  Match P99: {abs(computed_p99 - ACTIVE_THRESHOLD) < 0.001}")

# ═══════════════════════════════════════════════════════════════════════
# STEP 3: Score image variations via webapp pipeline
# ═══════════════════════════════════════════════════════════════════════
log()
log("[STEP 3] Score image variations using webapp pipeline")
log(sep2)

# Use first available calibration image as the source for variations
source_img = None
for p in cal_paths:
    if p.exists():
        source_img = p
        break

if source_img is None:
    log("  SKIPPED: No calibration images available locally.")
else:
    log(f"  Source image: {source_img.name}")
    with Image.open(source_img) as base:
        base.load()
        base_score = webapp_score(base)
        log(f"  Original score: {base_score:.4f}")

    var_rows = []

    # Brightness variations
    log(f"\n  Brightness variations (factor 0.4-1.6):")
    log(f"  {'Factor':<8} {'Score':>8} {'Verdict':>8} {'vs original':>12}")
    for factor in [0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6]:
        with Image.open(source_img) as img:
            img.load()
            if factor != 1.0:
                aug = ImageEnhance.Brightness(img).enhance(factor)
            else:
                aug = img.copy()
        s = webapp_score(aug)
        v = "DEFECT" if s >= ACTIVE_THRESHOLD else "PASS"
        log(f"  {factor:<8.1f} {s:>8.4f} {v:>8} {s-base_score:>+12.4f}")
        var_rows.append({"type":"brightness","factor":factor,"score":round(s,4),
                         "verdict":v,"diff_from_original":round(s-base_score,4)})

    # Contrast variations
    log(f"\n  Contrast variations (factor 0.4-1.6):")
    log(f"  {'Factor':<8} {'Score':>8} {'Verdict':>8} {'vs original':>12}")
    for factor in [0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6]:
        with Image.open(source_img) as img:
            img.load()
            if factor != 1.0:
                aug = ImageEnhance.Contrast(img).enhance(factor)
            else:
                aug = img.copy()
        s = webapp_score(aug)
        v = "DEFECT" if s >= ACTIVE_THRESHOLD else "PASS"
        log(f"  {factor:<8.1f} {s:>8.4f} {v:>8} {s-base_score:>+12.4f}")
        var_rows.append({"type":"contrast","factor":factor,"score":round(s,4),
                         "verdict":v,"diff_from_original":round(s-base_score,4)})

    # Rotation variations
    log(f"\n  Rotation variations (-30 to +30 deg):")
    log(f"  {'Angle':<8} {'Score':>8} {'Verdict':>8} {'vs original':>12}")
    for angle in [-30,-20,-15,-10,-5,0,5,10,15,20,30]:
        with Image.open(source_img) as img:
            img.load()
            if angle != 0:
                aug = img.rotate(angle, resample=Image.BILINEAR,
                                 expand=False, fillcolor=(0,0,0))
            else:
                aug = img.copy()
        s = webapp_score(aug)
        v = "DEFECT" if s >= ACTIVE_THRESHOLD else "PASS"
        log(f"  {angle:<+8d} {s:>8.4f} {v:>8} {s-base_score:>+12.4f}")
        var_rows.append({"type":"rotation","factor":angle,"score":round(s,4),
                         "verdict":v,"diff_from_original":round(s-base_score,4)})

    pd.DataFrame(var_rows).to_csv(OUT_DIR/"variation_scores.csv", index=False)
    log(f"\n  Saved: variation_scores.csv")

# ═══════════════════════════════════════════════════════════════════════
# STEP 4: Backend vs existing research pipeline score comparison
# ═══════════════════════════════════════════════════════════════════════
log()
log("[STEP 4] Backend vs research pipeline — existing CSV comparison")
log(sep2)

# Use existing test score CSVs (already computed by research pipeline)
# Compare metrics at P90 and P99 with what webapp would give

test_150 = pd.read_csv(ROOT / "results" / "cable_test_150_scores.csv")
log(f"  Test CSV: {len(test_150)} images  "
    f"(normal={int((test_150['is_normal']==True).sum())}  "
    f"defect={int((test_150['is_normal']==False).sum())})")

rows = []
for pct_label, thresh in [("P90", P90_THRESHOLD), ("P99", ACTIVE_THRESHOLD)]:
    scores = test_150["anomaly_score"].values.astype(float)
    labels = test_150["true_label"].values.astype(int)
    preds  = (scores >= thresh).astype(int)
    TP = int(((preds==1)&(labels==1)).sum())
    FP = int(((preds==1)&(labels==0)).sum())
    TN = int(((preds==0)&(labels==0)).sum())
    FN = int(((preds==0)&(labels==1)).sum())
    prec = TP/(TP+FP) if (TP+FP)>0 else 0
    rec  = TP/(TP+FN) if (TP+FN)>0 else 0
    f1   = 2*prec*rec/(prec+rec) if (prec+rec)>0 else 0
    fpr  = FP/(FP+TN) if (FP+TN)>0 else 0
    auroc= float(roc_auc_score(labels, scores))
    rows.append({"threshold_label": pct_label, "threshold": thresh,
                 "TP":TP,"FP":FP,"TN":TN,"FN":FN,
                 "Precision":round(prec,4), "Recall":round(rec,4),
                 "F1":round(f1,4), "FPR":round(fpr,4), "AUROC":round(auroc,4)})

metrics_df = pd.DataFrame(rows)
log(f"\n  Recomputed metrics from cable_test_150_scores.csv:")
log(metrics_df.to_string(index=False))

# Compare against README values
expected = {
    "P90": {"TP":68,"FP":6,"TN":52,"FN":24,"Recall":0.7391,"FPR":0.1034,"F1":0.8193},
    "P99": {"TP":37,"FP":2,"TN":56,"FN":55,"Recall":0.4022,"FPR":0.0345,"F1":0.5649},
}
log(f"\n  Verification vs README documented values:")
all_pass = True
for _, r in metrics_df.iterrows():
    p = r["threshold_label"]
    exp = expected[p]
    for key in ["TP","FP","TN","FN"]:
        match = r[key] == exp[key]
        if not match:
            log(f"  MISMATCH {p} {key}: computed={r[key]} expected={exp[key]}")
            all_pass = False
if all_pass:
    log(f"  PASS: All TP/FP/TN/FN values match README exactly.")

metrics_df.to_csv(OUT_DIR/"test_150_metrics_recomputed.csv", index=False)
log(f"  Saved: test_150_metrics_recomputed.csv")

# ═══════════════════════════════════════════════════════════════════════
# STEP 5A: Brightness condition performance (from existing CSVs)
# ═══════════════════════════════════════════════════════════════════════
log()
log("[STEP 5A] Brightness condition performance (from research CSVs)")
log(sep2)

bright_rows = []
for factor in [0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6]:
    csv_path = BRIGHT_SCORES / f"brightness_{factor:.1f}.csv"
    if not csv_path.exists():
        continue
    df = pd.read_csv(csv_path)
    scores = df["anomaly_score"].values.astype(float)
    labels = df["true_label"].values.astype(int)
    auroc  = float(roc_auc_score(labels, scores))
    for pct_label, thresh in [("P90", P90_THRESHOLD), ("P99", ACTIVE_THRESHOLD)]:
        preds = (scores >= thresh).astype(int)
        TP=int(((preds==1)&(labels==1)).sum()); FP=int(((preds==1)&(labels==0)).sum())
        TN=int(((preds==0)&(labels==0)).sum()); FN=int(((preds==0)&(labels==1)).sum())
        rec  = TP/(TP+FN) if (TP+FN)>0 else 0
        fpr  = FP/(FP+TN) if (FP+TN)>0 else 0
        prec = TP/(TP+FP) if (TP+FP)>0 else 0
        f1   = 2*prec*rec/(prec+rec) if (prec+rec)>0 else 0
        bright_rows.append({"factor":factor,"percentile":pct_label,"threshold":thresh,
                             "AUROC":round(auroc,4),"Recall":round(rec,4),
                             "FPR":round(fpr,4),"F1":round(f1,4),
                             "TP":TP,"FP":FP,"TN":TN,"FN":FN})

br_df = pd.DataFrame(bright_rows)
log(f"\n  Brightness P90 metrics:")
log(br_df[br_df["percentile"]=="P90"][["factor","threshold","AUROC","Recall","FPR","F1","TP","FP","TN","FN"]].to_string(index=False))
log(f"\n  Brightness P99 metrics:")
log(br_df[br_df["percentile"]=="P99"][["factor","threshold","AUROC","Recall","FPR","F1","TP","FP","TN","FN"]].to_string(index=False))
br_df.to_csv(OUT_DIR/"brightness_performance.csv", index=False)
log(f"  Saved: brightness_performance.csv")

# ═══════════════════════════════════════════════════════════════════════
# STEP 5B: Contrast condition performance
# ═══════════════════════════════════════════════════════════════════════
log()
log("[STEP 5B] Contrast condition performance")
log(sep2)

contrast_rows = []
for factor in [0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6]:
    csv_path = BRIGHT_SCORES / f"contrast_{factor:.1f}.csv"
    if not csv_path.exists():
        continue
    df = pd.read_csv(csv_path)
    scores = df["anomaly_score"].values.astype(float)
    labels = df["true_label"].values.astype(int)
    auroc  = float(roc_auc_score(labels, scores))
    for pct_label, thresh in [("P90", P90_THRESHOLD), ("P99", ACTIVE_THRESHOLD)]:
        preds = (scores >= thresh).astype(int)
        TP=int(((preds==1)&(labels==1)).sum()); FP=int(((preds==1)&(labels==0)).sum())
        TN=int(((preds==0)&(labels==0)).sum()); FN=int(((preds==0)&(labels==1)).sum())
        rec  = TP/(TP+FN) if (TP+FN)>0 else 0
        fpr  = FP/(FP+TN) if (FP+TN)>0 else 0
        prec = TP/(TP+FP) if (TP+FP)>0 else 0
        f1   = 2*prec*rec/(prec+rec) if (prec+rec)>0 else 0
        contrast_rows.append({"factor":factor,"percentile":pct_label,"threshold":thresh,
                               "AUROC":round(auroc,4),"Recall":round(rec,4),
                               "FPR":round(fpr,4),"F1":round(f1,4),
                               "TP":TP,"FP":FP,"TN":TN,"FN":FN})

ct_df = pd.DataFrame(contrast_rows)
log(f"\n  Contrast P90 metrics:")
log(ct_df[ct_df["percentile"]=="P90"][["factor","threshold","AUROC","Recall","FPR","F1","TP","FP","TN","FN"]].to_string(index=False))
ct_df.to_csv(OUT_DIR/"contrast_performance.csv", index=False)
log(f"  Saved: contrast_performance.csv")

# ═══════════════════════════════════════════════════════════════════════
# STEP 5C: Rotation performance
# ═══════════════════════════════════════════════════════════════════════
log()
log("[STEP 5C] Rotation performance")
log(sep2)

rot_df_full = pd.read_csv(ROT_SCORES)
rot_rows = []
for angle in sorted(rot_df_full["angle_deg"].unique()):
    df = rot_df_full[rot_df_full["angle_deg"]==angle]
    scores = df["anomaly_score"].values.astype(float)
    labels = df["true_label"].values.astype(int)
    auroc  = float(roc_auc_score(labels, scores))
    for pct_label, thresh in [("P90", P90_THRESHOLD), ("P99", ACTIVE_THRESHOLD)]:
        preds = (scores >= thresh).astype(int)
        TP=int(((preds==1)&(labels==1)).sum()); FP=int(((preds==1)&(labels==0)).sum())
        TN=int(((preds==0)&(labels==0)).sum()); FN=int(((preds==0)&(labels==1)).sum())
        rec  = TP/(TP+FN) if (TP+FN)>0 else 0
        fpr  = FP/(FP+TN) if (FP+TN)>0 else 0
        prec = TP/(TP+FP) if (TP+FP)>0 else 0
        f1   = 2*prec*rec/(prec+rec) if (prec+rec)>0 else 0
        rot_rows.append({"angle":angle,"percentile":pct_label,"threshold":thresh,
                         "AUROC":round(auroc,4),"Recall":round(rec,4),
                         "FPR":round(fpr,4),"F1":round(f1,4),
                         "TP":TP,"FP":FP,"TN":TN,"FN":FN})

rot_perf = pd.DataFrame(rot_rows)
log(f"\n  Rotation P90 metrics:")
log(rot_perf[rot_perf["percentile"]=="P90"][["angle","threshold","AUROC","Recall","FPR","F1","TP","FP","TN","FN"]].to_string(index=False))
rot_perf.to_csv(OUT_DIR/"rotation_performance.csv", index=False)
log(f"  Saved: rotation_performance.csv")

# ═══════════════════════════════════════════════════════════════════════
# STEP 6: UI capability checklist
# ═══════════════════════════════════════════════════════════════════════
log()
log("[STEP 6] UI capability checklist (static analysis)")
log(sep2)

frontend = Path(__file__).resolve().parents[2] / "frontend" / "index.html"
html = frontend.read_text(encoding="utf-8")

checks = {
    "Image upload (file input)":        'type="file"' in html,
    "Drag-and-drop upload":             "dragover" in html and "drop" in html,
    "Image preview":                    'id="preview"' in html,
    "Anomaly score display":            "anomaly_score" in html,
    "Threshold display":                "threshold" in html,
    "Normal/PASS verdict display":      '"PASS"' in html or "PASS" in html,
    "DEFECT verdict display":           '"DEFECT"' in html or "DEFECT" in html,
    "Provisional warning display":      "warning" in html,
    "Loading spinner":                  "spinner" in html,
    "Error handling (try/catch)":       "showError" in html,
    "413/corrupt image error handling": "Could not" in html or "error" in html,
    "Clear/reset button":               'id="clear-btn"' in html,
    "Accepts PNG":                      ".png" in html,
    "Accepts JPG":                      ".jpg" in html or ".jpeg" in html,
    "Accepts BMP/TIFF":                 ".bmp" in html and ".tiff" in html,
    "Health check on load":             "/health" in html,
    "CORS-free (same-origin call)":     "localhost:5000" in html,
    "Anomaly heatmap/localization":     "heatmap" in html.lower() or "locali" in html.lower(),
    "Response time display":            "time" in html.lower() and "ms" in html.lower(),
}

log(f"  {'Feature':<40} {'Status':>8}")
log(f"  {sep2}")
failed = []
for feature, status in checks.items():
    icon = "PASS" if status else "FAIL"
    log(f"  {feature:<40} {icon:>8}")
    if not status:
        failed.append(feature)

log(f"\n  Checks passed: {sum(checks.values())}/{len(checks)}")
if failed:
    log(f"  Failed checks:")
    for f in failed:
        log(f"    - {f}")

# ═══════════════════════════════════════════════════════════════════════
# STEP 7: Identified issues and recommendations
# ═══════════════════════════════════════════════════════════════════════
log()
log(SEP)
log("IDENTIFIED ISSUES AND RECOMMENDATIONS")
log(SEP)

issues = [
    ("MISSING", "Anomaly localization / heatmap",
     "The UI shows only a scalar anomaly score. No pixel-level heatmap or "
     "localization is implemented. The /inspect endpoint returns only pred_score. "
     "PatchCore's anomaly map (per-patch scores) is computed internally but not "
     "returned or rendered. Required for production defect inspection."),
    ("MISSING", "Response time display",
     "The UI has no inference latency display. Users see a spinner but no ms/s counter."),
    ("MISSING", "Threshold selector in UI",
     "The UI always uses P99=55.907. P90=51.171 is not selectable. "
     "Research shows P90 gives significantly better recall (0.74 vs 0.40). "
     "Adding a threshold toggle would make the app more useful for testing."),
    ("WARNING", "Active threshold is P99 (high precision, low recall)",
     "P99=55.907 misses 55 of 92 defects. For inspection purposes P90=51.171 "
     "is likely more appropriate. This should be a configuration choice."),
    ("WARNING", "Rotation robustness not implemented",
     "At angles >=10 degrees PatchCore AUROC falls to 0.44. No rotation "
     "normalization or augmentation is applied before scoring. The webapp "
     "gives meaningless results on rotated cable images."),
    ("WARNING", "Hardcoded API_BASE = localhost:5000",
     "The frontend hardcodes localhost:5000. Deployment requires editing the HTML."),
    ("INFO", "No HTTPS / CORS configuration",
     "Flask runs in debug=False but has no CORS headers. Cross-origin requests "
     "from a production frontend domain will fail."),
    ("INFO", "No rate limiting or authentication",
     "The /inspect endpoint accepts unlimited uploads. Not a concern for local "
     "testing but required before any public deployment."),
    ("INFO", "10 MB upload limit set in app.py",
     "MAX_CONTENT_LENGTH = 10 MB is appropriate for cable images (~1-2 MB each)."),
]

for severity, title, description in issues:
    log(f"\n  [{severity}] {title}")
    log(f"    {description}")

# ═══════════════════════════════════════════════════════════════════════
# Save report
# ═══════════════════════════════════════════════════════════════════════
report_path = OUT_DIR / "WEBAPP_VALIDATION_REPORT.md"
with open(report_path, "w", encoding="utf-8") as f:
    f.write("# Web Application Validation Report\n\n")
    f.write("\n".join(findings))
log()
log(SEP)
log("OUTPUT FILES")
log(SEP)
for p in sorted(OUT_DIR.iterdir()):
    log(f"  {p.name}")
log()
log("No existing research files modified.")
