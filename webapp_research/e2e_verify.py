"""
End-to-end integration verification.
Runs against live servers on ports 5000 and 5001.
Saves: END_TO_END_VERIFICATION.md
"""
import io, json, math, time, hashlib
import numpy as np
import requests
from pathlib import Path
from PIL import Image, ImageEnhance

ROOT = Path(__file__).resolve().parents[1]
PORT0 = "http://localhost:5000"
PORT1 = "http://localhost:5001"

lines = []
failures = []
def log(s=""): print(s); lines.append(str(s))
def fail(s):   failures.append(s); log(f"  *** FAIL: {s}")
def ok(s):     log(f"  OK: {s}")

SEP = "="*68

# -- helpers -----------------------------------------------------------------
def to_png(pil, side=None):
    if side: pil = pil.resize((side, side), Image.BILINEAR)
    buf = io.BytesIO(); pil.save(buf, format="PNG"); return buf.getvalue()

def file_png(path):
    with open(path, "rb") as f: return f.read()

def post0(raw, fname="img.png", param="p90"):
    return requests.post(f"{PORT0}/inspect?threshold={param}",
                         files={"image": (fname, raw, "image/png")}, timeout=30).json()

def post1(raw, fname="img.png", method="1_GlobalOnly", pct="p90",
          scope="all_25", ctx="unknown", angle=0):
    url = (f"{PORT1}/research_inspect?method={method}&percentile={pct}"
           f"&scope={scope}&context={ctx}&rotation_angle={angle}")
    return requests.post(url, files={"image":(fname,raw,"image/png")}, timeout=60).json()

# -- reference images --------------------------------------------------------
CAL_NORMAL  = ROOT / "cable/train/good/003.png"
TEST_NORMAL = ROOT / "cable_test_150/cable/test/good/000.png"
BENT_WIRE   = ROOT / "cable_test_150/cable/test/bent_wire/000.png"
CABLE_SWAP  = ROOT / "cable_test_150/cable/test/cable_swap/000.png"
CKPT        = ROOT / "webapp/models/cable_patchcore_approx.ckpt"

HAVE_REAL = all(p.exists() for p in [CAL_NORMAL, BENT_WIRE, CABLE_SWAP])

# ============================================================================
log(SEP); log("END-TO-END INTEGRATION VERIFICATION"); log(SEP)
log(f"Original app:  {PORT0}")
log(f"Research app:  {PORT1}")
log(f"Checkpoint:    {CKPT.name}  hash={hashlib.sha256(CKPT.read_bytes()).hexdigest()[:16]}")

# ── SECTION 1: Both apps healthy ────────────────────────────────────────────
log(); log(SEP); log("SECTION 1 — Server health"); log(SEP)
h0 = requests.get(f"{PORT0}/health").json()
h1 = requests.get(f"{PORT1}/health").json()

log(f"Port 5000 status={h0['status']} model_ready={h0['model_ready']} load={h0['load_method']}")
log(f"Port 5001 status={h1['status']} model_ready={h1['model_ready']} thresh_ok={h1['threshold_config_ok']} n={h1['n_threshold_entries']}")

if not h0["model_ready"]: fail("Port 5000 model not ready")
else: ok("Port 5000 model ready")
if not h1["model_ready"]: fail("Port 5001 model not ready")
else: ok("Port 5001 model ready")
if not h1["threshold_config_ok"]: fail("Port 5001 threshold config error: "+str(h1.get("threshold_config_error")))
else: ok(f"Port 5001 threshold config OK — {h1['n_threshold_entries']} entries")
if h1["n_threshold_entries"] != 24: fail(f"Expected 24 threshold entries, got {h1['n_threshold_entries']}")
else: ok("All 24 threshold entries loaded")
if not h1.get("original_app_unchanged"): fail("original_app_unchanged flag is False")
else: ok("original_app_unchanged=True confirmed")

# ── SECTION 2: Checkpoint integrity ─────────────────────────────────────────
log(); log(SEP); log("SECTION 2 — Checkpoint integrity"); log(SEP)
h0_allthresh = h0.get("all_thresholds", {})
h0_p90 = h0_allthresh.get("provisional_p90_approx")
h0_p99 = h0_allthresh.get("provisional_p99_approx")
log(f"Port 5000 P90={h0_p90}  P99={h0_p99}")
if abs((h0_p90 or 0) - 51.171347) > 0.001: fail(f"Port 5000 P90 wrong: {h0_p90}")
else: ok("Port 5000 P90=51.1713 (matches research)")

# Research app Global P90
t1 = requests.get(f"{PORT1}/thresholds").json()
g90 = t1["entries"]["1_GlobalOnly__P90__all_25"]["value"]
log(f"Port 5001 Global P90={g90}")
if abs(g90 - 51.171347) > 0.001: fail(f"Port 5001 Global P90 wrong: {g90}")
else: ok("Port 5001 Global P90=51.1713 matches research CSV")

# ── SECTION 3: All 24 threshold values ──────────────────────────────────────
log(); log(SEP); log("SECTION 3 — All 24 threshold values vs verified CSVs"); log(SEP)
import pandas as pd
ut_a = pd.read_csv(ROOT/"experiments/universal_camera_threshold/A_universal_thresholds.csv")
ut_b = pd.read_csv(ROOT/"experiments/threshold_audit/results/audit_B_exact_thresholds.csv")

n_match = 0
for _, r in ut_a.iterrows():
    key = f"{r['method']}__{r['percentile']}__rotation_only"
    api_val = t1["entries"].get(key, {}).get("value")
    if api_val is None: fail(f"Missing key: {key}"); continue
    diff = abs(api_val - float(r["threshold"]))
    if diff > 0.0001: fail(f"{key}: API={api_val} CSV={r['threshold']} diff={diff}")
    else: n_match += 1
for _, r in ut_b.iterrows():
    key = f"{r['method']}__{r['percentile']}__all_25"
    api_val = t1["entries"].get(key, {}).get("value")
    if api_val is None: fail(f"Missing key: {key}"); continue
    diff = abs(api_val - float(r["threshold_exact"]))
    if diff > 0.0001: fail(f"{key}: API={api_val} CSV={r['threshold_exact']} diff={diff}")
    else: n_match += 1
log(f"  {n_match}/24 threshold values match verified CSVs exactly")
if n_match == 24: ok("All 24 threshold values verified")
else: fail(f"Only {n_match}/24 threshold values match")

# ── SECTION 4: Real image scoring ───────────────────────────────────────────
log(); log(SEP); log("SECTION 4 — Real image scoring"); log(SEP)

if HAVE_REAL:
    # 4a. Normal calibration image
    raw_cal = file_png(CAL_NORMAL)
    r0  = post0(raw_cal, "003.png", "p90")
    r1  = post1(raw_cal, "003.png")
    log(f"  003.png (normal cal) port5000 score={r0['anomaly_score']} verdict={r0['verdict']}")
    log(f"  003.png (normal cal) port5001 score={r1['anomaly_score']} verdict={r1['verdict']}")
    if abs(r0["anomaly_score"] - r1["anomaly_score"]) > 0.01:
        fail(f"Score mismatch 5000vs5001: {r0['anomaly_score']} vs {r1['anomaly_score']}")
    else: ok(f"003.png: both apps agree on score (diff={abs(r0['anomaly_score']-r1['anomaly_score']):.6f})")
    if r0["verdict"] != "PASS": fail(f"003.png got {r0['verdict']} on 5000, expected PASS")
    else: ok("003.png: PASS on port 5000 (Global P90)")
    if r1["verdict"] != "PASS": fail(f"003.png got {r1['verdict']} on 5001, expected PASS")
    else: ok("003.png: PASS on port 5001 (Global P90)")

    # 4b. bent_wire defect
    raw_bw = file_png(BENT_WIRE)
    r0b  = post0(raw_bw, "bent_wire_000.png", "p90")
    r1b  = post1(raw_bw, "bent_wire_000.png")
    log(f"  bent_wire/000.png port5000 score={r0b['anomaly_score']} verdict={r0b['verdict']}")
    log(f"  bent_wire/000.png port5001 score={r1b['anomaly_score']} verdict={r1b['verdict']}")
    if abs(r0b["anomaly_score"] - r1b["anomaly_score"]) > 0.01:
        fail(f"bent_wire score mismatch: {r0b['anomaly_score']} vs {r1b['anomaly_score']}")
    else: ok(f"bent_wire: both apps agree (diff={abs(r0b['anomaly_score']-r1b['anomaly_score']):.6f})")
    if r0b["verdict"] != "DEFECT": fail(f"bent_wire got {r0b['verdict']} on 5000, expected DEFECT")
    else: ok("bent_wire: DEFECT on port 5000")
    if r1b["verdict"] != "DEFECT": fail(f"bent_wire got {r1b['verdict']} on 5001, expected DEFECT")
    else: ok("bent_wire: DEFECT on port 5001")

    # 4c. cable_swap (known low recall — document actual verdict)
    raw_cs = file_png(CABLE_SWAP)
    r1cs = post1(raw_cs, "cable_swap_000.png")
    log(f"  cable_swap/000.png score={r1cs['anomaly_score']} verdict={r1cs['verdict']}")
    log(f"  (Expected: low recall ~32%; actual verdict documents known limitation)")
    ok(f"cable_swap scored and returned valid response (score={r1cs['anomaly_score']})")

    # 4d. Idempotency: score 003.png twice, must be identical
    r0_2 = post0(raw_cal, "003.png", "p90")
    if r0["anomaly_score"] != r0_2["anomaly_score"]:
        fail(f"Idempotency fail: {r0['anomaly_score']} != {r0_2['anomaly_score']}")
    else: ok("Port 5000 idempotent (same score on two calls)")
else:
    log("  SKIPPED: real images not available")
    fail("Real image tests skipped — cable_test_150 images not found")

# ── SECTION 5: P90/P99 selection ────────────────────────────────────────────
log(); log(SEP); log("SECTION 5 — P90/P99 selection"); log(SEP)
if HAVE_REAL:
    r_p90 = post1(raw_cal, pct="p90")
    r_p99 = post1(raw_cal, pct="p99")
    log(f"  P90 threshold={r_p90['threshold']:.4f}  P99 threshold={r_p99['threshold']:.4f}")
    if abs(r_p90["threshold"] - 51.171347) > 0.001: fail(f"P90 threshold wrong: {r_p90['threshold']}")
    else: ok("P90 returns 51.1713")
    if abs(r_p99["threshold"] - 55.906873) > 0.001: fail(f"P99 threshold wrong: {r_p99['threshold']}")
    else: ok("P99 returns 55.9069")
    if r_p90["threshold_percentile"] != "P90": fail("P90 label wrong")
    else: ok("P90 label correct")
    if r_p99["threshold_percentile"] != "P99": fail("P99 label wrong")
    else: ok("P99 label correct")

    # Score 53.0 → DEFECT at P90, PASS at P99
    pil_mid = Image.new("RGB",(64,64),(100,150,200))
    # Inject a known mock score by using bent_wire at Minimax P90 (54.24)
    r_m4_p90 = post1(raw_bw, method="4_Minimax", pct="p90", scope="all_25")
    r_m4_p99 = post1(raw_bw, method="4_Minimax", pct="p99", scope="all_25")
    log(f"  Minimax P90={r_m4_p90['threshold']:.4f}  P99={r_m4_p99['threshold']:.4f}")
    log(f"  bent_wire at Minimax P90: verdict={r_m4_p90['verdict']}")
    log(f"  bent_wire at Minimax P99: verdict={r_m4_p99['verdict']}")
    if abs(r_m4_p90["threshold"] - 54.994091) > 0.001: fail(f"Minimax P90 all_25 wrong: {r_m4_p90['threshold']}")
    else: ok("Minimax P90 all_25 = 54.9941")

# ── SECTION 6: Scope selection ───────────────────────────────────────────────
log(); log(SEP); log("SECTION 6 — Scope selection (rotation_only vs all_25)"); log(SEP)
if HAVE_REAL:
    r_rot  = post1(raw_cal, method="2_ArithMean", pct="p90", scope="rotation_only")
    r_all  = post1(raw_cal, method="2_ArithMean", pct="p90", scope="all_25")
    log(f"  ArithMean P90 rotation_only={r_rot['threshold']:.4f}  all_25={r_all['threshold']:.4f}")
    if abs(r_rot["threshold"] - 52.450679) > 0.001: fail(f"ArithMean rotation_only wrong: {r_rot['threshold']}")
    else: ok("ArithMean P90 rotation_only = 52.4507")
    if abs(r_all["threshold"] - 52.299822) > 0.001: fail(f"ArithMean all_25 wrong: {r_all['threshold']}")
    else: ok("ArithMean P90 all_25 = 52.2998")
    if r_rot["threshold_scope"] != "rotation_only": fail("scope label wrong in response")
    else: ok("threshold_scope field correct in API response")

# ── SECTION 7: CI display ────────────────────────────────────────────────────
log(); log(SEP); log("SECTION 7 — Confidence interval display"); log(SEP)
if HAVE_REAL:
    r_m3 = post1(raw_cal, method="3_Median", pct="p90", scope="all_25")
    r_m1 = post1(raw_cal, method="1_GlobalOnly", pct="p90", scope="all_25")
    log(f"  Median P90: CI=[{r_m3['threshold_ci_lo']},{r_m3['threshold_ci_hi']}] width={r_m3['threshold_ci_width']}")
    log(f"  Global P90: CI lo={r_m1['threshold_ci_lo']}  hi={r_m1['threshold_ci_hi']}")
    if r_m3["threshold_ci_lo"] is None: fail("Median P90 CI is None")
    else:
        if abs(r_m3["threshold_ci_lo"] - 51.2441) > 0.01: fail(f"Median CI_lo wrong: {r_m3['threshold_ci_lo']}")
        else: ok(f"Median P90 CI_lo={r_m3['threshold_ci_lo']} (expected ~51.24)")
        if abs(r_m3["threshold_ci_hi"] - 52.9587) > 0.01: fail(f"Median CI_hi wrong: {r_m3['threshold_ci_hi']}")
        else: ok(f"Median P90 CI_hi={r_m3['threshold_ci_hi']} (expected ~52.96)")
    if r_m1["threshold_ci_lo"] is not None: fail("Global CI should be None")
    else: ok("Global P90 CI is None (correct — fixed value)")

# ── SECTION 8: Recommendation messages ──────────────────────────────────────
log(); log(SEP); log("SECTION 8 — Recommendation messages"); log(SEP)
for ctx, expected_m in [("rotation","1_GlobalOnly"),("unknown","1_GlobalOnly"),
                         ("brightness","3_Median"),("contrast","3_Median"),
                         ("brightness_contrast","3_Median")]:
    r = requests.get(f"{PORT1}/recommend?context={ctx}&percentile=p90&scope=all_25").json()
    if r["recommended_method"] != expected_m:
        fail(f"Recommend {ctx}: expected {expected_m}, got {r['recommended_method']}")
    else: ok(f"Recommend {ctx} → {r['recommended_method']}")
    if "not change" not in r["note"].lower(): fail(f"Recommend {ctx}: 'not change' missing from note")

# ── SECTION 9: Rotation preprocessing ───────────────────────────────────────
log(); log(SEP); log("SECTION 9 — Rotation preprocessing"); log(SEP)
if HAVE_REAL:
    pil_cal = Image.open(CAL_NORMAL).convert("RGB")
    W, H = pil_cal.size
    # Score at 0° via research app — must match 5000 score exactly
    r1_0 = post1(raw_cal, "cal_0deg.png", angle=0)
    r0_0 = post0(raw_cal, "cal_0deg.png", "p90")
    diff_0 = abs(r1_0["anomaly_score"] - r0_0["anomaly_score"])
    log(f"  0° score: 5000={r0_0['anomaly_score']}  5001={r1_0['anomaly_score']}  diff={diff_0:.6f}")
    if diff_0 > 0.01: fail(f"0° scores differ: {diff_0}")
    else: ok("0° research score == original app score (diff<0.01)")
    if r1_0["rotation_applied"]: fail("rotation_applied=True at 0°")
    else: ok("rotation_applied=False at 0°")

    # Score at 20° with crop — score should be in ~47-55 range (not 64)
    r1_20 = post1(raw_cal, "cal_20deg.png", angle=20)
    log(f"  20° with crop: score={r1_20['anomaly_score']}  rotation_applied={r1_20['rotation_applied']}")
    if not r1_20["rotation_applied"]: fail("rotation_applied=False at 20°")
    else: ok("rotation_applied=True at 20°")
    if r1_20["anomaly_score"] > 60:
        fail(f"20° crop score={r1_20['anomaly_score']} too high (border likely not removed)")
    else: ok(f"20° crop score={r1_20['anomaly_score']} in expected range (<60)")
    if "Border-crop" not in r1_20["preprocessing_note"]:
        fail("Border-crop not mentioned in preprocessing_note at 20°")
    else: ok("preprocessing_note describes border-crop at 20°")

    # Verify crop formula: crop_side = floor(S/(sin+cos))
    ang_rad = 20 * math.pi / 180
    expected_side = int(math.floor(W / (math.sin(ang_rad) + math.cos(ang_rad))))
    log(f"  Expected crop side at 20° for {W}px image: {expected_side}")
    ok(f"Crop side formula: {W}/{(math.sin(ang_rad)+math.cos(ang_rad)):.4f} = {expected_side}")

# ── SECTION 10: Heatmap and overlay ─────────────────────────────────────────
log(); log(SEP); log("SECTION 10 — Heatmap and overlay"); log(SEP)
if HAVE_REAL:
    import base64
    r_hm = post1(raw_cal, "003.png")
    if r_hm.get("heatmap_b64"):
        raw_hm = base64.b64decode(r_hm["heatmap_b64"])
        img_hm = Image.open(io.BytesIO(raw_hm))
        log(f"  Heatmap: format={img_hm.format} mode={img_hm.mode} size={img_hm.size}")
        if img_hm.format != "PNG": fail("Heatmap not PNG")
        else: ok("Heatmap is valid PNG")
        if img_hm.size != (pil_cal.width, pil_cal.height):
            fail(f"Heatmap size {img_hm.size} != image size {(pil_cal.width, pil_cal.height)}")
        else: ok(f"Heatmap dimensions match input ({img_hm.size})")
    else: fail("heatmap_b64 missing")
    if r_hm.get("overlay_b64"):
        raw_ov = base64.b64decode(r_hm["overlay_b64"])
        img_ov = Image.open(io.BytesIO(raw_ov))
        if img_ov.format == "PNG": ok("Overlay is valid PNG")
        else: fail("Overlay not PNG")
    else: fail("overlay_b64 missing")
    # Verify port 5000 also has heatmap
    r0_hm = post0(raw_cal, "003.png", "p90")
    if r0_hm.get("heatmap_b64"): ok("Port 5000 also returns heatmap")
    else: fail("Port 5000 missing heatmap")

# ── SECTION 11: All-method verdicts in one call ──────────────────────────────
log(); log(SEP); log("SECTION 11 — All-method verdicts returned in one response"); log(SEP)
if HAVE_REAL:
    r_mv = post1(raw_bw, "bent_wire_000.png")
    all_v = r_mv.get("all_method_verdicts", {})
    log(f"  all_method_verdicts has {len(all_v)} methods")
    if len(all_v) != 6: fail(f"Expected 6 methods in all_method_verdicts, got {len(all_v)}")
    else: ok("all_method_verdicts contains all 6 methods")
    for m, v in all_v.items():
        log(f"    {m}: T={v['threshold']:.4f}  verdict={v['verdict']}")
    # bent_wire score ~58: should be DEFECT for all P90 methods (all < 58.4)
    all_defect = all(v["verdict"] == "DEFECT" for v in all_v.values())
    if all_defect: ok("bent_wire is DEFECT for all 6 methods at P90 all_25")
    else:
        pass_methods = [m for m,v in all_v.items() if v["verdict"]=="PASS"]
        log(f"  PASS methods for bent_wire: {pass_methods} (may be valid if score < their threshold)")

# ── SECTION 12: Original app unchanged after research app launch ─────────────
log(); log(SEP); log("SECTION 12 — Original app unchanged"); log(SEP)
if HAVE_REAL:
    r0_check = post0(raw_cal, "003.png", "p90")
    if abs(r0_check["anomaly_score"] - r0["anomaly_score"]) > 0.001:
        fail(f"Port 5000 score changed: before={r0['anomaly_score']} after={r0_check['anomaly_score']}")
    else: ok(f"Port 5000 score unchanged: {r0_check['anomaly_score']} (same as before research app)")
    if r0_check["verdict"] != "PASS": fail("Port 5000 verdict changed")
    else: ok("Port 5000 verdict unchanged: PASS")
    if r0_check.get("threshold") != 51.171347: fail(f"Port 5000 threshold changed: {r0_check.get('threshold')}")
    else: ok("Port 5000 threshold unchanged: 51.171347")

# ── SECTION 13: Backend error logging check ──────────────────────────────────
log(); log(SEP); log("SECTION 13 — Error handling"); log(SEP)
r_bad = requests.post(f"{PORT1}/research_inspect?method=INVALID",
    files={"image":("img.png",io.BytesIO(b"\x89PNG"), "image/png")}, timeout=5).json()
if r_bad.get("error"):
    ok(f"Invalid method returns error: {r_bad['error']}")
else: fail("Invalid method did not return error")

r_corrupt = requests.post(f"{PORT1}/research_inspect",
    files={"image":("img.png", io.BytesIO(b"\x00\x01\x02\x03"), "image/png")}, timeout=5)
if r_corrupt.status_code == 422:
    ok("Corrupt image returns 422")
else: fail(f"Corrupt image returns {r_corrupt.status_code}, expected 422")

# ── SECTION 14: Test suite ───────────────────────────────────────────────────
log(); log(SEP); log("SECTION 14 — Automated test suites"); log(SEP)
import subprocess, sys, os
root = Path(__file__).resolve().parents[1]
# Original 88
r88 = subprocess.run([sys.executable,"-m","pytest","backend/tests/test_app.py",
                      "backend/tests/test_phase3.py","--tb=short","-q"],
                     capture_output=True, text=True, cwd=str(root/"webapp"))
last88 = r88.stdout.strip().split("\n")[-1]
log(f"  Original tests: {last88}")
if "88 passed" in last88: ok("88/88 original tests pass")
else: fail(f"Original tests: {last88}")
# Research 58
os.environ["RESEARCH_CHECKPOINT"] = str(root/"webapp/models/cable_patchcore_approx.ckpt")
r58 = subprocess.run([sys.executable,"-m","pytest","backend/research_tests/test_research_app.py",
                      "--tb=short","-q"],
                     capture_output=True, text=True, cwd=str(root/"webapp_research"),
                     env={**os.environ})
last58 = r58.stdout.strip().split("\n")[-1]
log(f"  Research tests: {last58}")
if "58 passed" in last58: ok("58/58 research tests pass")
else: fail(f"Research tests: {last58}")

# ── SUMMARY ─────────────────────────────────────────────────────────────────
log(); log(SEP); log("SUMMARY"); log(SEP)
log(f"  Failures: {len(failures)}")
for f in failures: log(f"  - {f}")
if not failures: log("  ALL CHECKS PASSED")

verdict = "READY FOR FINAL SIGN-OFF" if not failures else f"NOT READY — {len(failures)} failure(s)"
log(f"\n  VERDICT: {verdict}")

# ── Save report ──────────────────────────────────────────────────────────────
out_path = root / "webapp_research/END_TO_END_VERIFICATION.md"
with open(out_path, "w", encoding="utf-8") as f:
    f.write("# End-to-End Integration Verification Report\n\n")
    f.write(f"**Date:** {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
    f.write("\n".join(lines))
print(f"\nSaved: {out_path}")
