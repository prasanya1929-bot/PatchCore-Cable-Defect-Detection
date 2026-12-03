"""
Orchestrator — waits for scoring to finish, then runs all downstream steps.
Run once and leave it: python experiments/appearance_shift_v1/run_pipeline.py

Steps chained automatically:
  1. Wait for shift_scores.csv  (score_all_conditions.py — already running)
  2. Wait for local_thresholds.csv  (local_threshold.py — already running)
  3. dataset_manifest.py        (already done — skip if exists)
  4. experiment_config_template.py
  5. compute_metrics.py
  6. make_figures.py
  7. quality_checks.py
  8. generate_report.py
"""
import subprocess, sys, time, os
from pathlib import Path

EXP = Path("experiments/appearance_shift_v1")
ROOT = Path(".")

def run(script, desc):
    print(f"\n{'='*55}")
    print(f"RUNNING: {desc}")
    print(f"{'='*55}", flush=True)
    result = subprocess.run(
        [sys.executable, str(EXP / script)],
        cwd=str(ROOT),
    )
    if result.returncode != 0:
        print(f"FAILED: {script} (exit code {result.returncode})")
        sys.exit(result.returncode)
    print(f"OK: {desc}", flush=True)

def wait_for(path, desc, poll_secs=60, timeout_mins=180):
    p = Path(path)
    deadline = time.time() + timeout_mins * 60
    while not p.exists():
        if time.time() > deadline:
            print(f"TIMEOUT waiting for {path}")
            sys.exit(1)
        elapsed = int((time.time() - (deadline - timeout_mins*60)) / 60)
        # Count chunks to show progress
        chunks = list((EXP/"scores").glob("*.csv"))
        lt_log = EXP/"local_threshold.log"
        lt_done = 0
        if lt_log.exists():
            lt_done = sum(1 for l in lt_log.read_text(errors='replace').splitlines()
                         if 'local_p99' in l)
        print(f"  [{elapsed}min] Waiting for {desc} ... "
              f"test={len(chunks)}/14  local_thresh={lt_done}/14",
              flush=True)
        time.sleep(poll_secs)
    print(f"  Found: {path}", flush=True)

print("ORCHESTRATOR STARTED", flush=True)
print(f"Watching: {EXP}", flush=True)

# Step 1 & 2 — wait for both background processes
print("\nWaiting for score_all_conditions.py ...", flush=True)
wait_for(EXP/"shift_scores.csv", "shift_scores.csv", poll_secs=120)

print("\nWaiting for local_threshold.py ...", flush=True)
wait_for(EXP/"local_thresholds.csv", "local_thresholds.csv", poll_secs=60)

# Steps 3-8
if not (EXP/"dataset_manifest.json").exists():
    run("dataset_manifest.py", "Dataset manifest")

if not (EXP/"experiment_config.json").exists():
    run("experiment_config_template.py", "Experiment config")

run("compute_metrics.py",  "Compute metrics (global/local/combined)")
run("make_figures.py",     "Generate figures")
run("quality_checks.py",   "Quality checks")
run("generate_report.py",  "Generate research report")

print("\n" + "="*55)
print("PIPELINE COMPLETE")
print("="*55)
print(f"Outputs in: {EXP}")
for f in sorted(EXP.rglob("*")):
    if f.is_file() and f.suffix in {".csv",".json",".md",".png"}:
        print(f"  {f.relative_to(EXP)}  ({f.stat().st_size//1024}KB)")
