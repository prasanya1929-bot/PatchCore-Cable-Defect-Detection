"""Run research tests and print results."""
import subprocess, sys, os
from pathlib import Path

HERE = Path(__file__).parent
os.environ["RESEARCH_CHECKPOINT"] = str(HERE.parent / "webapp/models/cable_patchcore_approx.ckpt")

r = subprocess.run(
    [sys.executable, "-m", "pytest",
     "backend/research_tests/test_research_app.py",
     "--tb=short", "-v", "--no-header"],
    capture_output=False,
    cwd=str(HERE)
)
sys.exit(r.returncode)
