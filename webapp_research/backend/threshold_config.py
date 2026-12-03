"""
threshold_config.py
====================
Loads all 12 universal threshold values and their confidence intervals
from the verified research CSV files.  Fails loudly if any source file is
missing or inconsistent.

Source files (read-only):
  ROOT/experiments/universal_camera_threshold/A_universal_thresholds.csv
  ROOT/experiments/threshold_audit/results/audit_B_exact_thresholds.csv
  ROOT/experiments/threshold_audit/results/audit_ci_analysis_A.csv
  ROOT/experiments/threshold_audit/results/audit_ci_analysis_B_exact.csv

No values are hard-coded here.  Every threshold and CI value comes from the
files produced by the verified research pipeline.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import NamedTuple

import pandas as pd

# Workspace root is two levels above this file (webapp_research/backend/ → root)
ROOT = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------------------
# Source file paths
# ---------------------------------------------------------------------------
_PATH_A   = ROOT / "experiments/universal_camera_threshold/A_universal_thresholds.csv"
_PATH_B   = ROOT / "experiments/threshold_audit/results/audit_B_exact_thresholds.csv"
_PATH_CI_A= ROOT / "experiments/threshold_audit/results/audit_ci_analysis_A.csv"
_PATH_CI_B= ROOT / "experiments/threshold_audit/results/audit_ci_analysis_B_exact.csv"

# ---------------------------------------------------------------------------
# Expected methods and structure
# ---------------------------------------------------------------------------
EXPECTED_METHODS = [
    "1_GlobalOnly", "2_ArithMean", "3_Median",
    "4_Minimax", "5_PooledConformal", "6_CrossCondWeighted",
]
EXPECTED_PERCENTILES = ["P90", "P99"]
SCOPES = ["rotation_only", "all_25"]

METHOD_DISPLAY = {
    "1_GlobalOnly":        "Global (M1)",
    "2_ArithMean":         "Arithmetic Mean (M2)",
    "3_Median":            "Median (M3)",
    "4_Minimax":           "Minimax (M4)",
    "5_PooledConformal":   "Pooled Conformal (M5)",
    "6_CrossCondWeighted": "Cross-Condition Weighted (M6)",
}

METHOD_DESCRIPTION = {
    "1_GlobalOnly":
        "Fixed threshold calibrated on 45 unaugmented normal images. "
        "Best overall recall. Recommended for rotation and unknown conditions.",
    "2_ArithMean":
        "Arithmetic mean of per-condition local P90/P99 thresholds "
        "(global + non-identity condition locals). Simple average.",
    "3_Median":
        "Median of per-condition local thresholds. Robust to extreme conditions. "
        "Competitive with Global on brightness+contrast.",
    "4_Minimax":
        "Maximum of all local thresholds — the most conservative choice. "
        "Minimises FPR at the cost of recall.",
    "5_PooledConformal":
        "Finite-sample conformal quantile pooled across all conditions "
        "(n=45 source images). Empirical estimate, not a per-condition guarantee.",
    "6_CrossCondWeighted":
        "Per-type conformal thresholds fused by inverse bootstrap variance. "
        "Distinct from M5 only when multiple variation types are present.",
}

RECOMMENDATION = {
    # (context, percentile) -> method_id
    "original": "1_GlobalOnly",
    "rotation": "1_GlobalOnly",
    "brightness": "3_Median",
    "contrast":   "3_Median",
    "brightness_contrast": "3_Median",
    "unknown": "1_GlobalOnly",
}

RECOMMENDATION_RATIONALE = {
    "original":
        "Global P90 is the verified baseline. No variation-specific recalibration needed.",
    "rotation":
        "Global P90 (F1=0.831) outperforms Bootstrap-Combined (F1=0.514) and "
        "Local (F1=0.186) on all 11 cropped rotation conditions. "
        "Use with border-crop preprocessing.",
    "brightness":
        "Bootstrap-Combined (M6 or Median/M3) reduces FPR vs Global while maintaining "
        "recall better than Local on 7 brightness conditions. "
        "Global is a close second and simpler.",
    "contrast":
        "All three methods are within 0.002 F1 on contrast. "
        "Global is simplest; Median reduces FPR by ~3 pp with minimal recall cost.",
    "brightness_contrast":
        "Median (M3) provides the best recall/FPR balance across 14 combined "
        "brightness+contrast conditions (F1=0.805, FPR=0.159 vs Global FPR=0.202).",
    "unknown":
        "Global P90 provides the best overall recall (0.789) and F1 (0.818) "
        "across all 25 conditions. Use when variation type is not known.",
}

# ---------------------------------------------------------------------------
# Threshold entry
# ---------------------------------------------------------------------------
class ThresholdEntry(NamedTuple):
    method:         str    # e.g. "1_GlobalOnly"
    percentile:     str    # "P90" or "P99"
    scope:          str    # "rotation_only" or "all_25"
    value:          float
    ci_lo:          float | None   # 95% bootstrap CI lower bound (or None)
    ci_hi:          float | None   # 95% bootstrap CI upper bound (or None)
    ci_width:       float | None
    ci_note:        str            # explanation of CI source / caveats
    source_file:    str


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------
def _require_file(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Required research file missing: {path}\n"
            "Run the research pipeline before starting the app."
        )
    return pd.read_csv(path)


def load_thresholds() -> dict[tuple[str, str, str], ThresholdEntry]:
    """
    Returns dict keyed by (method, percentile, scope) -> ThresholdEntry.
    Raises ValueError/FileNotFoundError with clear messages on any problem.
    """
    df_a    = _require_file(_PATH_A)
    df_b    = _require_file(_PATH_B)
    ci_a_df = _require_file(_PATH_CI_A)
    ci_b_df = _require_file(_PATH_CI_B)

    # Validate columns
    for df, name, thresh_col in [
        (df_a, "A_universal_thresholds", "threshold"),
        (df_b, "audit_B_exact_thresholds", "threshold_exact"),
    ]:
        for col in ("method", "percentile", thresh_col):
            if col not in df.columns:
                raise ValueError(f"Column '{col}' missing from {name}")
        found_methods = set(df["method"].unique())
        missing = set(EXPECTED_METHODS) - found_methods
        if missing:
            raise ValueError(f"Methods missing from {name}: {missing}")

    # Build CI lookup: (scope, method, percentile) -> (lo, hi, width)
    ci_lookup: dict[tuple[str, str, str], tuple] = {}
    for ci_df, scope_key in [(ci_a_df, "rotation_only"), (ci_b_df, "all_25")]:
        for _, row in ci_df.iterrows():
            # ci_a has analysis column; ci_b has analysis column too
            m   = str(row["method"])
            pct = str(row["percentile"])
            lo  = row.get("ci_lo_2pct5")
            hi  = row.get("ci_hi_97pct5")
            w   = row.get("ci_width")
            # Treat pandas NaN as None
            import math as _math
            lo  = None if (lo is None or (isinstance(lo, float) and _math.isnan(lo))) else float(lo)
            hi  = None if (hi is None or (isinstance(hi, float) and _math.isnan(hi))) else float(hi)
            w   = None if (w  is None or (isinstance(w,  float) and _math.isnan(w)))  else float(w)
            ci_lookup[(scope_key, m, pct)] = (lo, hi, w)

    entries: dict[tuple[str, str, str], ThresholdEntry] = {}

    # Rotation-only scope (Analysis A)
    for _, row in df_a.iterrows():
        m    = str(row["method"])
        pct  = str(row["percentile"])
        val  = float(row["threshold"])
        ci   = ci_lookup.get(("rotation_only", m, pct), (None, None, None))
        note = (
            "95% grouped bootstrap CI (5000 resamples of 45 calibration image IDs). "
            "Quantifies uncertainty in threshold estimate from finite calibration set. "
            "Not a per-condition coverage guarantee."
            if ci[0] is not None else
            "No CI available — fixed value independent of calibration sample."
        )
        entries[(m, pct, "rotation_only")] = ThresholdEntry(
            method=m, percentile=pct, scope="rotation_only",
            value=val, ci_lo=ci[0], ci_hi=ci[1], ci_width=ci[2],
            ci_note=note, source_file=_PATH_A.name,
        )

    # All-25 scope (Analysis B-exact)
    for _, row in df_b.iterrows():
        m    = str(row["method"])
        pct  = str(row["percentile"])
        val  = float(row["threshold_exact"])
        ci   = ci_lookup.get(("all_25", m, pct), (None, None, None))
        note = (
            "95% grouped bootstrap CI (5000 resamples of 45 calibration image IDs). "
            "Exact contrast calibration scores used (not approximated)."
            if ci[0] is not None else
            "No CI available — fixed value independent of calibration sample."
        )
        entries[(m, pct, "all_25")] = ThresholdEntry(
            method=m, percentile=pct, scope="all_25",
            value=val, ci_lo=ci[0], ci_hi=ci[1], ci_width=ci[2],
            ci_note=note, source_file=_PATH_B.name,
        )

    # Validate all 24 expected entries are present
    expected_keys = {
        (m, p, s)
        for m in EXPECTED_METHODS
        for p in EXPECTED_PERCENTILES
        for s in SCOPES
    }
    missing_keys = expected_keys - set(entries.keys())
    if missing_keys:
        raise ValueError(f"Threshold entries missing after loading: {sorted(missing_keys)}")

    return entries


# Singleton — loaded once at import time, fail fast
_THRESHOLDS: dict[tuple[str, str, str], ThresholdEntry] | None = None
_LOAD_ERROR: str | None = None

def get_thresholds() -> dict[tuple[str, str, str], ThresholdEntry]:
    global _THRESHOLDS, _LOAD_ERROR
    if _THRESHOLDS is None:
        try:
            _THRESHOLDS = load_thresholds()
        except Exception as exc:
            _LOAD_ERROR = str(exc)
            raise
    return _THRESHOLDS


def get_load_error() -> str | None:
    return _LOAD_ERROR


def get_entry(method: str, percentile: str, scope: str) -> ThresholdEntry:
    return get_thresholds()[(method, percentile, scope)]


def threshold_value(method: str, percentile: str, scope: str) -> float:
    return get_entry(method, percentile, scope).value


def all_as_dict() -> dict:
    """Return all entries as a JSON-serialisable dict for /thresholds endpoint."""
    result = {}
    for (m, p, s), e in get_thresholds().items():
        key = f"{m}__{p}__{s}"
        result[key] = {
            "method": m,
            "method_display": METHOD_DISPLAY.get(m, m),
            "method_description": METHOD_DESCRIPTION.get(m, ""),
            "percentile": p,
            "scope": s,
            "value": e.value,
            "ci_lo": e.ci_lo,
            "ci_hi": e.ci_hi,
            "ci_width": e.ci_width,
            "ci_note": e.ci_note,
            "source_file": e.source_file,
        }
    return result
