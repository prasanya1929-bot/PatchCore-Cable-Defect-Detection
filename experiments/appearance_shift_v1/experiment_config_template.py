"""Save experiment configuration JSON (run once scores and thresholds are ready)."""
import json, pandas as pd
from pathlib import Path

EXP = Path("experiments/appearance_shift_v1")
lt  = pd.read_csv(EXP/"local_thresholds.csv")

config = {
    "experiment": "cable_appearance_shift_global_local_combined",
    "description": (
        "Evaluates PatchCore cable anomaly detection under 14 synthetic appearance "
        "conditions (7 brightness + 7 contrast factors) using three thresholding "
        "strategies: global, local (condition-specific), and combined."
    ),
    "model": {
        "checkpoint": "cable_patchcore_approx.ckpt",
        "architecture": "Patchcore(backbone=wide_resnet50_2, layers=[layer2,layer3], "
                        "coreset_ratio=0.1, num_neighbors=9)",
        "memory_bank_shape": [4582, 1536],
    },
    "pipeline": (
        "PIL.ImageEnhance -> np.asarray/255 -> CHW tensor -> model.model(tensor). "
        "No pre_processor, no ImageNet normalize, no resize. "
        "Exact match of Untitled1.ipynb cell 44."
    ),
    "dataset": {
        "test_images": 150,
        "normal": 58,
        "defective": 92,
        "defect_types": ["bent_wire","cable_swap","combined","cut_inner_insulation",
                         "cut_outer_insulation","missing_cable","missing_wire","poke_insulation"],
    },
    "conditions": {
        "brightness": [0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6],
        "contrast":   [0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6],
        "transform": "PIL.ImageEnhance.Brightness / Contrast applied independently",
        "factor_1.0": "pixel-identical to original (verified, max diff < 0.01)",
    },
    "thresholding": {
        "global": {
            "P90": 51.171347,
            "P99": 55.906873,
            "source": "45 held-out cable/train/good images, verified pipeline",
        },
        "local": {
            "definition": (
                "Condition-specific threshold: 45 calibration images transformed "
                "with the same appearance factor, then scored. P90/P99 of those scores."
            ),
            "calibration_images": 45,
            "conditions": lt.set_index("condition")[["local_p90","local_p99"]].to_dict("index"),
        },
        "combined_union": {
            "rule": "DEFECT if score >= min(global_thresh, local_thresh)",
            "interpretation": "Flag as defect if either threshold is exceeded",
        },
        "combined_intersection": {
            "rule": "DEFECT if score >= max(global_thresh, local_thresh)",
            "interpretation": "Flag as defect only if both thresholds are exceeded",
        },
        "threshold_comparison_rule": "score >= threshold  (same as webapp/backend/app.py)",
        "test_images_NOT_used_for_threshold_selection": True,
    },
    "data_leakage_checks": {
        "memory_bank_from_train_only": True,
        "calibration_from_held_out_train_normals_only": True,
        "test_images_not_in_training_or_calibration": True,
        "factor_selection_independent_of_test_labels": True,
    },
}

out = EXP / "experiment_config.json"
with open(out, "w") as f:
    json.dump(config, f, indent=2)
print(f"Saved: {out}")
