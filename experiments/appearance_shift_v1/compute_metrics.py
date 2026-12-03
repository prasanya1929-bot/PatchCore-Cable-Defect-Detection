"""
Compute global / local / combined metrics from shift_scores.csv
and local_thresholds.csv.

Global   : fixed P90/P99 from original calibration
Local    : condition-specific P90/P99 from local_thresholds.csv
Combined : flag DEFECT if global_score >= global_thresh OR local_score >= local_thresh
           (union rule — equivalent to: DEFECT if max(score/global_thresh, score/local_thresh) >= 1)
           Rationale: ensures detection at both operating points; accepts higher FPR
           relative to either alone in exchange for higher recall.
           Alternative (intersection) is also computed and reported.

Threshold comparison rule: score >= threshold  (same as app.py)
"""
import warnings; warnings.filterwarnings("ignore")
import sys, json
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score, confusion_matrix

EXP     = Path("experiments/appearance_shift_v1")
SCORES  = EXP / "shift_scores.csv"
LOCAL_T = EXP / "local_thresholds.csv"
BASE    = Path("results/cable_test_150_scores.csv")
OUT_SUM = EXP / "shift_summary.csv"
OUT_DEF = EXP / "shift_per_defect.csv"

assert SCORES.exists(),  f"MISSING: {SCORES} -- run score_all_conditions.py first"
assert LOCAL_T.exists(), f"MISSING: {LOCAL_T} -- run local_threshold.py first"
assert not OUT_SUM.exists(), f"CONFLICT: {OUT_SUM}"
assert not OUT_DEF.exists(), f"CONFLICT: {OUT_DEF}"

GLOBAL_P90 = 51.171347
GLOBAL_P99 = 55.906873

scores_df = pd.read_csv(SCORES)
local_df  = pd.read_csv(LOCAL_T).set_index("condition")
base_df   = pd.read_csv(BASE)

# Add baseline (original condition) from cable_test_150_scores.csv
orig_rows = base_df.copy()
orig_rows["condition"]     = "original"
orig_rows["kind"]          = "original"
orig_rows["factor"]        = 1.0
orig_rows["source_image"]  = orig_rows["image_path"]
orig_rows["source_id"]     = orig_rows["image_path"].apply(lambda p: Path(p).stem)
orig_rows = orig_rows.rename(columns={"defect_type":"defect_type","is_normal":"is_normal",
                                       "true_label":"true_label","anomaly_score":"anomaly_score"})
orig_rows = orig_rows[["condition","kind","factor","source_image","source_id",
                        "defect_type","is_normal","true_label","anomaly_score"]]

all_scores = pd.concat([orig_rows, scores_df], ignore_index=True)
assert all_scores["anomaly_score"].notna().all(), "NaN scores present"

# Also add baseline local threshold (same as global — original condition)
local_for_orig = pd.DataFrame([{
    "condition":"original","kind":"original","factor":1.0,
    "n_cal_images":45,
    "cal_mean": base_df[base_df["true_label"]==0]["anomaly_score"].mean(),
    "cal_std":  base_df[base_df["true_label"]==0]["anomaly_score"].std(),
    "cal_min":  base_df[base_df["true_label"]==0]["anomaly_score"].min(),
    "cal_max":  base_df[base_df["true_label"]==0]["anomaly_score"].max(),
    "local_p90": GLOBAL_P90,
    "local_p99": GLOBAL_P99,
}])
# For original condition, local == global (same calibration data)
local_all = pd.concat([local_for_orig,
                       pd.read_csv(LOCAL_T)], ignore_index=True).set_index("condition")

def metrics(y_true, y_scores, threshold):
    y_pred = (y_scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
    n_n = tn+fp; n_d = tp+fn
    auroc = roc_auc_score(y_true, y_scores) if len(np.unique(y_true)) > 1 else float("nan")
    prec  = tp/(tp+fp)   if (tp+fp) else float("nan")
    rec   = tp/n_d       if n_d     else float("nan")
    fpr   = fp/n_n       if n_n     else float("nan")
    spec  = tn/n_n       if n_n     else float("nan")
    f1    = 2*prec*rec/(prec+rec) if (prec+rec)>0 else float("nan")
    return dict(auroc=round(auroc,4), precision=round(prec,4),
                recall=round(rec,4), fpr=round(fpr,4),
                specificity=round(spec,4), f1=round(f1,4),
                TP=int(tp), FP=int(fp), TN=int(tn), FN=int(fn),
                n_normal=int(n_n), n_defect=int(n_d))

summary_rows = []
defect_rows  = []
DEFECT_TYPES = ["bent_wire","cable_swap","combined","cut_inner_insulation",
                "cut_outer_insulation","missing_cable","missing_wire","poke_insulation"]

for cond in all_scores["condition"].unique():
    sub  = all_scores[all_scores["condition"]==cond].copy()
    y_t  = sub["true_label"].values
    y_s  = sub["anomaly_score"].values
    lt90 = float(local_all.loc[cond, "local_p90"])
    lt99 = float(local_all.loc[cond, "local_p99"])
    kind   = sub["kind"].iloc[0]
    factor = float(sub["factor"].iloc[0])

    for thresh_name, g_thresh, l_thresh in [
        ("P90", GLOBAL_P90, lt90),
        ("P99", GLOBAL_P99, lt99),
    ]:
        # --- Global ---
        m_global = metrics(y_t, y_s, g_thresh)
        summary_rows.append({"condition":cond,"kind":kind,"factor":factor,
                              "method":"global","threshold_name":thresh_name,
                              "threshold":g_thresh,"local_threshold":l_thresh,
                              **m_global})

        # --- Local ---
        m_local = metrics(y_t, y_s, l_thresh)
        summary_rows.append({"condition":cond,"kind":kind,"factor":factor,
                              "method":"local","threshold_name":thresh_name,
                              "threshold":l_thresh,"local_threshold":l_thresh,
                              **m_local})

        # --- Combined (union: defect if score >= EITHER threshold) ---
        combined_thresh = min(g_thresh, l_thresh)  # union = lower of the two
        m_union = metrics(y_t, y_s, combined_thresh)
        summary_rows.append({"condition":cond,"kind":kind,"factor":factor,
                              "method":"combined_union","threshold_name":thresh_name,
                              "threshold":combined_thresh,"local_threshold":l_thresh,
                              **m_union})

        # --- Combined (intersection: defect if score >= BOTH thresholds) ---
        combined_thresh_int = max(g_thresh, l_thresh)  # intersection = higher
        m_inter = metrics(y_t, y_s, combined_thresh_int)
        summary_rows.append({"condition":cond,"kind":kind,"factor":factor,
                              "method":"combined_intersection","threshold_name":thresh_name,
                              "threshold":combined_thresh_int,"local_threshold":l_thresh,
                              **m_inter})

        # --- Per-defect recall ---
        for dt in DEFECT_TYPES:
            sub_d = sub[sub["defect_type"]==dt]
            if len(sub_d) == 0: continue
            y_d = sub_d["true_label"].values
            y_sd= sub_d["anomaly_score"].values
            for mname, thr in [("global",g_thresh),("local",l_thresh),
                                ("combined_union",min(g_thresh,l_thresh)),
                                ("combined_intersection",max(g_thresh,l_thresh))]:
                det = int((y_sd >= thr).sum())
                defect_rows.append({"condition":cond,"kind":kind,"factor":factor,
                                    "defect_type":dt,"method":mname,
                                    "threshold_name":thresh_name,"threshold":thr,
                                    "n":len(sub_d),"detected":det,
                                    "recall":round(det/len(sub_d),4)})

summary_df = pd.DataFrame(summary_rows)
defect_df  = pd.DataFrame(defect_rows)
summary_df.to_csv(OUT_SUM, index=False)
defect_df.to_csv(OUT_DEF,  index=False)

print(f"Summary rows: {len(summary_df)}")
print(f"Saved: {OUT_SUM}")
print(f"Saved: {OUT_DEF}")

# Quick sanity print
p99_global = summary_df[(summary_df["method"]=="global") &
                         (summary_df["threshold_name"]=="P99")].sort_values("condition")
print("\n=== Global P99 per condition ===")
print(p99_global[["condition","auroc","recall","fpr","f1"]].to_string(index=False))
