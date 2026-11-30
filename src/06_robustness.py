"""
06_robustness.py
Robustness analysis promised in the proposal.

Run from the project root (D:\\customer_churn_project):
    python src\\06_robustness.py

Part A - DTW parameter sensitivity
    Re-runs 04_dtw_features.py with different sequence length (weeks),
    number of prototypes (k) and warping window (radius), then compares
    XGBoost vs XGBoost+DTW on the test set for each setting.
    (Existing outputs are reused, so you can stop and restart safely.)

Part B - Inactivity-threshold sensitivity
    Re-labels the same snapshots with a different "Active" threshold
    (A orders in the 90-day window) and compares the two models again.
    Labels:  0 = Active (>= A orders), 1 = At-risk (1 .. A-1), 2 = Inactive (0)
    A = 2 is the original definition.

Both parts use the best XGBoost parameters found in step 05 (no re-tuning),
the same balanced sample weights, and 5 seeds per model.

Outputs (results/)
    robustness_dtw_settings.csv
    robustness_label_threshold.csv
    robustness_summary.png
"""
import json
import os
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

SEEDS = [42, 43, 44, 45, 46]
LABELS = [0, 1, 2]
NON_FEATURE_COLS = ["CustomerID", "snapshot", "split", "future_orders", "label"]

os.makedirs("results", exist_ok=True)

with open("results/xgb_best_params.json") as f:
    BEST = json.load(f)


def load(suffix):
    p = f"data/snapshot_dataset_dtw{suffix}"
    if os.path.exists(p + ".parquet"):
        return pd.read_parquet(p + ".parquet")
    return pd.read_csv(p + ".csv", parse_dates=["snapshot"])


def make_xgb(params, seed):
    return XGBClassifier(objective="multi:softprob", tree_method="hist",
                         subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
                         eval_metric="mlogloss", random_state=seed, **params)


def macro(y, p):
    return f1_score(y, p, average="macro", labels=LABELS, zero_division=0)


def compare(data, label_col="label"):
    """Train XGBoost vs XGBoost+DTW (5 seeds) and return summary numbers."""
    dtw_cols = [c for c in data.columns if c.startswith("dtw_")]
    conv_cols = [c for c in data.columns
                 if c not in NON_FEATURE_COLS and c not in dtw_cols
                 and c != label_col and c != "label_alt"]
    all_cols = conv_cols + dtw_cols

    tr = data[data["split"] == "train"]
    te = data[data["split"] == "test"]
    ytr, yte = tr[label_col].values, te[label_col].values
    w = compute_sample_weight("balanced", ytr)

    f_conv, f_dtw, b_conv, b_dtw = [], [], [], []
    for s in SEEDS:
        m = make_xgb(BEST["XGBoost"], s).fit(tr[conv_cols], ytr, sample_weight=w)
        p = m.predict(te[conv_cols])
        f_conv.append(macro(yte, p)); b_conv.append(balanced_accuracy_score(yte, p))
        m = make_xgb(BEST["XGBoost + DTW"], s).fit(tr[all_cols], ytr, sample_weight=w)
        p = m.predict(te[all_cols])
        f_dtw.append(macro(yte, p)); b_dtw.append(balanced_accuracy_score(yte, p))

    diff = np.array(f_dtw) - np.array(f_conv)   # paired by seed
    return {"xgb_macro_f1": np.mean(f_conv),
            "xgb_dtw_macro_f1": np.mean(f_dtw),
            "diff_macro_f1": diff.mean(),
            "diff_std_over_seeds": diff.std(),
            "xgb_bal_acc": np.mean(b_conv),
            "xgb_dtw_bal_acc": np.mean(b_dtw),
            "test_class_share_active_%": round(100 * (yte == 0).mean(), 1),
            "test_class_share_atrisk_%": round(100 * (yte == 1).mean(), 1),
            "test_class_share_inactive_%": round(100 * (yte == 2).mean(), 1)}


# ======================= Part A: DTW settings ===========================
configs = [  # (weeks, k, radius)
    (26, 5, 4),   # base setting used in step 05
    (26, 3, 4),
    (26, 8, 4),
    (26, 5, 2),
    (26, 5, 8),
    (13, 5, 4),
    (13, 5, 2),
]

rows_a = []
for weeks, k, r in configs:
    base = (weeks, k, r) == (26, 5, 4)
    suffix = "" if base else f"_w{weeks}_k{k}_r{r}"
    exists = (os.path.exists(f"data/snapshot_dataset_dtw{suffix}.parquet")
              or os.path.exists(f"data/snapshot_dataset_dtw{suffix}.csv"))
    if not exists:
        print(f"\n[A] Building DTW features: weeks={weeks}, k={k}, radius={r} "
              f"(about a minute)...")
        subprocess.run([sys.executable, os.path.join("src", "04_dtw_features.py"),
                        "--weeks", str(weeks), "--k", str(k),
                        "--radius", str(r), "--suffix", suffix],
                       check=True, capture_output=True)
    with open(f"results/dtw_timing{suffix}.json") as f:
        t_dtw = json.load(f)["total_dtw_extraction_s"]

    res = compare(load(suffix))
    res.update({"weeks": weeks, "k": k, "radius": r, "dtw_extraction_s": t_dtw})
    rows_a.append(res)
    print(f"[A] weeks={weeks:>2} k={k} radius={r}: "
          f"XGB {res['xgb_macro_f1']:.4f} | XGB+DTW {res['xgb_dtw_macro_f1']:.4f} "
          f"| diff {res['diff_macro_f1']:+.4f}")

cols_a = ["weeks", "k", "radius", "xgb_macro_f1", "xgb_dtw_macro_f1",
          "diff_macro_f1", "diff_std_over_seeds", "xgb_bal_acc",
          "xgb_dtw_bal_acc", "dtw_extraction_s"]
df_a = pd.DataFrame(rows_a)[cols_a]
df_a.to_csv("results/robustness_dtw_settings.csv", index=False)

# ===================== Part B: label thresholds =========================
base = load("")
rows_b = []
for A in (2, 3, 4):
    d = base.copy()
    n = d["future_orders"]
    d["label_alt"] = np.select([n == 0, n >= A], [2, 0], default=1)
    res = compare(d, label_col="label_alt")
    res["active_threshold_A"] = A
    rows_b.append(res)
    print(f"[B] Active >= {A} orders: "
          f"XGB {res['xgb_macro_f1']:.4f} | XGB+DTW {res['xgb_dtw_macro_f1']:.4f} "
          f"| diff {res['diff_macro_f1']:+.4f}")

cols_b = ["active_threshold_A", "xgb_macro_f1", "xgb_dtw_macro_f1",
          "diff_macro_f1", "diff_std_over_seeds", "xgb_bal_acc",
          "xgb_dtw_bal_acc", "test_class_share_active_%",
          "test_class_share_atrisk_%", "test_class_share_inactive_%"]
df_b = pd.DataFrame(rows_b)[cols_b]
df_b.to_csv("results/robustness_label_threshold.csv", index=False)

# ------------------------------- figure ---------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
labels_a = [f"w{r.weeks}\nk{r.k}\nr{r.radius}" for r in df_a.itertuples()]
axes[0].bar(labels_a, df_a["diff_macro_f1"], yerr=df_a["diff_std_over_seeds"],
            color="tab:orange", capsize=4)
axes[0].axhline(0, color="black", lw=1)
axes[0].set_title("A: DTW settings (weeks / prototypes / radius)")
axes[0].set_ylabel("Macro-F1 difference: XGBoost+DTW minus XGBoost")

labels_b = [f"Active >= {a}" for a in df_b["active_threshold_A"]]
axes[1].bar(labels_b, df_b["diff_macro_f1"], yerr=df_b["diff_std_over_seeds"],
            color="tab:blue", capsize=4)
axes[1].axhline(0, color="black", lw=1)
axes[1].set_title("B: Active-class threshold")
plt.suptitle("Robustness of the DTW effect (test set, mean +/- std over 5 seeds)")
plt.tight_layout()
plt.savefig("results/robustness_summary.png", dpi=150)
plt.close()

pd.set_option("display.width", 200)
print("\nPART A - DTW SETTINGS")
print(df_a.round(4).to_string(index=False))
print("\nPART B - ACTIVE THRESHOLD")
print(df_b.round(4).to_string(index=False))
print("\nRobustness analysis completed!")
