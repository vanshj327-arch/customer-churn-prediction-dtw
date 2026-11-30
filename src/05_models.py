"""
05_models.py
Trains and compares all models on the chronological split.

Run from the project root (D:\\customer_churn_project):
    python src\\05_models.py

Models
    1. Majority-class baseline
    2. Logistic Regression   (conventional features)   - ML baseline
    3. Random Forest         (conventional features)   - ML baseline
    4. XGBoost               (conventional features)   - main comparison
    5. XGBoost + DTW         (conventional + DTW)      - proposed model

Fair-comparison rules
  * Same train / validation / test splits for every model.
  * XGBoost models get the SAME hyper-parameter grid, chosen on the
    VALIDATION set only (macro-F1). The test set is used once, at the end.
  * Same class-balancing (balanced sample weights) for both XGBoost models.
  * Final XGBoost models are re-trained with 5 random seeds; mean and std
    are reported, plus a bootstrap test of the difference.

Outputs (results/)
    model_comparison.csv, per_class_metrics.csv, xgb_best_params.json,
    bootstrap_difference.json, confusion_matrices.png,
    feature_importance_xgb_dtw.csv/.png, test_predictions.csv
    and the trained models in models/
"""
import itertools
import json
import os
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

SEED = 42
SEEDS = [42, 43, 44, 45, 46]
CLASS_NAMES = ["Active", "At-risk", "Inactive"]
LABELS = [0, 1, 2]
NON_FEATURE_COLS = ["CustomerID", "snapshot", "split", "future_orders", "label"]

os.makedirs("results", exist_ok=True)
os.makedirs("models", exist_ok=True)

# ---------------------------- load data ---------------------------------
path = "data/snapshot_dataset_dtw"
data = (pd.read_parquet(path + ".parquet") if os.path.exists(path + ".parquet")
        else pd.read_csv(path + ".csv", parse_dates=["snapshot"]))

DTW_COLS = [c for c in data.columns if c.startswith("dtw_")]
CONV_COLS = [c for c in data.columns
             if c not in NON_FEATURE_COLS and c not in DTW_COLS]
ALL_COLS = CONV_COLS + DTW_COLS
print(f"Conventional features: {len(CONV_COLS)} | DTW features: {len(DTW_COLS)}")

tr = data[data["split"] == "train"].reset_index(drop=True)
va = data[data["split"] == "val"].reset_index(drop=True)
te = data[data["split"] == "test"].reset_index(drop=True)
ytr, yva, yte = tr["label"].values, va["label"].values, te["label"].values
print(f"train {len(tr):,} | val {len(va):,} | test {len(te):,}")

w_tr = compute_sample_weight("balanced", ytr)

with open("results/dtw_timing.json") as f:
    DTW_COST = json.load(f)["total_dtw_extraction_s"]


# ----------------------------- helpers ----------------------------------
def macro(y, p):
    return f1_score(y, p, average="macro", labels=LABELS, zero_division=0)


def fit_timed(model, X, y, **kw):
    t = time.perf_counter()
    model.fit(X, y, **kw)
    return time.perf_counter() - t


def predict_timed(model, X):
    t = time.perf_counter()
    p = model.predict(X)
    return p, time.perf_counter() - t


def make_xgb(params, seed):
    return XGBClassifier(objective="multi:softprob", tree_method="hist",
                         subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
                         eval_metric="mlogloss", random_state=seed, **params)


def tune_xgb(cols, name):
    grid = itertools.product([3, 5], [0.05, 0.1], [150, 300], [1, 5])
    best_f1, best_params = -1, None
    for md, lr, ne, mcw in grid:
        params = dict(max_depth=md, learning_rate=lr, n_estimators=ne,
                      min_child_weight=mcw)
        m = make_xgb(params, SEED)
        m.fit(tr[cols], ytr, sample_weight=w_tr)
        f = macro(yva, m.predict(va[cols]))
        if f > best_f1:
            best_f1, best_params = f, params
    print(f"  {name}: best validation macro-F1 = {best_f1:.4f}  {best_params}")
    return best_params


rows, per_class, preds, fitted = [], [], {}, {}


def record(name, model, cols, train_s, extra_s=0.0, seeds_f1=None,
           seeds_ba=None):
    p_va = model.predict(va[cols])
    p_te, inf_s = predict_timed(model, te[cols])
    preds[name], fitted[name] = p_te, model
    prec, rec, f1c, _ = precision_recall_fscore_support(
        yte, p_te, labels=LABELS, zero_division=0)
    for i, c in enumerate(CLASS_NAMES):
        per_class.append({"model": name, "class": c, "precision": prec[i],
                          "recall": rec[i], "f1": f1c[i]})
    rows.append({
        "model": name,
        "val_macro_f1": macro(yva, p_va),
        "test_macro_f1": (np.mean(seeds_f1) if seeds_f1 else macro(yte, p_te)),
        "test_macro_f1_std": (np.std(seeds_f1) if seeds_f1 else 0.0),
        "test_balanced_acc": (np.mean(seeds_ba) if seeds_ba
                              else balanced_accuracy_score(yte, p_te)),
        "train_time_s": train_s,
        "inference_time_s": inf_s,
        "feature_extraction_time_s": extra_s,
    })


# ----------------------- 1-3. baselines ---------------------------------
print("\nTraining baselines...")
m = DummyClassifier(strategy="most_frequent")
t = fit_timed(m, tr[CONV_COLS], ytr)
record("Majority class", m, CONV_COLS, t)

m = make_pipeline(FunctionTransformer(np.log1p), StandardScaler(),
                  LogisticRegression(max_iter=2000, class_weight="balanced"))
t = fit_timed(m, tr[CONV_COLS], ytr)
record("Logistic Regression", m, CONV_COLS, t)

m = RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                           class_weight="balanced_subsample", n_jobs=-1,
                           random_state=SEED)
t = fit_timed(m, tr[CONV_COLS], ytr)
record("Random Forest", m, CONV_COLS, t)

# ----------------------- 4-5. XGBoost models ----------------------------
print("\nTuning XGBoost on the validation set (same grid for both)...")
best = {"XGBoost": tune_xgb(CONV_COLS, "XGBoost"),
        "XGBoost + DTW": tune_xgb(ALL_COLS, "XGBoost + DTW")}
with open("results/xgb_best_params.json", "w") as f:
    json.dump(best, f, indent=2)

seed_preds = {}
for name, cols, extra in [("XGBoost", CONV_COLS, 0.0),
                          ("XGBoost + DTW", ALL_COLS, DTW_COST)]:
    f1s, bas, train_times, first = [], [], [], None
    for s in SEEDS:
        m = make_xgb(best[name], s)
        train_times.append(fit_timed(m, tr[cols], ytr, sample_weight=w_tr))
        p = m.predict(te[cols])
        f1s.append(macro(yte, p))
        bas.append(balanced_accuracy_score(yte, p))
        if first is None:
            first = m
            seed_preds[name] = p
    record(name, first, cols, float(np.mean(train_times)), extra,
           seeds_f1=f1s, seeds_ba=bas)
    print(f"  {name}: test macro-F1 over {len(SEEDS)} seeds = "
          f"{np.mean(f1s):.4f} +/- {np.std(f1s):.4f}")

# ------------- bootstrap test: does DTW help? ---------------------------
rng = np.random.default_rng(SEED)
pa, pb = preds["XGBoost"], preds["XGBoost + DTW"]
diffs = []
for _ in range(1000):
    idx = rng.integers(0, len(yte), len(yte))
    diffs.append(macro(yte[idx], pb[idx]) - macro(yte[idx], pa[idx]))
diffs = np.array(diffs)
boot = {"mean_diff_macro_f1 (DTW - conventional)": float(diffs.mean()),
        "ci95_low": float(np.percentile(diffs, 2.5)),
        "ci95_high": float(np.percentile(diffs, 97.5)),
        "share_of_resamples_where_DTW_not_better": float((diffs <= 0).mean())}
with open("results/bootstrap_difference.json", "w") as f:
    json.dump(boot, f, indent=2)

# ----------------------------- save results -----------------------------
comp = pd.DataFrame(rows)
comp.to_csv("results/model_comparison.csv", index=False)
pc = pd.DataFrame(per_class)
pc.to_csv("results/per_class_metrics.csv", index=False)

for name, model in fitted.items():
    joblib.dump(model, "models/" + name.replace(" + ", "_").replace(" ", "_")
                + ".joblib")

out = te[["CustomerID", "snapshot", "label", "future_orders"] + CONV_COLS[:6]].copy()
for name, p in preds.items():
    out["pred_" + name.replace(" + ", "_").replace(" ", "_")] = p
out.to_csv("results/test_predictions.csv", index=False)

# confusion matrices
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
for ax, (name, p) in zip(axes.ravel(), preds.items()):
    cm = confusion_matrix(yte, p, labels=LABELS, normalize="true")
    ax.imshow(cm, vmin=0, vmax=1, cmap="Blues")
    ax.set_title(name)
    ax.set_xticks(range(3)); ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticks(range(3)); ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                    color="white" if cm[i, j] > 0.5 else "black")
for ax in axes.ravel()[len(preds):]:
    ax.axis("off")
plt.suptitle("Row-normalised confusion matrices (test set)")
plt.tight_layout()
plt.savefig("results/confusion_matrices.png", dpi=150)
plt.close()

# feature importance of the proposed model
imp = pd.DataFrame({"feature": ALL_COLS,
                    "importance": fitted["XGBoost + DTW"].feature_importances_}
                   ).sort_values("importance", ascending=False)
imp["is_dtw"] = imp["feature"].isin(DTW_COLS)
imp.to_csv("results/feature_importance_xgb_dtw.csv", index=False)
top = imp.head(15).iloc[::-1]
plt.figure(figsize=(8, 6))
plt.barh(top["feature"], top["importance"],
         color=["tab:orange" if d else "tab:blue" for d in top["is_dtw"]])
plt.title("XGBoost + DTW: top 15 features (orange = DTW)")
plt.tight_layout()
plt.savefig("results/feature_importance_xgb_dtw.png", dpi=150)
plt.close()

# ----------------------------- print summary ----------------------------
pd.set_option("display.width", 200)
print("\nMODEL COMPARISON (test set)")
print(comp.round(4).to_string(index=False))
print("\nPER-CLASS F1 (test set)")
print(pc.pivot(index="model", columns="class", values="f1")
      .loc[comp["model"]].round(3).to_string())
print("\nBOOTSTRAP: XGBoost+DTW minus XGBoost (macro-F1)")
for k, v in boot.items():
    print(f"  {k}: {v:.4f}")
print("\nTop DTW features by importance:")
print(imp[imp["is_dtw"]].head(5).to_string(index=False))
print("\nModelling completed!")
