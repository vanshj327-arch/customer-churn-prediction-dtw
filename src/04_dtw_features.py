"""
04_dtw_features.py
Builds Dynamic Time Warping (DTW) behavioural features.

Run from the project root (D:\\customer_churn_project):
    pip install tslearn            (once)
    python src\\04_dtw_features.py

Optional arguments (useful for the robustness analysis in the report):
    --weeks 26      length of each purchase sequence, in weeks
    --k 5           number of learned DTW prototype patterns
    --radius 4      Sakoe-Chiba warping window in weeks (max shift allowed)
    --suffix _k5    added to the output file names

How it works
  1. For every (customer, snapshot) row from step 3, build a sequence of
     weekly order counts for the WEEKS before the snapshot, then divide by the
     customer's own maximum so only the SHAPE of behaviour is kept.
  2. Learn K prototype shapes with DTW k-means using TRAINING rows only
     (so nothing from validation/test leaks in).
  3. For every row compute the DTW distance to each prototype, plus to two
     hand-made prototypes: "dormant" (all zeros) and "steady" (one order
     every week).
  4. Time the whole DTW extraction, so the report can answer the proposal's
     cost question.

Outputs
    data/snapshot_dataset_dtw{suffix}.parquet (or .csv)
    data/sequences{suffix}.npy
    results/dtw_timing{suffix}.json
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from tslearn.clustering import TimeSeriesKMeans
from tslearn.metrics import cdist_dtw

parser = argparse.ArgumentParser()
parser.add_argument("--weeks", type=int, default=26)
parser.add_argument("--k", type=int, default=5)
parser.add_argument("--radius", type=int, default=4)
parser.add_argument("--fit_sample", type=int, default=3000)
parser.add_argument("--suffix", type=str, default="")
args = parser.parse_args()

WEEKS, K, RADIUS = args.weeks, args.k, args.radius
SEED = 42
CLEAN = "data/transactions_clean"
SNAP = "data/snapshot_dataset"
OUT = f"data/snapshot_dataset_dtw{args.suffix}"

os.makedirs("results", exist_ok=True)

# ---------------------------- load data ---------------------------------
if os.path.exists(CLEAN + ".parquet"):
    df = pd.read_parquet(CLEAN + ".parquet")
else:
    df = pd.read_csv(CLEAN + ".csv", parse_dates=["InvoiceDate"])

if os.path.exists(SNAP + ".parquet"):
    data = pd.read_parquet(SNAP + ".parquet")
else:
    data = pd.read_csv(SNAP + ".csv", parse_dates=["snapshot"])

inv = (df.groupby(["CustomerID", "InvoiceNo"])["InvoiceDate"].min()
       .reset_index())
print(f"Rows to process: {len(data):,}  | orders: {len(inv):,}")
print(f"Settings: weeks={WEEKS}, k={K}, radius={RADIUS}")

t_total = time.perf_counter()

# ---------------------- 1. weekly purchase sequences --------------------
t0 = time.perf_counter()
X = np.zeros((len(data), WEEKS), dtype=np.float32)

for snap, rows in data.groupby("snapshot"):
    start = snap - pd.Timedelta(days=7 * WEEKS)
    sub = inv[(inv["InvoiceDate"] < snap) & (inv["InvoiceDate"] >= start)]

    # row position in the big array for each customer of this snapshot
    pos = pd.Series(rows.index.values, index=rows["CustomerID"].values)
    sub = sub[sub["CustomerID"].isin(pos.index)]

    weeks_ago = ((snap - sub["InvoiceDate"]).dt.days // 7).values
    col = (WEEKS - 1) - weeks_ago            # oldest week first, newest last
    row = pos.loc[sub["CustomerID"].values].values
    np.add.at(X, (row, col), 1)

# keep only the shape: divide by each customer's own max weekly count
mx = X.max(axis=1, keepdims=True)
X = np.divide(X, mx, out=np.zeros_like(X), where=mx > 0)
X3 = X[:, :, None]                            # tslearn wants (n, T, 1)
t_seq = time.perf_counter() - t0
print(f"Sequences built: {X.shape}  ({t_seq:.1f}s)")

# ---------------------- 2. learn prototypes (train only) ----------------
t0 = time.perf_counter()
train_idx = np.where((data["split"] == "train").values & (mx[:, 0] > 0))[0]
rng = np.random.default_rng(SEED)
if len(train_idx) > args.fit_sample:
    train_idx = rng.choice(train_idx, args.fit_sample, replace=False)

metric_params = {"global_constraint": "sakoe_chiba",
                 "sakoe_chiba_radius": RADIUS}
print(f"Fitting DTW k-means on {len(train_idx):,} training sequences "
      f"(this can take a few minutes)...")
km = TimeSeriesKMeans(n_clusters=K, metric="dtw", metric_params=metric_params,
                      max_iter=10, max_iter_barycenter=20, n_init=1,
                      random_state=SEED, n_jobs=-1)
km.fit(X3[train_idx])
centroids = km.cluster_centers_
t_fit = time.perf_counter() - t0
print(f"Prototypes learned ({t_fit:.1f}s)")

# ---------------------- 3. DTW distances for every row ------------------
t0 = time.perf_counter()
hand = np.stack([np.zeros(WEEKS), np.ones(WEEKS)])[:, :, None]  # dormant, steady
protos = np.concatenate([centroids, hand], axis=0)

print("Computing DTW distances for all rows...")
D = cdist_dtw(X3, protos, global_constraint="sakoe_chiba",
              sakoe_chiba_radius=RADIUS, n_jobs=-1)
t_dist = time.perf_counter() - t0
print(f"Distances computed ({t_dist:.1f}s)")

feat = pd.DataFrame(D[:, :K], columns=[f"dtw_c{i}" for i in range(K)],
                    index=data.index)
feat["dtw_to_dormant"] = D[:, K]
feat["dtw_to_steady"] = D[:, K + 1]
feat["dtw_min_dist"] = D[:, :K].min(axis=1)
feat["dtw_nearest_cluster"] = D[:, :K].argmin(axis=1)

t_total = time.perf_counter() - t_total

# ---------------------------- save --------------------------------------
out_df = pd.concat([data, feat], axis=1)
try:
    out_df.to_parquet(OUT + ".parquet", index=False)
    out = OUT + ".parquet"
except Exception:
    out_df.to_csv(OUT + ".csv", index=False)
    out = OUT + ".csv"

np.save(f"data/sequences{args.suffix}.npy", X)

timing = {"weeks": WEEKS, "k": K, "radius": RADIUS,
          "rows": int(len(data)),
          "sequence_building_s": round(t_seq, 2),
          "prototype_fitting_s": round(t_fit, 2),
          "distance_computation_s": round(t_dist, 2),
          "total_dtw_extraction_s": round(t_total, 2)}
with open(f"results/dtw_timing{args.suffix}.json", "w") as f:
    json.dump(timing, f, indent=2)

print(f"\nSaved -> {out}   shape = {out_df.shape}")
print("\nDTW TIMING (for the computational-cost analysis)")
for k_, v in timing.items():
    print(f"  {k_:<26} {v}")

print("\nDTW feature columns:", list(feat.columns))
print("\nCluster sizes (all rows):")
print(feat["dtw_nearest_cluster"].value_counts().sort_index().to_string())
print("\nDTW features completed!")
