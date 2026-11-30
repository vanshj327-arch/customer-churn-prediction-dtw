"""
03_labels_features.py
Builds the 3-class inactivity labels and the conventional (RFM-style) features.

Run from the project root (D:\\customer_churn_project):
    python src\\03_labels_features.py

Design (prevents data leakage)
  * Several "snapshot" dates, spaced HORIZON days apart, going back from the end
    of the data.
  * For each snapshot T:
        features = only transactions BEFORE T
        label    = what the customer does in the NEXT HORIZON days (T to T+H)
  * Chronological split by snapshot:
        latest snapshot        -> test
        second latest snapshot -> validation
        all earlier snapshots  -> train
    Labels of every training snapshot are fully observed before the validation
    snapshot starts, so nothing from the future leaks into training.

Label classes (based on number of orders in the future window)
    0 = Active    (>= ACTIVE_MIN_ORDERS orders)
    1 = At-risk   (exactly 1 order)
    2 = Inactive  (0 orders)

Outputs
    data/snapshot_dataset.parquet (or .csv)
    results/class_distribution.csv

NOTE for the modelling script: columns in NON_FEATURE_COLS (including
'future_orders' and 'label') must NEVER be used as model inputs.
"""
import os
import numpy as np
import pandas as pd

# ----------------------- settings you can change -----------------------
HORIZON = 90              # days in the future window used to define the label
MIN_HISTORY_DAYS = 180    # a snapshot needs at least this much history
ACTIVE_MIN_ORDERS = 2     # orders in the window needed to count as "Active"
# ------------------------------------------------------------------------

CLEAN = "data/transactions_clean"
OUT = "data/snapshot_dataset"
NON_FEATURE_COLS = ["CustomerID", "snapshot", "split", "future_orders", "label"]

os.makedirs("results", exist_ok=True)

# ---------------------------- load clean data ---------------------------
if os.path.exists(CLEAN + ".parquet"):
    df = pd.read_parquet(CLEAN + ".parquet")
else:
    df = pd.read_csv(CLEAN + ".csv", parse_dates=["InvoiceDate"])
print(f"Loaded {len(df):,} clean rows, {df['CustomerID'].nunique():,} customers")

# Invoice-level table (one row per order) - much faster than line level
inv = (
    df.groupby(["CustomerID", "InvoiceNo"])
    .agg(InvoiceDate=("InvoiceDate", "min"),
         InvoiceValue=("LineTotal", "sum"),
         Items=("Quantity", "sum"))
    .reset_index()
    .sort_values(["CustomerID", "InvoiceDate"])
    .reset_index(drop=True)
)
print(f"Orders (invoices): {len(inv):,}")

is_uk = (df.groupby("CustomerID")["Country"]
         .agg(lambda s: s.mode().iloc[0]) == "United Kingdom").astype(int)

# ---------------------------- choose snapshots --------------------------
first = df["InvoiceDate"].min().normalize()
last = df["InvoiceDate"].max().normalize()

snaps = []
s = last - pd.Timedelta(days=HORIZON)
while s - first >= pd.Timedelta(days=MIN_HISTORY_DAYS):
    snaps.append(s)
    s -= pd.Timedelta(days=HORIZON)
snaps = sorted(snaps)
assert len(snaps) >= 3, "Not enough snapshots - reduce HORIZON or MIN_HISTORY_DAYS"

split_of = {snap: "train" for snap in snaps}
split_of[snaps[-2]] = "val"
split_of[snaps[-1]] = "test"

print("\nSnapshots:")
for snap in snaps:
    print(f"  {snap.date()}  window to {(snap + pd.Timedelta(days=HORIZON)).date()}"
          f"  -> {split_of[snap]}")


# ---------------------------- feature builder ---------------------------
def build_snapshot(snap):
    end = snap + pd.Timedelta(days=HORIZON)

    hist = inv[inv["InvoiceDate"] < snap].copy()
    fut = inv[(inv["InvoiceDate"] >= snap) & (inv["InvoiceDate"] < end)]
    assert hist["InvoiceDate"].max() < snap  # leakage guard

    hist["gap"] = (hist.groupby("CustomerID")["InvoiceDate"].diff()
                   .dt.total_seconds() / 86400)
    hist["days_ago"] = (snap - hist["InvoiceDate"]).dt.total_seconds() / 86400

    g = hist.groupby("CustomerID")
    f = pd.DataFrame({
        "recency_days": g["days_ago"].min(),
        "tenure_days": g["days_ago"].max(),
        "frequency": g.size(),
        "monetary": g["InvoiceValue"].sum(),
        "avg_order_value": g["InvoiceValue"].mean(),
        "max_order_value": g["InvoiceValue"].max(),
        "avg_items_per_order": g["Items"].mean(),
        "mean_gap_days": g["gap"].mean(),
        "std_gap_days": g["gap"].std(),
        "max_gap_days": g["gap"].max(),
    })

    for d in (30, 90, 180):
        r = hist[hist["days_ago"] <= d].groupby("CustomerID")
        f[f"orders_last_{d}d"] = r.size()
        f[f"spend_last_{d}d"] = r["InvoiceValue"].sum()

    lines = df[df["InvoiceDate"] < snap]
    f["n_unique_products"] = lines.groupby("CustomerID")["StockCode"].nunique()
    f["is_uk"] = is_uk

    # recency relative to the customer's usual buying rhythm
    f["recency_ratio"] = np.where(f["mean_gap_days"] > 0,
                                  f["recency_days"] / f["mean_gap_days"], 0)

    # single-order customers have no gaps -> 0
    for c in ["mean_gap_days", "std_gap_days", "max_gap_days"]:
        f[c] = f[c].fillna(0)
    fill0 = [c for c in f.columns if c.startswith(("orders_last", "spend_last"))]
    f[fill0] = f[fill0].fillna(0)

    # ---- label from the future window (NOT a feature) ----
    n_future = fut.groupby("CustomerID").size()
    f["future_orders"] = n_future.reindex(f.index).fillna(0).astype(int)
    f["label"] = np.select(
        [f["future_orders"] >= ACTIVE_MIN_ORDERS, f["future_orders"] == 1],
        [0, 1], default=2)

    f = f.reset_index()
    f["snapshot"] = snap
    f["split"] = split_of[snap]
    return f


parts = [build_snapshot(sn) for sn in snaps]
data = pd.concat(parts, ignore_index=True)

# ------------------------------ save ------------------------------------
try:
    data.to_parquet(OUT + ".parquet", index=False)
    out = OUT + ".parquet"
except Exception:
    data.to_csv(OUT + ".csv", index=False)
    out = OUT + ".csv"
print(f"\nSaved -> {out}   shape = {data.shape}")

# ------------------------- class distribution ---------------------------
names = {0: "Active", 1: "At-risk", 2: "Inactive"}
dist = (data.groupby(["split", "label"]).size().unstack(fill_value=0)
        .rename(columns=names))
dist["total"] = dist.sum(axis=1)
pct = (dist[list(names.values())].div(dist["total"], axis=0) * 100).round(1)
pct.columns = [f"{c} %" for c in pct.columns]
dist = dist.join(pct).loc[["train", "val", "test"]]
dist.to_csv("results/class_distribution.csv")

print("\nCLASS DISTRIBUTION BY SPLIT")
print(dist.to_string())

feature_cols = [c for c in data.columns if c not in NON_FEATURE_COLS]
print(f"\n{len(feature_cols)} conventional features:")
print(feature_cols)
print("\nLabels and features completed!")
