"""
02_preprocess.py
Cleans the UCI Online Retail II transactions and saves a fast-loading copy.

Run from the project root (D:\\customer_churn_project):
    python src\\02_preprocess.py

Outputs
    data/transactions_clean.parquet   (or .csv if pyarrow is not installed)
    results/cleaning_report.csv       (rows removed at each step)
"""
import os
import pandas as pd

RAW_PATH = "data/online_retail_II.xlsx"
CLEAN_PATH = "data/transactions_clean"
REPORT_PATH = "results/cleaning_report.csv"

os.makedirs("data", exist_ok=True)
os.makedirs("results", exist_ok=True)

# ------------------------------------------------------------------
# 1. Load both sheets (2009-2010 and 2010-2011)
# ------------------------------------------------------------------
print("Loading raw Excel file (takes 1-3 minutes)...")
sheets = pd.read_excel(RAW_PATH, sheet_name=None)  # reads every sheet
df = pd.concat(sheets.values(), ignore_index=True)

df = df.rename(columns={
    "Invoice": "InvoiceNo",
    "Price": "UnitPrice",
    "Customer ID": "CustomerID",
})

report = []


def log(step, before, after):
    removed = before - after
    pct = 100 * removed / before if before else 0
    report.append({"step": step, "rows_before": before,
                   "rows_after": after, "rows_removed": removed,
                   "pct_removed": round(pct, 2)})
    print(f"{step:<45} removed {removed:>9,}  ({pct:5.2f}%)  -> {after:,} left")


report.append({"step": "raw data", "rows_before": len(df),
               "rows_after": len(df), "rows_removed": 0, "pct_removed": 0})
print(f"Raw rows: {len(df):,}")

# ------------------------------------------------------------------
# 2. Drop rows with no customer ID (cannot build customer-level data)
# ------------------------------------------------------------------
n = len(df)
df = df.dropna(subset=["CustomerID"])
df["CustomerID"] = df["CustomerID"].astype(int)
log("Drop missing CustomerID", n, len(df))

# ------------------------------------------------------------------
# 3. Remove cancellations / returns (invoice numbers starting with 'C')
#    Kept in a separate frame in case we want a returns feature later.
# ------------------------------------------------------------------
df["InvoiceNo"] = df["InvoiceNo"].astype(str)
is_cancel = df["InvoiceNo"].str.upper().str.startswith("C")
cancellations = df[is_cancel].copy()
n = len(df)
df = df[~is_cancel]
log("Remove cancellation invoices (C...)", n, len(df))

# ------------------------------------------------------------------
# 4. Remove non-positive quantity or price
# ------------------------------------------------------------------
n = len(df)
df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
log("Remove Quantity <= 0 or UnitPrice <= 0", n, len(df))

# ------------------------------------------------------------------
# 5. Remove non-product stock codes (postage, fees, adjustments, ...)
# ------------------------------------------------------------------
df["StockCode"] = df["StockCode"].astype(str)
non_product = (
    r"^(POST|D|M|DOT|CRUK|C2|BANK CHARGES|ADJUST2?|AMAZONFEE|S|B|"
    r"TEST\d*|PADS|SAMPLES|GIFT.*)$"
)
n = len(df)
df = df[~df["StockCode"].str.upper().str.match(non_product)]
log("Remove non-product stock codes", n, len(df))

# ------------------------------------------------------------------
# 6. Remove exact duplicate rows
# ------------------------------------------------------------------
n = len(df)
df = df.drop_duplicates()
log("Remove exact duplicate rows", n, len(df))

# ------------------------------------------------------------------
# 7. Derived columns and tidy-up
# ------------------------------------------------------------------
df["LineTotal"] = df["Quantity"] * df["UnitPrice"]
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
df["Description"] = df["Description"].fillna("").str.strip()
df = df.sort_values(["CustomerID", "InvoiceDate"]).reset_index(drop=True)

# ------------------------------------------------------------------
# 8. Save
# ------------------------------------------------------------------
try:
    out = CLEAN_PATH + ".parquet"
    df.to_parquet(out, index=False)
except Exception:
    out = CLEAN_PATH + ".csv"
    df.to_csv(out, index=False)
print(f"\nSaved clean transactions -> {out}")

cancellations.to_csv("data/cancellations.csv", index=False)
pd.DataFrame(report).to_csv(REPORT_PATH, index=False)

print("\nCLEAN DATA SUMMARY")
print("Rows              :", f"{len(df):,}")
print("Unique customers  :", f"{df['CustomerID'].nunique():,}")
print("Unique invoices   :", f"{df['InvoiceNo'].nunique():,}")
print("Date range        :", df["InvoiceDate"].min(), "->", df["InvoiceDate"].max())
print("Total revenue     :", f"{df['LineTotal'].sum():,.2f}")
print("\nPreprocessing completed!")
