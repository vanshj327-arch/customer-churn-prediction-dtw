
import pandas as pd
import os

# Dataset location
file_path = "data/online_retail_II.xlsx"

print("Loading Online Retail II dataset...")

# Read both Excel sheets
sheet_1 = pd.read_excel(file_path, sheet_name=0)
sheet_2 = pd.read_excel(file_path, sheet_name=1)

# Combine both years
df = pd.concat([sheet_1, sheet_2], ignore_index=True)

print("\nDATASET SHAPE:")
print(df.shape)

print("\nFIRST 5 ROWS:")
print(df.head())

print("\nCOLUMN NAMES:")
print(df.columns.tolist())

print("\nMISSING VALUES:")
print(df.isnull().sum())

print("\nDATA TYPES:")
print(df.dtypes)

print("\nDATE RANGE:")
print(df["InvoiceDate"].min())
print(df["InvoiceDate"].max())

# Save initial inspection
df.head(1000).to_csv(
    "results/dataset_sample.csv",
    index=False
)

print("\nDataset inspection completed!")
