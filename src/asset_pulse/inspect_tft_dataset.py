
import pandas as pd
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT_DIR / "data" / "processed" / "dataset.csv"

df = pd.read_csv(DATA_PATH)

print("\nDATASET SHAPE")
print(df.shape)

print("\nCOLUMN NAMES")
print(df.columns.tolist())

print("\nDATA TYPES")
print(df.dtypes)

print("\nFIRST 5 ROWS")
print(df.head())

print("\nLAST 5 ROWS")
print(df.tail())

print("\nMISSING VALUES")
print(df.isna().sum().sort_values(ascending=False))

print("\nDATE RANGE")
if "date" in df.columns:
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    print("Start:", df["date"].min())
    print("End:", df["date"].max())
    print("Duplicate dates:", df["date"].duplicated().sum())

print("\nTARGET COLUMNS")
print([c for c in df.columns if "target" in c.lower()])

print("\nFEATURE SUMMARY")
print(df.describe().T)
