import pandas as pd
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT_DIR / "data" / "processed" / "dataset.csv"

df = pd.read_csv(DATA_PATH)

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

print("\nFIRST 10 ROWS - TARGET CHECK")

print(
    df[
        [
            "date",
            "close",
            "target_close_d1",
            "target_close_d2",
        ]
    ].head(10)
)

print("\nALIGNMENT CHECK")

next_day_close = df["close"].shift(-1)
second_day_close = df["close"].shift(-2)

print(
    "D1 matches next close:",
    (df["target_close_d1"] - next_day_close).abs().dropna().max()
)

print(
    "D2 matches second next close:",
    (df["target_close_d2"] - second_day_close).abs().dropna().max()
)

print("\nLAST 10 ROWS")

print(
    df[
        [
            "date",
            "close",
            "target_close_d1",
            "target_close_d2",
        ]
    ].tail(10)
)

df["next_close"] = df["close"].shift(-1)
df["d1_difference"] = (
    df["target_close_d1"] - df["next_close"]
).abs()

print("\nD1 MISMATCHES")
print(
    df.loc[
        df["d1_difference"] > 0.001,
        ["date", "close", "target_close_d1",
         "next_close", "d1_difference"]
    ].tail(15)
)

print("\nLAST 5 ROWS - FULL PRECISION")
print(
    df[
        ["date", "close", "target_close_d1", "next_close"]
    ].tail(5).to_string(index=False)
)