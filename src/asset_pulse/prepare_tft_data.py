
import pandas as pd
import numpy as np
from pathlib import Path

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT_DIR / "data" / "processed" / "dataset.csv"
OUTPUT_DIR = ROOT_DIR / "data" / "processed"
OUTPUT_PATH = OUTPUT_DIR / "tft_dataset.csv"


# --------------------------------------------------
# 2. CONFIGURATION
# --------------------------------------------------

ENCODER_LENGTH = 60
PREDICTION_LENGTH = 7

# Features used by the TFT model.
# Absolute price-level features are excluded.

FEATURES = [
    "high_rel",
    "low_rel",

    "return_1d",
    "return_5d",

    "ma_7_rel",
    "ma_14_rel",
    "ma_30_rel",

    "volatility_7",
    "rsi_14",

    "macd_rel",
    "macd_signal_rel",
    "macd_histogram_rel",

    "bb_upper_rel",
    "bb_lower_rel",
    "bb_width",

    "momentum_3",
    "momentum_5",
    "momentum_10",

    "daily_range_percent",
    "atr_14_rel",
]


# --------------------------------------------------
# 3. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

df["date"] = pd.to_datetime(df["date"])

df = (
    df.sort_values("date")
    .reset_index(drop=True)
)


# --------------------------------------------------
# 4. VALIDATE REQUIRED COLUMNS
# --------------------------------------------------

required_columns = [
    "date",
    "close",
    "high",
    "low",
    "ma_7",
    "ma_14",
    "ma_30",
    "return_1d",
    "return_5d",
    "volatility_7",
    "rsi_14",
    "macd",
    "macd_signal",
    "macd_histogram",
    "bb_upper",
    "bb_lower",
    "bb_width",
    "momentum_3",
    "momentum_5",
    "momentum_10",
    "daily_range_percent",
    "atr_14",
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )


# --------------------------------------------------
# 5. CREATE RELATIVE FEATURES
# --------------------------------------------------

# High and low relative to current close.

df["high_rel"] = (df["high"] / df["close"]) - 1
df["low_rel"] = (df["low"] / df["close"]) - 1


# Moving averages relative to current close.

df["ma_7_rel"] = (df["close"] / df["ma_7"]) - 1
df["ma_14_rel"] = (df["close"] / df["ma_14"]) - 1
df["ma_30_rel"] = (df["close"] / df["ma_30"]) - 1


# MACD indicators relative to current close.

df["macd_rel"] = df["macd"] / df["close"]
df["macd_signal_rel"] = df["macd_signal"] / df["close"]
df["macd_histogram_rel"] = df["macd_histogram"] / df["close"]


# Bollinger Bands relative to current close.

df["bb_upper_rel"] = (df["bb_upper"] / df["close"]) - 1
df["bb_lower_rel"] = (df["bb_lower"] / df["close"]) - 1


# ATR relative to current close.

df["atr_14_rel"] = df["atr_14"] / df["close"]


# --------------------------------------------------
# 6. CREATE TIME SERIES IDENTIFIERS
# --------------------------------------------------

df["series_id"] = "gold"


# --------------------------------------------------
# 7. CREATE RETURN TARGET
# --------------------------------------------------

# Predict daily percentage change instead of
# predicting the absolute gold price.

df["target"] = df["close"].pct_change()


# --------------------------------------------------
# 8. REMOVE FIRST ROW WITH MISSING TARGET
# --------------------------------------------------

df = (
    df.dropna(subset=["target"])
    .reset_index(drop=True)
)

df["time_idx"] = range(len(df))


# --------------------------------------------------
# 9. CHECK DATA QUALITY
# --------------------------------------------------

print("\nDATASET INFORMATION")

print("Rows:", len(df))
print("Features:", len(FEATURES))
print("Encoder length:", ENCODER_LENGTH)
print("Prediction length:", PREDICTION_LENGTH)

print("\nDATE RANGE")

print("Start:", df["date"].min())
print("End:", df["date"].max())


print("\nFEATURE CHECK")

feature_missing = df[FEATURES].isna().sum().sum()

print("Missing feature values:", feature_missing)


print("\nTARGET CHECK")

print("Missing target values:", df["target"].isna().sum())

print("\nTARGET STATISTICS")

print(df["target"].describe())


# --------------------------------------------------
# 10. VALIDATE DATA
# --------------------------------------------------

if feature_missing > 0:
    raise ValueError(
        "Missing values found in feature columns."
    )

if df["target"].isna().any():
    raise ValueError(
        "Missing values found in target column."
    )

if not np.isfinite(df[FEATURES].to_numpy()).all():
    raise ValueError(
        "Infinite or non-finite values found in features."
    )

if not np.isfinite(df["target"].to_numpy()).all():
    raise ValueError(
        "Infinite or non-finite values found in target."
    )


# --------------------------------------------------
# 11. SAVE PREPARED DATASET
# --------------------------------------------------

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(
    OUTPUT_PATH,
    index=False
)


# --------------------------------------------------
# 12. FINAL OUTPUT
# --------------------------------------------------

print("\nTFT DATASET SAVED")

print(OUTPUT_PATH)

print("\nMODEL FEATURES")

for feature in FEATURES:
    print("-", feature)

print("\nFIRST 5 ROWS")

print(
    df[
        [
            "date",
            "time_idx",
            "series_id",
            "close",
            "target",
        ] + FEATURES
    ].head()
)

print("\nLAST 5 ROWS")

print(
    df[
        [
            "date",
            "time_idx",
            "series_id",
            "close",
            "target",
        ]
    ].tail()
)

print("\nTFT DATA PREPARATION SUCCESSFUL")
