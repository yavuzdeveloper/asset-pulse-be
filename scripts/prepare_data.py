
import pandas as pd
import numpy as np

from pathlib import Path

# Project paths
ROOT_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = ROOT_DIR / "data" / "raw" / "gold_daily.csv"
OUTPUT_DIR = ROOT_DIR / "data" / "processed"
OUTPUT_FILE = OUTPUT_DIR / "dataset.csv"

HORIZONS = range(1, 8)

# Load historical data
df = pd.read_csv(INPUT_FILE)

# Convert date and sort
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

# Basic features
df["return_1d"] = df["close"].pct_change()
df["return_5d"] = df["close"].pct_change(5)

df["ma_7"] = df["close"].rolling(7).mean()
df["ma_14"] = df["close"].rolling(14).mean()
df["ma_30"] = df["close"].rolling(30).mean()

df["volatility_7"] = df["return_1d"].rolling(7).std()

# RSI (14)
delta = df["close"].diff()

gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)

avg_gain = gain.ewm(
    alpha=1 / 14,
    min_periods=14,
    adjust=False
).mean()

avg_loss = loss.ewm(
    alpha=1 / 14,
    min_periods=14,
    adjust=False
).mean()

rs = avg_gain / avg_loss.replace(0, np.nan)
df["rsi_14"] = 100 - (100 / (1 + rs))

# MACD
ema_12 = df["close"].ewm(
    span=12,
    adjust=False
).mean()

ema_26 = df["close"].ewm(
    span=26,
    adjust=False
).mean()

df["macd"] = ema_12 - ema_26

df["macd_signal"] = df["macd"].ewm(
    span=9,
    adjust=False
).mean()

df["macd_histogram"] = df["macd"] - df["macd_signal"]

# Bollinger Bands (20)
bb_middle = df["close"].rolling(20).mean()
bb_std = df["close"].rolling(20).std()

df["bb_upper"] = bb_middle + (2 * bb_std)
df["bb_lower"] = bb_middle - (2 * bb_std)

df["bb_width"] = (
    (df["bb_upper"] - df["bb_lower"]) / bb_middle
)

# Momentum
df["momentum_3"] = df["close"].pct_change(3)
df["momentum_5"] = df["close"].pct_change(5)
df["momentum_10"] = df["close"].pct_change(10)

# Daily range
df["daily_range"] = df["high"] - df["low"]

df["daily_range_percent"] = (
    df["daily_range"] / df["close"]
)

# ATR (14)
previous_close = df["close"].shift(1)

true_range = pd.concat(
    [
        df["high"] - df["low"],
        (df["high"] - previous_close).abs(),
        (df["low"] - previous_close).abs(),
    ],
    axis=1,
).max(axis=1)

df["atr_14"] = true_range.rolling(14).mean()

# All model features
FEATURES = [
    "close",
    "high",
    "low",
    "return_1d",
    "return_5d",
    "ma_7",
    "ma_14",
    "ma_30",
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
    "daily_range",
    "daily_range_percent",
    "atr_14",
]

TARGET_COLUMNS = []

# Create targets for the next 7 trading days
for horizon in HORIZONS:
    for metric in ["high", "low", "close"]:
        target_name = f"target_{metric}_d{horizon}"

        df[target_name] = df[metric].shift(-horizon)
        TARGET_COLUMNS.append(target_name)

        return_name = f"{target_name}_return"

        df[return_name] = (
            df[metric].shift(-horizon) / df["close"]
        ) - 1

        TARGET_COLUMNS.append(return_name)

# Legacy target names
df["target_high_return"] = df["target_high_d1_return"]
df["target_low_return"] = df["target_low_d1_return"]
df["target_close_return"] = df["target_close_d1_return"]

df["target_high"] = df["target_high_d1"]
df["target_low"] = df["target_low_d1"]
df["target_close"] = df["target_close_d1"]

# Remove rows without features or future targets
df = df.dropna(
    subset=FEATURES + TARGET_COLUMNS
).reset_index(drop=True)

# Save dataset
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_FILE, index=False)

print("Dataset prepared successfully!")
print("Shape:", df.shape)
print("Feature count:", len(FEATURES))
print("Trading horizons:", len(HORIZONS))

print("\nNew technical indicators:")
print(FEATURES[9:])

print("\nLatest target values:")

preview_columns = ["date"]

for metric in ["high", "low", "close"]:
    preview_columns.append(f"target_{metric}_d1")
    preview_columns.append(f"target_{metric}_d7")

print(df[preview_columns].tail())

print("\nSaved to:", OUTPUT_FILE)
