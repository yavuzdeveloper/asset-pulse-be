
import pandas as pd
import numpy as np
from pathlib import Path

from pytorch_forecasting import TimeSeriesDataSet


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = (
    ROOT_DIR
    / "data"
    / "processed"
    / "tft_dataset.csv"
)


# --------------------------------------------------
# 2. CONFIGURATION
# --------------------------------------------------

MAX_ENCODER_LENGTH = 60
MAX_PREDICTION_LENGTH = 7

BATCH_SIZE = 32

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15


# --------------------------------------------------
# 3. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

df["date"] = pd.to_datetime(df["date"])

df = (
    df.sort_values("time_idx")
    .reset_index(drop=True)
)

df["series_id"] = df["series_id"].astype(str)

print("Total observations:", len(df))


# --------------------------------------------------
# 4. DEFINE FEATURES
# --------------------------------------------------

# Relative and percentage-based historical features.
# Absolute price-level features are excluded.

historical_features = [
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

unknown_reals = historical_features + ["target"]


# --------------------------------------------------
# 5. VALIDATE REQUIRED COLUMNS
# --------------------------------------------------

required_columns = [
    "date",
    "time_idx",
    "series_id",
    "close",
] + unknown_reals

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

if df[required_columns].isna().any().any():
    raise ValueError(
        "Missing values found in required columns."
    )

if not np.isfinite(
    df[unknown_reals].to_numpy(dtype=float)
).all():
    raise ValueError(
        "Non-finite values found in model features or target."
    )

if df["time_idx"].duplicated().any():
    raise ValueError(
        "Duplicate time_idx values found."
    )

if not df["time_idx"].diff().dropna().eq(1).all():
    raise ValueError(
        "time_idx must be continuous."
    )


# --------------------------------------------------
# 6. CHRONOLOGICAL SPLIT
# --------------------------------------------------

n = len(df)

train_end = int(n * TRAIN_RATIO) - 1

validation_end = (
    int(n * (TRAIN_RATIO + VALIDATION_RATIO)) - 1
)

validation_start = train_end + 1

test_start = validation_end + 1


print("\nTIME SPLIT")

print("Training:", 0, "to", train_end)

print(
    "Validation:",
    validation_start,
    "to",
    validation_end
)

print(
    "Test:",
    test_start,
    "to",
    n - 1
)


# --------------------------------------------------
# 7. TRAINING DATASET
# --------------------------------------------------

training_data = df[
    df["time_idx"] <= train_end
].copy()


training_dataset = TimeSeriesDataSet(
    training_data,

    time_idx="time_idx",

    target="target",

    group_ids=["series_id"],

    min_encoder_length=MAX_ENCODER_LENGTH,

    max_encoder_length=MAX_ENCODER_LENGTH,

    min_prediction_length=MAX_PREDICTION_LENGTH,

    max_prediction_length=MAX_PREDICTION_LENGTH,

    static_categoricals=["series_id"],

    time_varying_known_reals=[
        "time_idx"
    ],

    time_varying_unknown_reals=unknown_reals,

    target_normalizer=None,

    add_relative_time_idx=True,

    add_target_scales=False,

    add_encoder_length=True,

    allow_missing_timesteps=False,
)


# --------------------------------------------------
# 8. VALIDATION DATASET
# --------------------------------------------------

validation_data = df[
    df["time_idx"] <= validation_end
].copy()


validation_dataset = TimeSeriesDataSet.from_dataset(
    training_dataset,

    validation_data,

    min_prediction_idx=validation_start,

    stop_randomization=True,
)


# --------------------------------------------------
# 9. TEST DATASET
# --------------------------------------------------

test_dataset = TimeSeriesDataSet.from_dataset(
    training_dataset,

    df,

    min_prediction_idx=test_start,

    stop_randomization=True,
)


# --------------------------------------------------
# 10. CREATE DATALOADERS
# --------------------------------------------------

train_loader = training_dataset.to_dataloader(
    train=True,

    batch_size=BATCH_SIZE,

    num_workers=0,
)


validation_loader = validation_dataset.to_dataloader(
    train=False,

    batch_size=BATCH_SIZE,

    num_workers=0,
)


test_loader = test_dataset.to_dataloader(
    train=False,

    batch_size=BATCH_SIZE,

    num_workers=0,
)


# --------------------------------------------------
# 11. VERIFY DATASETS
# --------------------------------------------------

print("\nDATASET SIZES")

print(
    "Training windows:",
    len(training_dataset)
)

print(
    "Validation windows:",
    len(validation_dataset)
)

print(
    "Test windows:",
    len(test_dataset)
)


print("\nDATALOADER BATCH COUNTS")

print(
    "Training batches:",
    len(train_loader)
)

print(
    "Validation batches:",
    len(validation_loader)
)

print(
    "Test batches:",
    len(test_loader)
)


# --------------------------------------------------
# 12. FEATURE CONFIGURATION
# --------------------------------------------------

print("\nFEATURE CONFIGURATION")

print(
    "Known future variables:",
    ["time_idx"]
)

print(
    "Historical feature count:",
    len(historical_features)
)

print(
    "Historical variables:",
    unknown_reals
)

print(
    "Close used as model input:",
    False
)

print(
    "Target normalization:",
    "None"
)


# --------------------------------------------------
# 13. BATCH CHECK
# --------------------------------------------------

x, y = next(iter(train_loader))

print("\nBATCH CHECK")

print(
    "Encoder continuous shape:",
    x["encoder_cont"].shape
)

print(
    "Decoder continuous shape:",
    x["decoder_cont"].shape
)

print(
    "Target shape:",
    y[0].shape
)


# --------------------------------------------------
# 14. TARGET CHECK
# --------------------------------------------------

print("\nTARGET CHECK")

print(
    "Target mean:",
    round(df["target"].mean(), 6)
)

print(
    "Target standard deviation:",
    round(df["target"].std(), 6)
)

print(
    "Target minimum:",
    round(df["target"].min(), 6)
)

print(
    "Target maximum:",
    round(df["target"].max(), 6)
)


# --------------------------------------------------
# 15. FINAL STATUS
# --------------------------------------------------

print("\nTFT DATASET PREPARATION SUCCESSFUL")
