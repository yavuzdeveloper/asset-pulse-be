from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pytorch_forecasting import TemporalFusionTransformer

from build_tft_datasets import test_loader


# PATHS
ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT_DIR / "data" / "processed" / "tft_dataset.csv"

MODEL_DIR = ROOT_DIR / "models" / "tft_relative"

CHECKPOINT_PATH = (
    MODEL_DIR
    / "best-tft-relative-epoch=08-val_loss=0.009582.ckpt"
)

OUTPUT_PATH = MODEL_DIR / "test_predictions.csv"


# METRIC FUNCTIONS
def calculate_mae(actual, predicted):
    return np.mean(np.abs(actual - predicted))


def calculate_rmse(actual, predicted):
    return np.sqrt(np.mean((actual - predicted) ** 2))


# LOAD DATA
df = pd.read_csv(DATA_PATH)

df["date"] = pd.to_datetime(df["date"])

price_by_time = (
    df.set_index("time_idx")["close"]
    .sort_index()
)

date_by_time = (
    df.set_index("time_idx")["date"]
    .sort_index()
)


# LOAD MODEL
if not CHECKPOINT_PATH.exists():
    raise FileNotFoundError(
        f"Checkpoint not found: {CHECKPOINT_PATH}"
    )

model = TemporalFusionTransformer.load_from_checkpoint(
    CHECKPOINT_PATH,
    map_location="cpu",
)

model.eval()

print("\nTFT RELATIVE FEATURE MODEL LOADED")


# GENERATE PREDICTIONS
print("\nGENERATING TEST PREDICTIONS...")

result = model.predict(
    test_loader,
    mode="prediction",
    return_y=True,
    return_x=True,
)

predicted_returns = (
    result.output.detach()
    .cpu()
    .numpy()
)

actual_returns = (
    result.y[0].detach()
    .cpu()
    .numpy()
)

decoder_time_idx = (
    result.x["decoder_time_idx"]
    .detach()
    .cpu()
    .numpy()
)

print("\nPREDICTION SHAPES")
print("Predicted returns:", predicted_returns.shape)
print("Actual returns:", actual_returns.shape)
print("Decoder time index:", decoder_time_idx.shape)


# VALIDATE SHAPES
if predicted_returns.shape != actual_returns.shape:
    raise ValueError("Prediction and actual shapes do not match.")

if predicted_returns.shape != decoder_time_idx.shape:
    raise ValueError("Prediction and decoder index shapes do not match.")

if predicted_returns.ndim != 2 or predicted_returns.shape[1] != 7:
    raise ValueError("Expected predictions with 7 horizons.")

if not np.isfinite(predicted_returns).all():
    raise ValueError("Predictions contain non-finite values.")


# GET BASE PRICES
# First decoder index is the first future day.
# Therefore, base price is at decoder index - 1.

base_time_idx = decoder_time_idx[:, 0] - 1

base_prices = price_by_time.reindex(
    base_time_idx
).to_numpy()

if np.isnan(base_prices).any():
    raise ValueError("Could not find all base prices.")


# ACTUAL FUTURE CLOSING PRICES
actual_prices = price_by_time.reindex(
    decoder_time_idx.reshape(-1)
).to_numpy().reshape(decoder_time_idx.shape)

if np.isnan(actual_prices).any():
    raise ValueError("Could not find all actual future prices.")


# CONVERT PREDICTED RETURNS TO PRICES
# Each horizon compounds the predicted daily returns.

predicted_prices = (
    base_prices[:, np.newaxis]
    * np.cumprod(1 + predicted_returns, axis=1)
)


# BASELINE
# Assume the gold price remains equal to the last observed close.

baseline_prices = np.repeat(
    base_prices[:, np.newaxis],
    7,
    axis=1,
)


# RETURN METRICS
tft_return_mae = calculate_mae(
    actual_returns,
    predicted_returns,
)

zero_return_baseline = np.zeros_like(actual_returns)

baseline_return_mae = calculate_mae(
    actual_returns,
    zero_return_baseline,
)


# PRICE METRICS
tft_price_mae = calculate_mae(
    actual_prices,
    predicted_prices,
)

tft_price_rmse = calculate_rmse(
    actual_prices,
    predicted_prices,
)

baseline_price_mae = calculate_mae(
    actual_prices,
    baseline_prices,
)

baseline_price_rmse = calculate_rmse(
    actual_prices,
    baseline_prices,
)


# OVERALL RESULTS
print("\n" + "=" * 55)
print("TFT RELATIVE FEATURE - OVERALL TEST RESULTS")
print("=" * 55)

print("\nRETURN FORECASTING")
print(f"TFT return MAE:       {tft_return_mae:.6f}")
print(f"Zero-return MAE:      {baseline_return_mae:.6f}")

print("\nGOLD PRICE FORECASTING")
print(f"TFT price MAE:        {tft_price_mae:.4f}")
print(f"TFT price RMSE:       {tft_price_rmse:.4f}")

print(f"Baseline price MAE:   {baseline_price_mae:.4f}")
print(f"Baseline price RMSE:  {baseline_price_rmse:.4f}")


# PER-HORIZON RESULTS
print("\n" + "=" * 75)
print("PER-HORIZON PRICE RESULTS")
print("=" * 75)

horizon_results = []

for h in range(7):

    actual_h = actual_prices[:, h]
    predicted_h = predicted_prices[:, h]
    baseline_h = baseline_prices[:, h]

    tft_mae = calculate_mae(
        actual_h,
        predicted_h,
    )

    tft_rmse = calculate_rmse(
        actual_h,
        predicted_h,
    )

    baseline_mae = calculate_mae(
        actual_h,
        baseline_h,
    )

    baseline_rmse = calculate_rmse(
        actual_h,
        baseline_h,
    )

    horizon_results.append({
        "horizon": f"D+{h + 1}",
        "tft_mae": tft_mae,
        "tft_rmse": tft_rmse,
        "baseline_mae": baseline_mae,
        "baseline_rmse": baseline_rmse,
    })

    print(f"\nD+{h + 1}")
    print(f"TFT MAE:       {tft_mae:.4f}")
    print(f"TFT RMSE:      {tft_rmse:.4f}")
    print(f"Baseline MAE:  {baseline_mae:.4f}")
    print(f"Baseline RMSE: {baseline_rmse:.4f}")


# SAVE PREDICTIONS
records = []

for i in range(len(predicted_prices)):
    for h in range(7):

        future_idx = int(decoder_time_idx[i, h])
        origin_idx = int(base_time_idx[i])

        records.append({
            "forecast_origin_time_idx": origin_idx,
            "forecast_origin_date": date_by_time.loc[origin_idx],
            "forecast_horizon": h + 1,
            "target_time_idx": future_idx,
            "target_date": date_by_time.loc[future_idx],
            "base_close": base_prices[i],
            "actual_return": actual_returns[i, h],
            "predicted_return": predicted_returns[i, h],
            "actual_close": actual_prices[i, h],
            "predicted_close": predicted_prices[i, h],
            "baseline_close": baseline_prices[i, h],
        })

predictions_df = pd.DataFrame(records)

MODEL_DIR.mkdir(parents=True, exist_ok=True)

predictions_df.to_csv(
    OUTPUT_PATH,
    index=False,
)


# FINAL SUMMARY
print("\n" + "=" * 55)
print("EVALUATION COMPLETED")
print("=" * 55)

print(f"Forecast windows: {len(predicted_prices)}")
print(f"Total predictions: {len(predictions_df)}")
print(f"Saved predictions: {OUTPUT_PATH}")

print(
    "\nNote: Test windows overlap in their future dates. "
    "Metrics represent rolling-origin forecasts, so some "
    "actual dates appear in multiple forecast windows."
)