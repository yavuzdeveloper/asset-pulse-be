
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

# ============================================================
# PROJECT PATHS
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = ROOT_DIR / "data" / "processed" / "dataset.csv"
MODEL_DIR = ROOT_DIR / "models"

# ============================================================
# CONFIGURATION
# ============================================================

TARGET_COLUMN = "target_close_d1_return"
TARGET_PRICE_COLUMN = "target_close_d1"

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

TEST_SIZE = 0.20
RANDOM_STATE = 42

# ============================================================
# LOAD DATA
# ============================================================

print("Loading dataset...")

df = pd.read_csv(DATA_FILE)

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

print(f"Dataset shape: {df.shape}")
print(f"Feature count: {len(FEATURES)}")

# ============================================================
# CHRONOLOGICAL TRAIN / TEST SPLIT
# ============================================================

split_index = int(len(df) * (1 - TEST_SIZE))

# Purge one row because target is next trading day's return.
train_end = split_index - 1

X_train = df[FEATURES].iloc[:train_end]
X_test = df[FEATURES].iloc[split_index:]

y_train = df[TARGET_COLUMN].iloc[:train_end]
y_test = df[TARGET_PRICE_COLUMN].iloc[split_index:]

# Actual next-day close
actual_prices = y_test.to_numpy()

# Today's close
last_close = df["close"].iloc[split_index:].to_numpy()

print("\nData split:")
print(f"Training rows: {len(X_train)}")
print(f"Testing rows:  {len(X_test)}")
print(f"Test start:    {df['date'].iloc[split_index].date()}")
print(f"Test end:      {df['date'].iloc[-1].date()}")

# ============================================================
# BASELINE
# ============================================================

baseline_predictions = last_close

# ============================================================
# MODELS
# ============================================================

models = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=500,
        max_depth=5,
        min_samples_split=10,
        min_samples_leaf=5,
        max_features=0.8,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),

    "XGBoost": XGBRegressor(
        n_estimators=500,
        max_depth=3,
        learning_rate=0.02,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),
}

# ============================================================
# TRAIN AND EVALUATE
# ============================================================

results = []
trained_models = {}

print("\n" + "=" * 75)
print("MODEL TRAINING AND EVALUATION")
print("=" * 75)

for model_name, model in models.items():

    print(f"\nTraining {model_name}...")

    model.fit(X_train, y_train)

    # Predict next-day percentage return
    predicted_returns = model.predict(X_test)

    # Convert returns into prices
    predicted_prices = last_close * (1 + predicted_returns)

    # Metrics
    mae = mean_absolute_error(
        actual_prices,
        predicted_prices,
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual_prices,
            predicted_prices,
        )
    )

    r2 = r2_score(
        actual_prices,
        predicted_prices,
    )

    baseline_mae = mean_absolute_error(
        actual_prices,
        baseline_predictions,
    )

    improvement = (
        (baseline_mae - mae) / baseline_mae
    ) * 100

    # Directional accuracy
    actual_direction = np.sign(
        actual_prices - last_close
    )

    predicted_direction = np.sign(
        predicted_prices - last_close
    )

    directional_accuracy = np.mean(
        actual_direction == predicted_direction
    ) * 100

    print(f"MAE:                  {mae:.4f}")
    print(f"Baseline MAE:         {baseline_mae:.4f}")
    print(f"RMSE:                 {rmse:.4f}")
    print(f"R2:                   {r2:.4f}")
    print(f"Improvement:          {improvement:.2f}%")
    print(f"Directional Accuracy: {directional_accuracy:.2f}%")

    results.append({
        "Model": model_name,
        "MAE": mae,
        "Baseline MAE": baseline_mae,
        "Improvement %": improvement,
        "RMSE": rmse,
        "R2": r2,
        "Directional Accuracy %": directional_accuracy,
    })

    trained_models[model_name] = model

# ============================================================
# BASELINE RESULT
# ============================================================

results.append({
    "Model": "Naive (Last Close)",
    "MAE": baseline_mae,
    "Baseline MAE": baseline_mae,
    "Improvement %": 0.0,
    "RMSE": np.sqrt(
        mean_squared_error(
            actual_prices,
            baseline_predictions,
        )
    ),
    "R2": r2_score(
        actual_prices,
        baseline_predictions,
    ),
    "Directional Accuracy %": np.nan,
})

# ============================================================
# FINAL COMPARISON
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "MAE"
).reset_index(drop=True)

print("\n" + "=" * 100)
print("FINAL MODEL COMPARISON")
print("=" * 100)

print(
    results_df.round(4).to_string(index=False)
)

# ============================================================
# BEST MODEL
# ============================================================

best_model_name = results_df.iloc[0]["Model"]

print("\nBest model:", best_model_name)

if best_model_name == "Naive (Last Close)":
    print("Baseline is still better than all ML models.")
else:
    best_mae = results_df.iloc[0]["MAE"]

    print(
        f"Best model improves MAE by "
        f"{(baseline_mae - best_mae) / baseline_mae * 100:.2f}% "
        f"compared with baseline."
    )

# ============================================================
# SAVE RESULTS
# ============================================================

MODEL_DIR.mkdir(parents=True, exist_ok=True)

results_file = MODEL_DIR / "model_comparison_results.csv"

results_df.to_csv(
    results_file,
    index=False,
)

print(f"\nResults saved: {results_file}")

# Save the best ML model only if it beats baseline
if best_model_name != "Naive (Last Close)":

    best_model = trained_models[best_model_name]

    model_filename = (
        best_model_name.lower().replace(" ", "_")
        + "_close_d1_comparison.joblib"
    )

    model_path = MODEL_DIR / model_filename

    joblib.dump(best_model, model_path)

    print(f"Best model saved: {model_path}")

else:
    print("\nNo ML model saved because baseline performed best.")

print("\nComparison completed!")
