
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT_DIR / "data" / "processed" / "dataset.csv"
MODEL_DIR = ROOT_DIR / "models"

FEATURES = [
    "close", "high", "low",
    "return_1d", "return_5d",
    "ma_7", "ma_14", "ma_30",
    "volatility_7",
    "rsi_14", "macd", "macd_signal", "macd_histogram",
    "bb_upper", "bb_lower", "bb_width",
    "momentum_3", "momentum_5", "momentum_10",
    "daily_range", "daily_range_percent", "atr_14",
]

df = pd.read_csv(DATA_FILE)

split_index = int(len(df) * 0.8)
train_end = split_index - 1

X_train = df[FEATURES].iloc[:train_end]
X_test = df[FEATURES].iloc[split_index:]

y_train = df["target_close_d1_return"].iloc[:train_end]
y_test = df["target_close_d1"].iloc[split_index:]

last_close = df["close"].iloc[split_index:].to_numpy()
actual_prices = y_test.to_numpy()

model = XGBRegressor(
    n_estimators=500,
    max_depth=3,
    learning_rate=0.02,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="reg:squarederror",
    random_state=42,
    n_jobs=-1,
)

model.fit(X_train, y_train)

predicted_returns = model.predict(X_test)
predicted_prices = last_close * (1 + predicted_returns)

predictions = {
    "Naive (Last Close)": last_close,
    "XGBoost (22 features)": predicted_prices,
}

print("\nD+1 CLOSE MODEL COMPARISON")
print("=" * 65)

for name, prediction in predictions.items():
    mae = mean_absolute_error(actual_prices, prediction)
    rmse = np.sqrt(mean_squared_error(actual_prices, prediction))
    r2 = r2_score(actual_prices, prediction)

    print(
        f"{name:25s} "
        f"MAE: {mae:10.4f} "
        f"RMSE: {rmse:10.4f} "
        f"R2: {r2:8.4f}"
    )

actual_direction = np.sign(actual_prices - last_close)
predicted_direction = np.sign(predicted_prices - last_close)

directional_accuracy = np.mean(
    actual_direction == predicted_direction
) * 100

print(f"\nDirectional accuracy: {directional_accuracy:.2f}%")

MODEL_DIR.mkdir(parents=True, exist_ok=True)

model_path = MODEL_DIR / "xgboost_close_d1_technical.joblib"
joblib.dump(model, model_path)

print(f"\nModel saved: {model_path}")
print("Training completed!")
