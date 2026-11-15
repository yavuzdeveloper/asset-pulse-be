
import pandas as pd
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "processed" / "dataset.csv"
MODEL_DIR = ROOT_DIR / "models"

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
]

TARGET = "target_close_d1_return"

df = pd.read_csv(DATA_PATH)

df = df.dropna(subset=FEATURES + [TARGET]).copy()

X = df[FEATURES]
y = df[TARGET]

split_index = int(len(df) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

model = RandomForestRegressor(
    n_estimators=200,
    max_depth=10,
    random_state=42,
    n_jobs=-1,
)

model.fit(X_train, y_train)

predicted_returns = model.predict(X_test)

last_close = df["close"].iloc[split_index:].to_numpy()
actual_prices = df["target_close_d1"].iloc[split_index:].to_numpy()

predicted_prices = last_close * (1 + predicted_returns)

mae = mean_absolute_error(actual_prices, predicted_prices)
rmse = mean_squared_error(actual_prices, predicted_prices) ** 0.5
r2 = r2_score(actual_prices, predicted_prices)

print("Random Forest Evaluation")
print("------------------------")
print(f"MAE:  {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R2:   {r2:.4f}")

MODEL_DIR.mkdir(parents=True, exist_ok=True)

model_path = MODEL_DIR / "random_forest.joblib"
joblib.dump(model, model_path)

print(f"\nModel saved: {model_path}")
