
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

MODEL_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

results = []

for horizon in range(1, 8):
    target_return = f"target_close_d{horizon}_return"
    target_price = f"target_close_d{horizon}"

    model_df = df.dropna(
        subset=FEATURES + [target_return, target_price]
    ).copy()

    X = model_df[FEATURES]
    y = model_df[target_return]

    split_index = int(len(model_df) * 0.8)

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

    last_close = model_df["close"].iloc[split_index:].to_numpy()
    actual_prices = model_df[target_price].iloc[split_index:].to_numpy()

    predicted_prices = last_close * (1 + predicted_returns)

    mae = mean_absolute_error(actual_prices, predicted_prices)
    rmse = mean_squared_error(actual_prices, predicted_prices) ** 0.5
    r2 = r2_score(actual_prices, predicted_prices)

    model_path = MODEL_DIR / f"random_forest_close_d{horizon}.joblib"
    joblib.dump(model, model_path)

    results.append({
        "horizon": horizon,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "training_samples": len(X_train),
        "test_samples": len(X_test),
        "model_path": str(model_path),
    })

    print(f"\nRandom Forest D+{horizon}")
    print("------------------------")
    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2:   {r2:.4f}")
    print(f"Model saved: {model_path}")

results_df = pd.DataFrame(results)

results_path = MODEL_DIR / "random_forest_comparison_results.csv"
results_df.to_csv(results_path, index=False)

print("\nRandom Forest Training Summary")
print("------------------------------")
print(results_df.to_string(index=False))
print(f"\nResults saved: {results_path}")
