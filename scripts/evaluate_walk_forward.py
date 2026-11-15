
import pandas as pd

from pathlib import Path
from xgboost import XGBRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT_DIR / "data" / "processed" / "dataset.csv"

FEATURES = [
    "close", "high", "low",
    "return_1d", "return_5d",
    "ma_7", "ma_14", "ma_30",
    "volatility_7",
]

TARGETS = {
    "high": "target_high_return",
    "low": "target_low_return",
    "close": "target_close_return",
}

df = pd.read_csv(DATA_FILE)

X = df[FEATURES]
tscv = TimeSeriesSplit(n_splits=5)

for name, target_column in TARGETS.items():
    print(f"\n{'=' * 45}")
    print(f"Testing {name.upper()} model")
    print("=" * 45)

    model_scores = []
    baseline_scores = []

    y = df[target_column]

    for fold, (train_idx, test_idx) in enumerate(tscv.split(X), 1):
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

        model.fit(X.iloc[train_idx], y.iloc[train_idx])

        predicted_returns = model.predict(X.iloc[test_idx])

        current_close = df["close"].iloc[test_idx]
        predicted_prices = current_close * (1 + predicted_returns)

        actual_prices = df[f"target_{name}"].iloc[test_idx]
        baseline_prices = df[name].iloc[test_idx]

        model_mae = mean_absolute_error(
            actual_prices, predicted_prices
        )
        baseline_mae = mean_absolute_error(
            actual_prices, baseline_prices
        )

        model_scores.append(model_mae)
        baseline_scores.append(baseline_mae)

        print(
            f"Fold {fold}: "
            f"Model MAE={model_mae:.2f} | "
            f"Baseline MAE={baseline_mae:.2f}"
        )

    print("-" * 45)
    print(f"Average Model MAE:    {sum(model_scores) / len(model_scores):.2f}")
    print(f"Average Baseline MAE: {sum(baseline_scores) / len(baseline_scores):.2f}")
