
import pandas as pd
import joblib

from pathlib import Path
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
)

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT_DIR / "data" / "processed" / "dataset.csv"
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


def evaluate_naive(df, split_index):

    test = df.iloc[split_index:]

    predictions = [0.0] * len(test)
    actual = test["target_close_d1_return"]

    mae = mean_absolute_error(actual, predictions)
    rmse = mean_squared_error(actual, predictions) ** 0.5

    print("\nNaive Model Evaluation")
    print("----------------------")
    print(f"MAE:  {mae:.6f}")
    print(f"RMSE: {rmse:.6f}")


def evaluate_random_forest(df, split_index):

    test = df.iloc[split_index:]

    X_test = test[FEATURES]
    actual = test["target_close_d1_return"]

    model = joblib.load(
        MODEL_DIR / "random_forest.joblib"
    )

    predictions = model.predict(X_test)

    mae = mean_absolute_error(actual, predictions)
    rmse = mean_squared_error(actual, predictions) ** 0.5

    print("\nRandom Forest Evaluation")
    print("------------------------")
    print(f"MAE:  {mae:.6f}")
    print(f"RMSE: {rmse:.6f}")


if __name__ == "__main__":

    df = pd.read_csv(DATA_FILE)
    df = df.dropna(
    subset=FEATURES + ["target_close_d1_return"]
    ).copy()

    split_index = int(len(df) * 0.8)

    evaluate_naive(df, split_index)
    evaluate_random_forest(df, split_index)
