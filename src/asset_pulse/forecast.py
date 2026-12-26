
import json
from pathlib import Path
from threading import Lock

import joblib
import pandas as pd
from fastapi import HTTPException
from sqlalchemy import text

from asset_pulse.data_fetcher import (
    update_gold_history,
    import_gold_prices,
)
from asset_pulse.db.session import engine
from asset_pulse.tft_inference import predict_tft


ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT_DIR / "data" / "raw" / "gold_daily.csv"
MODEL_DIR = ROOT_DIR / "models"

SNAPSHOT_FILE = (
    ROOT_DIR / "data" / "processed" / "latest_gold_forecast.json"
)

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

METRICS = ["high", "low", "close"]

HISTORY_DAYS = 1278
FORECAST_DAYS = 7

# Prevent simultaneous API requests from refreshing the forecast together.
_forecast_refresh_lock = Lock()


def prepare_latest_features():
    df = pd.read_csv(DATA_FILE)

    for column in ["close", "high", "low"]:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce",
    )

    df = (
        df.dropna(subset=["date", "close", "high", "low"])
        .sort_values("date")
        .reset_index(drop=True)
    )

    df["return_1d"] = df["close"].pct_change()
    df["return_5d"] = df["close"].pct_change(5)

    df["ma_7"] = df["close"].rolling(7).mean()
    df["ma_14"] = df["close"].rolling(14).mean()
    df["ma_30"] = df["close"].rolling(30).mean()

    df["volatility_7"] = (
        df["return_1d"].rolling(7).std()
    )

    df = df.dropna(subset=FEATURES).reset_index(drop=True)

    if df.empty:
        raise ValueError(
            "Insufficient data for feature calculation."
        )

    latest = df.iloc[-1]

    latest_features = (
        latest[FEATURES]
        .to_frame()
        .T
        .astype("float64")
    )

    return df, latest_features, latest


def get_next_trading_dates(last_date, count):
    """
    Generate future weekdays starting after the later of
    the latest available data date and today's UTC date.
    """
    dates = []

    last_date = pd.Timestamp(last_date).normalize()
    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()

    current_date = max(last_date, today)

    while len(dates) < count:
        current_date += pd.Timedelta(days=1)

        if current_date.weekday() < 5:
            dates.append(current_date.strftime("%Y-%m-%d"))

    return dates


def predict_random_forest(latest_features, last_close, horizon):
    model_path = (
        MODEL_DIR / f"random_forest_close_d{horizon}.joblib"
    )

    if not model_path.exists():
        raise FileNotFoundError(
            f"Random Forest model not found: {model_path}"
        )

    model = joblib.load(model_path)

    model_features = getattr(
        model,
        "feature_names_in_",
        None,
    )

    if model_features is not None:
        model_input = latest_features[list(model_features)]
    else:
        model_input = latest_features

    predicted_return = float(
        model.predict(model_input)[0]
    )

    predicted_price = last_close * (1 + predicted_return)

    return {
        "close": round(predicted_price, 2)
    }


def save_xgboost_forecasts(forecasts):
    with engine.begin() as connection:
        asset_id = connection.execute(
            text("""
                SELECT id
                FROM assets
                WHERE symbol = 'XAU'
            """)
        ).scalar_one()

        model_rows = connection.execute(
            text("""
                SELECT id, model_name
                FROM model_versions
                WHERE asset_id = :asset_id
                  AND version = 'v1'
                  AND model_name LIKE 'XGBoost_%'
            """),
            {"asset_id": asset_id},
        ).mappings().all()

        model_versions = {
            row["model_name"]: row["id"]
            for row in model_rows
        }

        saved_count = 0

        for day in forecasts:
            for metric, predicted_value in day["xgboost"].items():
                model_name = (
                    f"XGBoost_{metric}_d{day['horizon']}"
                )

                model_version_id = model_versions.get(model_name)

                if model_version_id is None:
                    raise ValueError(
                        f"Model version not found: {model_name}"
                    )

                parameters = {
                    "asset_id": asset_id,
                    "model_version_id": model_version_id,
                    "target_date": day["date"],
                    "horizon_days": day["horizon"],
                    "target_metric": metric,
                    "predicted_value": predicted_value,
                }

                # Replace the matching forecast instead of inserting duplicates.
                connection.execute(
                    text("""
                        DELETE FROM forecasts
                        WHERE asset_id = :asset_id
                          AND model_version_id = :model_version_id
                          AND target_date = :target_date
                          AND horizon_days = :horizon_days
                          AND target_metric = :target_metric
                    """),
                    parameters,
                )

                connection.execute(
                    text("""
                        INSERT INTO forecasts (
                            asset_id,
                            model_version_id,
                            target_date,
                            horizon_days,
                            target_metric,
                            predicted_value
                        )
                        VALUES (
                            :asset_id,
                            :model_version_id,
                            :target_date,
                            :horizon_days,
                            :target_metric,
                            :predicted_value
                        )
                    """),
                    parameters,
                )

                saved_count += 1

    print(f"{saved_count} forecast records saved.")



def save_tft_forecasts(forecasts):
    """Persist TFT close forecasts using the existing forecast schema."""
    with engine.begin() as connection:
        asset_id = connection.execute(
            text("SELECT id FROM assets WHERE symbol = 'XAU'")
        ).scalar_one_or_none()

        if asset_id is None:
            raise ValueError("XAU asset was not found in the database.")

        model_version_id = connection.execute(
            text("""
                SELECT id
                FROM model_versions
                WHERE asset_id = :asset_id
                  AND model_name = 'TFT_close'
                  AND version = 'v1'
            """),
            {"asset_id": asset_id},
        ).scalar_one_or_none()

        if model_version_id is None:
            model_version_id = connection.execute(
                text("""
                    INSERT INTO model_versions
                        (asset_id, model_name, version)
                    VALUES
                        (:asset_id, 'TFT_close', 'v1')
                    RETURNING id
                """),
                {"asset_id": asset_id},
            ).scalar_one()

        saved_count = 0

        for day in forecasts:
            tft_data = day.get("tft") or {}
            predicted_value = tft_data.get("close")

            if predicted_value is None:
                continue

            params = {
                "asset_id": asset_id,
                "model_version_id": model_version_id,
                "target_date": day["date"],
                "horizon_days": day["horizon"],
                "predicted_value": float(predicted_value),
            }

            connection.execute(
                text("""
                    DELETE FROM forecasts
                    WHERE asset_id = :asset_id
                      AND model_version_id = :model_version_id
                      AND target_date = :target_date
                      AND horizon_days = :horizon_days
                      AND target_metric = 'close'
                """),
                params,
            )

            connection.execute(
                text("""
                    INSERT INTO forecasts (
                        asset_id,
                        model_version_id,
                        target_date,
                        horizon_days,
                        target_metric,
                        predicted_value
                    )
                    VALUES (
                        :asset_id,
                        :model_version_id,
                        :target_date,
                        :horizon_days,
                        'close',
                        :predicted_value
                    )
                """),
                params,
            )

            saved_count += 1

    print(f"TFT forecasts saved: {saved_count}")

def refresh_forecast():
    update_gold_history()
    import_gold_prices()

    df, latest_features, latest = prepare_latest_features()

    last_close = float(latest["close"])

    last_date = latest["date"]

    forecast_dates = get_next_trading_dates(
        last_date,
        FORECAST_DAYS,
    )

    tft_prices = predict_tft(
        pd.read_csv(DATA_FILE),
        forecast_dates,
    )

    # Reuse the existing snapshot when its data and forecast dates are current.
    if SNAPSHOT_FILE.exists():
        try:
            with SNAPSHOT_FILE.open("r", encoding="utf-8") as file:
                previous_snapshot = json.load(file)

            previous_dates = [
                day["date"]
                for day in previous_snapshot.get("forecasts", [])
            ]

            if (
                previous_snapshot.get("last_date")
                == last_date.strftime("%Y-%m-%d")
                and previous_dates == forecast_dates
                and all(
                    day.get("tft", {}).get("close") is not None
                    for day in previous_snapshot.get("forecasts", [])
                )
            ):
                print("Forecast snapshot is already up to date.")
                return previous_snapshot

        except (OSError, json.JSONDecodeError, KeyError):
            pass

    forecasts = []

    for horizon in range(1, FORECAST_DAYS + 1):
        day = {
            "horizon": horizon,
            "date": forecast_dates[horizon - 1],
            "naive": {
                "high": round(last_close, 2),
                "low": round(last_close, 2),
                "close": round(last_close, 2),
            },
            "tft": {
                "close": round(float(tft_prices[horizon - 1]), 2),
            },
            "random_forest": predict_random_forest(
                latest_features,
                last_close,
                horizon,
            ),
            "xgboost": {},
        }

        for metric in METRICS:
            model_path = (
                MODEL_DIR
                / f"xgboost_{metric}_d{horizon}.joblib"
            )

            if not model_path.exists():
                continue

            model = joblib.load(model_path)

            model_features = getattr(
                model,
                "feature_names_in_",
                None,
            )

            if model_features is not None:
                model_input = latest_features[
                    list(model_features)
                ]
            else:
                model_input = latest_features

            predicted_return = float(
                model.predict(model_input)[0]
            )

            predicted_price = last_close * (
                1 + predicted_return
            )

            day["xgboost"][metric] = round(
                predicted_price,
                2,
            )

        forecasts.append(day)

    result = {
        "symbol": "XAU",
        "currency": "USD",
        "unit": "troy_oz",
        "status": "experimental",
        "last_date": last_date.strftime("%Y-%m-%d"),
        "last_close": round(last_close, 2),
        "historical": [
            {
                "date": row.date.strftime("%Y-%m-%d"),
                "close": round(float(row.close), 2),
            }
            for row in df.tail(HISTORY_DAYS).itertuples()
        ],
        "forecasts": forecasts,
        "warning": (
            "Experimental forecasts. Predictions are not "
            "validated as reliable. Not financial advice."
        ),
    }

    # Save XGBoost predictions to the database.
    save_xgboost_forecasts(forecasts)
    save_tft_forecasts(forecasts)

    # Save the complete forecast response for frontend requests.
    SNAPSHOT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp_file = SNAPSHOT_FILE.with_suffix(".tmp")

    with temp_file.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)

    temp_file.replace(SNAPSHOT_FILE)

    print("Latest forecast snapshot updated.")

    return result



def _load_forecast_snapshot():
    """Load the saved forecast snapshot, returning None if it is invalid."""
    if not SNAPSHOT_FILE.exists():
        return None

    try:
        with SNAPSHOT_FILE.open("r", encoding="utf-8") as file:
            result = json.load(file)

        if not isinstance(result, dict):
            return None

        return result
    except (OSError, json.JSONDecodeError):
        return None


def _snapshot_is_current(result):
    """Check that the snapshot contains the next seven expected weekdays."""
    try:
        last_date = result["last_date"]
        forecasts = result["forecasts"]

        if not isinstance(forecasts, list):
            return False

        actual_dates = [
            pd.Timestamp(day["date"]).strftime("%Y-%m-%d")
            for day in forecasts
        ]

        expected_dates = get_next_trading_dates(
            last_date,
            FORECAST_DAYS,
        )

        return (
            len(actual_dates) == FORECAST_DAYS
            and actual_dates == expected_dates
            and all(
                isinstance(day.get("tft"), dict)
                and day["tft"].get("close") is not None
                for day in forecasts
            )
        )
    except (KeyError, TypeError, ValueError):
        return False


def generate_forecast():
    """Return the saved forecast, refreshing it when its dates are stale."""
    result = _load_forecast_snapshot()

    if result is not None and _snapshot_is_current(result):
        return result

    # Recheck after acquiring the lock: another request may have refreshed it.
    with _forecast_refresh_lock:
        result = _load_forecast_snapshot()

        if result is not None and _snapshot_is_current(result):
            return result

        if result is None:
            print("Forecast snapshot is missing or invalid. Refreshing...")
        else:
            print("Forecast snapshot is outdated. Refreshing...")

        return refresh_forecast()
