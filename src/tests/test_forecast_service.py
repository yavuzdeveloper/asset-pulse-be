
import pandas as pd
import pytest
from unittest.mock import MagicMock

from asset_pulse import forecast
from pathlib import Path


def test_prepare_latest_features_success(tmp_path, monkeypatch):
    # Create historical price data with enough records for rolling features.
    csv_file = tmp_path / "gold_daily.csv"

    dates = pd.date_range(
        start="2026-01-01",
        periods=60,
        freq="D",
    )

    df = pd.DataFrame({
        "date": dates,
        "close": [4000 + i for i in range(60)],
        "high": [4050 + i for i in range(60)],
        "low": [3950 + i for i in range(60)],
    })

    df.to_csv(csv_file, index=False)

    # Redirect feature preparation to the temporary dataset.
    monkeypatch.setattr(forecast, "DATA_FILE", csv_file)

    result_df, latest_features, latest = (
        forecast.prepare_latest_features()
    )

    assert not result_df.empty
    assert list(latest_features.columns) == forecast.FEATURES
    assert len(latest_features) == 1
    assert latest["close"] == 4059


def test_prepare_latest_features_insufficient_data(
    tmp_path,
    monkeypatch,
):
    # Create a dataset that is too small for all rolling features.
    csv_file = tmp_path / "small_gold.csv"

    df = pd.DataFrame({
        "date": pd.date_range(
            start="2026-01-01",
            periods=5,
            freq="D",
        ),
        "close": [4000, 4010, 4020, 4030, 4040],
        "high": [4050, 4060, 4070, 4080, 4090],
        "low": [3950, 3960, 3970, 3980, 3990],
    })

    df.to_csv(csv_file, index=False)

    monkeypatch.setattr(forecast, "DATA_FILE", csv_file)

    # Verify that insufficient data raises a clear error.
    with pytest.raises(
        ValueError,
        match="Insufficient data",
    ):
        forecast.prepare_latest_features()


def test_get_next_trading_dates():
    # Verify that weekends are skipped when generating trading dates.
    dates = forecast.get_next_trading_dates(
        "2026-12-04",
        3,
    )

    assert dates == [
        "2026-12-07",
        "2026-12-08",
        "2026-12-09",
    ]


def test_predict_random_forest_success(tmp_path, monkeypatch):
    # Create a placeholder model file for the requested horizon.
    model_dir = tmp_path / "models"
    model_dir.mkdir()

    model_path = model_dir / "random_forest_close_d1.joblib"
    model_path.touch()

    monkeypatch.setattr(
        forecast,
        "MODEL_DIR",
        model_dir,
    )

    # Simulate a trained model returning a 2% predicted return.
    mock_model = MagicMock()
    mock_model.predict.return_value = [0.02]

    monkeypatch.setattr(
        forecast.joblib,
        "load",
        lambda path: mock_model,
    )

    latest_features = pd.DataFrame({
        "close": [4000.0],
        "high": [4050.0],
        "low": [3950.0],
        "return_1d": [0.01],
        "return_5d": [0.02],
        "ma_7": [3980.0],
        "ma_14": [3970.0],
        "ma_30": [3960.0],
        "volatility_7": [0.01],
    })

    result = forecast.predict_random_forest(
        latest_features,
        last_close=4000.0,
        horizon=1,
    )

    assert result == {"close": 4080.0}
    mock_model.predict.assert_called_once()


def test_predict_random_forest_missing_model(
    tmp_path,
    monkeypatch,
):
    # Point to an empty model directory.
    model_dir = tmp_path / "models"
    model_dir.mkdir()

    monkeypatch.setattr(
        forecast,
        "MODEL_DIR",
        model_dir,
    )

    latest_features = pd.DataFrame({
        "close": [4000.0],
    })

    # Verify that a missing model raises FileNotFoundError.
    with pytest.raises(
        FileNotFoundError,
        match="Random Forest model not found",
    ):
        forecast.predict_random_forest(
            latest_features,
            last_close=4000.0,
            horizon=1,
        )



def test_save_xgboost_forecasts_success(monkeypatch):
    # Simulate database query results and insert operations.
    mock_connection = MagicMock()

    mock_connection.execute.return_value.scalar_one.return_value = 1

    mock_connection.execute.return_value.mappings.return_value.all.return_value = [
        {"model_name": "XGBoost_close_d1", "id": 10},
        {"model_name": "XGBoost_high_d1", "id": 11},
    ]

    mock_engine = MagicMock()
    mock_engine.begin.return_value.__enter__.return_value = mock_connection
    mock_engine.begin.return_value.__exit__.return_value = None

    monkeypatch.setattr(forecast, "engine", mock_engine)

    forecasts = [
        {
            "date": "2026-12-07",
            "horizon": 1,
            "xgboost": {
                "close": 4200.0,
                "high": 4250.0,
            },
        }
    ]

    forecast.save_xgboost_forecasts(forecasts)

    # Verify that the asset and model versions were queried
    # and that both forecast records were inserted.
    assert mock_connection.execute.call_count == 4


def test_save_xgboost_forecasts_missing_model(monkeypatch):
    # Simulate a database containing no matching model versions.
    mock_connection = MagicMock()

    mock_connection.execute.return_value.scalar_one.return_value = 1
    mock_connection.execute.return_value.mappings.return_value.all.return_value = []

    mock_engine = MagicMock()
    mock_engine.begin.return_value.__enter__.return_value = mock_connection
    mock_engine.begin.return_value.__exit__.return_value = None

    monkeypatch.setattr(forecast, "engine", mock_engine)

    forecasts = [
        {
            "date": "2026-12-07",
            "horizon": 1,
            "xgboost": {"close": 4200.0},
        }
    ]

    # Verify that missing model versions produce a clear error.
    with pytest.raises(
        ValueError,
        match="Model version not found",
    ):
        forecast.save_xgboost_forecasts(forecasts)


def test_generate_forecast_success(monkeypatch):
    # Create 60 days of historical data with valid calculated features.
    dates = pd.date_range(
        start="2026-01-01",
        periods=60,
        freq="D",
    )

    df = pd.DataFrame({
        "date": dates,
        "close": [4000 + i for i in range(60)],
        "high": [4050 + i for i in range(60)],
        "low": [3950 + i for i in range(60)],
    })

    latest = df.iloc[-1].copy()

    latest_features = pd.DataFrame({
        feature: [1.0]
        for feature in forecast.FEATURES
    })

    # Prevent external data updates and real feature calculations.
    monkeypatch.setattr(
        forecast,
        "update_gold_history",
        lambda: None,
    )

    monkeypatch.setattr(
        forecast,
        "prepare_latest_features",
        lambda: (df, latest_features, latest),
    )

    # Simulate Random Forest predictions for all seven horizons.
    monkeypatch.setattr(
        forecast,
        "predict_random_forest",
        lambda features, last_close, horizon: {
            "close": round(last_close * 1.01, 2)
        },
    )

    # Simulate XGBoost models for all prediction targets.
    mock_model = MagicMock()
    mock_model.predict.return_value = [0.01]

    monkeypatch.setattr(
        forecast,
        "joblib",
        MagicMock(load=lambda path: mock_model),
    )

    # Make all expected model files appear available.
    monkeypatch.setattr(
        Path,
        "exists",
        lambda self: True,
    )

    # Prevent the test from writing forecasts to the database.
    save_mock = MagicMock()

    monkeypatch.setattr(
        forecast,
        "save_xgboost_forecasts",
        save_mock,
    )

    result = forecast.generate_forecast()

    # Verify the seven-day forecast response.
    assert result["symbol"] == "XAU"
    assert len(result["forecasts"]) == 7
    assert result["forecasts"][0]["horizon"] == 1
    assert result["forecasts"][-1]["horizon"] == 7

    # Verify that all three XGBoost metrics are predicted.
    assert set(result["forecasts"][0]["xgboost"]) == {
        "high",
        "low",
        "close",
    }

    save_mock.assert_called_once()
