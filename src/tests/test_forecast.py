
from unittest.mock import MagicMock

from asset_pulse import main


def test_forecast_missing_data_file(client, tmp_path, monkeypatch):
    # Simulate a missing historical gold dataset.
    missing_file = tmp_path / "missing.csv"

    monkeypatch.setattr(
        main,
        "get_gold_data_path",
        lambda: missing_file,
    )

    response = client.get("/ml/forecast")

    assert response.status_code == 404
    assert response.json()["detail"] == (
        "Gold historical data not found."
    )


def test_forecast_missing_model_file(client, tmp_path, monkeypatch):
    # Create a temporary dataset so the endpoint can pass the data check.
    data_file = tmp_path / "gold_daily.csv"
    data_file.write_text(
        "date,close,high,low\n"
        "2026-12-01,4200,4250,4150\n",
        encoding="utf-8",
    )

    # Point the endpoint to the temporary dataset and empty model directory.
    model_dir = tmp_path / "models"
    model_dir.mkdir()

    monkeypatch.setattr(
        main,
        "get_gold_data_path",
        lambda: data_file,
    )
    monkeypatch.setattr(
        main,
        "get_model_directory",
        lambda: model_dir,
    )

    response = client.get("/ml/forecast")

    assert response.status_code == 503
    assert "forecast model is unavailable" in response.json()["detail"]


def test_seven_day_forecast_success(client, monkeypatch):
    # Simulate a successful response from the seven-day forecast service.
    expected_data = {
        "symbol": "XAU",
        "currency": "USD",
        "forecasts": [],
    }

    mock_generate_forecast = MagicMock(return_value=expected_data)

    monkeypatch.setattr(
        main,
        "generate_forecast",
        mock_generate_forecast,
    )

    response = client.get("/ml/forecast/7-days")

    assert response.status_code == 200
    assert response.json() == expected_data

    mock_generate_forecast.assert_called_once()





def test_forecast_success(client, tmp_path, monkeypatch):
    # Create a temporary historical dataset with enough rows
    # to calculate all required rolling features.
    data_file = tmp_path / "gold_daily.csv"

    rows = ["date,close,high,low"]

    for day in range(1, 61):
        rows.append(
            f"2026-01-{day:02d},"
            f"{4000 + day},"
            f"{4050 + day},"
            f"{3950 + day}"
        )

    data_file.write_text("\n".join(rows), encoding="utf-8")

    # Create placeholder model files for all three prediction targets.
    model_dir = tmp_path / "models"
    model_dir.mkdir()

    model_files = [
        "xgboost_high.joblib",
        "xgboost_low.joblib",
        "xgboost_close.joblib",
    ]

    for filename in model_files:
        (model_dir / filename).touch()

    # Replace the real paths with temporary test paths.
    monkeypatch.setattr(
        main,
        "get_gold_data_path",
        lambda: data_file,
    )
    monkeypatch.setattr(
        main,
        "get_model_directory",
        lambda: model_dir,
    )

    # Simulate model predictions without loading real model files.
    mock_model = MagicMock()
    mock_model.predict.return_value = [0.01]

    monkeypatch.setattr(
        main.joblib,
        "load",
        lambda path: mock_model,
    )

    response = client.get("/ml/forecast")

    assert response.status_code == 200

    data = response.json()

    assert data["symbol"] == "XAU"
    assert data["model"] == "XGBoost"
    assert data["status"] == "experimental"

    assert "high" in data["forecasts"]
    assert "low" in data["forecasts"]
    assert "close" in data["forecasts"]

    assert data["forecasts"]["close"]["predicted_price"] > 0

