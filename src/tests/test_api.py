
from asset_pulse.main import get_gold_data_path
import httpx
from unittest.mock import AsyncMock, MagicMock

from asset_pulse import main


def test_root_endpoint(client):
    # Verify that the API root endpoint is available.
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "message": "Welcome to AssetPulse API",
        "status": "running",
    }


def test_metals_endpoint(client):
    # Verify that the metals endpoint returns gold and silver data.
    response = client.get("/metals")

    assert response.status_code == 200

    data = response.json()

    assert "metals" in data
    assert len(data["metals"]) == 2

    symbols = [metal["symbol"] for metal in data["metals"]]

    assert "XAU" in symbols
    assert "XAG" in symbols


def test_gold_history_endpoint(client, tmp_path, monkeypatch):
    # Create a temporary CSV file with valid historical price data.
    csv_file = tmp_path / "gold_daily.csv"
    csv_file.write_text(
        "date,close,high,low\n"
        "2026-12-01,4200.0,4250.0,4150.0\n"
        "2026-12-02,4210.0,4260.0,4160.0\n",
        encoding="utf-8",
    )

    # Redirect the endpoint to the temporary CSV file.
    monkeypatch.setattr(
        "asset_pulse.main.get_gold_data_path",
        lambda: csv_file,
    )

    response = client.get("/metals/gold/history")

    assert response.status_code == 200

    data = response.json()

    assert data["symbol"] == "XAU"
    assert data["currency"] == "USD"
    assert data["unit"] == "troy_oz"
    assert len(data["prices"]) == 2
    assert data["prices"][0]["close"] == 4200.0


def test_gold_history_missing_file(client, tmp_path, monkeypatch):
    # Point the endpoint to a CSV file that does not exist.
    missing_file = tmp_path / "missing.csv"

    monkeypatch.setattr(
        "asset_pulse.main.get_gold_data_path",
        lambda: missing_file,
    )

    response = client.get("/metals/gold/history")

    assert response.status_code == 404
    assert response.json()["detail"] == (
        "Gold historical data not found."
    )


def test_gold_history_invalid_csv(client, tmp_path, monkeypatch):
    # Create a CSV file that is missing required price columns.
    csv_file = tmp_path / "invalid.csv"
    csv_file.write_text(
        "date,close\n"
        "2026-12-01,4200.0\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        "asset_pulse.main.get_gold_data_path",
        lambda: csv_file,
    )

    response = client.get("/metals/gold/history")

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Historical price data has an invalid format."
    )


def test_unknown_endpoint(client):
    # Verify that requests to undefined endpoints return 404.
    response = client.get("/this-endpoint-does-not-exist")

    assert response.status_code == 404



def test_metals_spot_success(client, monkeypatch):
    # Simulate a successful response from the external price provider.
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "spot_usd_oz": 4200.50,
        "silver_usd_oz": 49.75,
        "updated_at": "2026-12-06T12:00:00Z",
    }
    mock_response.raise_for_status.return_value = None

    # Prevent the test from making a real HTTP request.
    mock_client = AsyncMock()
    mock_client.get.return_value = mock_response

    mock_http_client = MagicMock()
    mock_http_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_http_client.__aexit__ = AsyncMock(return_value=None)

    monkeypatch.setattr(
        main.httpx,
        "AsyncClient",
        lambda **kwargs: mock_http_client,
    )

    response = client.get("/metals/spot")

    assert response.status_code == 200

    data = response.json()

    assert data["gold"]["price"] == 4200.50
    assert data["silver"]["price"] == 49.75
    assert data["gold"]["currency"] == "USD"
    assert data["updated_at"] == "2026-12-06T12:00:00Z"


def test_metals_spot_provider_error(client, monkeypatch):
    # Simulate a connection failure from the external provider.
    mock_client = AsyncMock()
    mock_client.get.side_effect = httpx.ConnectError(
        "Provider connection failed"
    )

    mock_http_client = MagicMock()
    mock_http_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_http_client.__aexit__ = AsyncMock(return_value=None)

    monkeypatch.setattr(
        main.httpx,
        "AsyncClient",
        lambda **kwargs: mock_http_client,
    )

    response = client.get("/metals/spot")

    assert response.status_code == 502
    assert response.json()["detail"] == (
        "Metal price provider is currently unavailable."
    )


def test_metals_spot_invalid_data(client, monkeypatch):
    # Simulate invalid numeric data returned by the external provider.
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "spot_usd_oz": "invalid",
        "silver_usd_oz": 49.75,
        "updated_at": "2026-12-06T12:00:00Z",
    }
    mock_response.raise_for_status.return_value = None

    mock_client = AsyncMock()
    mock_client.get.return_value = mock_response

    mock_http_client = MagicMock()
    mock_http_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_http_client.__aexit__ = AsyncMock(return_value=None)

    monkeypatch.setattr(
        main.httpx,
        "AsyncClient",
        lambda **kwargs: mock_http_client,
    )

    response = client.get("/metals/spot")

    assert response.status_code == 502
    assert response.json()["detail"] == (
        "Metal price provider returned an invalid response."
    )
