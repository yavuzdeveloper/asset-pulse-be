
import httpx
import pandas as pd
import pytest
from unittest.mock import MagicMock

from asset_pulse import data_fetcher


def test_update_gold_history_success(tmp_path, monkeypatch):
    # Create an existing CSV with historical prices.
    csv_file = tmp_path / "gold_daily.csv"

    old_data = pd.DataFrame([
        {
            "date": "2026-12-01",
            "open": 4000,
            "high": 4050,
            "low": 3950,
            "close": 4020,
        },
        {
            "date": "2026-12-02",
            "open": 4020,
            "high": 4060,
            "low": 3980,
            "close": 4040,
        },
    ])

    old_data.to_csv(csv_file, index=False)
    monkeypatch.setattr(data_fetcher, "DATA_FILE", csv_file)

    # Simulate API response containing closed and open candles.
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "bars": [
            {
                "bar_start": "2026-12-02T00:00:00Z",
                "open": 4025,
                "high": 4070,
                "low": 3990,
                "close": 4050,
                "is_closed": True,
            },
            {
                "bar_start": "2026-12-03T00:00:00Z",
                "open": 4050,
                "high": 4100,
                "low": 4030,
                "close": 4080,
                "is_closed": True,
            },
            {
                "bar_start": "2026-12-04T00:00:00Z",
                "open": 4080,
                "high": 4120,
                "low": 4070,
                "close": 4110,
                "is_closed": False,
            },
        ]
    }

    mock_get = MagicMock(return_value=mock_response)
    monkeypatch.setattr(data_fetcher.httpx, "get", mock_get)

    data_fetcher.update_gold_history()

    result = pd.read_csv(csv_file)

    # Verify duplicate dates are replaced and open candles are excluded.
    assert len(result) == 3
    assert result["date"].tolist() == [
        "2026-12-01",
        "2026-12-02",
        "2026-12-03",
    ]
    assert result.loc[1, "close"] == 4050
    assert result.loc[2, "close"] == 4080

    mock_response.raise_for_status.assert_called_once()
    mock_get.assert_called_once()


def test_update_gold_history_creates_new_file(tmp_path, monkeypatch):
    # Use a path that does not exist yet.
    csv_file = tmp_path / "new_folder" / "gold_daily.csv"
    monkeypatch.setattr(data_fetcher, "DATA_FILE", csv_file)

    mock_response = MagicMock()
    mock_response.json.return_value = {
        "bars": [
            {
                "bar_start": "2026-12-01T00:00:00Z",
                "open": 4000,
                "high": 4050,
                "low": 3950,
                "close": 4020,
                "is_closed": True,
            }
        ]
    }

    monkeypatch.setattr(
        data_fetcher.httpx,
        "get",
        MagicMock(return_value=mock_response),
    )

    data_fetcher.update_gold_history()

    assert csv_file.exists()

    result = pd.read_csv(csv_file)
    assert len(result) == 1
    assert result.iloc[0]["close"] == 4020


def test_update_gold_history_no_closed_bars(tmp_path, monkeypatch):
    # Simulate an API response without any closed candles.
    csv_file = tmp_path / "gold_daily.csv"
    monkeypatch.setattr(data_fetcher, "DATA_FILE", csv_file)

    mock_response = MagicMock()
    mock_response.json.return_value = {
        "bars": [
            {
                "bar_start": "2026-12-01T00:00:00Z",
                "open": 4000,
                "high": 4050,
                "low": 3950,
                "close": 4020,
                "is_closed": False,
            }
        ]
    }

    monkeypatch.setattr(
        data_fetcher.httpx,
        "get",
        MagicMock(return_value=mock_response),
    )

    data_fetcher.update_gold_history()

    # The function should not create a CSV when no closed bars exist.
    assert not csv_file.exists()


def test_update_gold_history_api_error(monkeypatch):
    # Simulate an HTTP failure from the external API.
    mock_response = MagicMock()
    mock_response.raise_for_status.side_effect = RuntimeError(
        "API request failed"
    )

    monkeypatch.setattr(
        data_fetcher.httpx,
        "get",
        MagicMock(return_value=mock_response),
    )

    with pytest.raises(RuntimeError, match="API request failed"):
        data_fetcher.update_gold_history()
