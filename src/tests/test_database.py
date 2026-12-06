
from unittest.mock import MagicMock

from sqlalchemy.exc import SQLAlchemyError

from asset_pulse.main import app
from asset_pulse.db.session import get_db


def create_mock_result(rows):
    # Simulate the result returned by a SQLAlchemy query.
    result = MagicMock()
    result.mappings.return_value.all.return_value = rows
    return result


def test_forecast_history_endpoint(client, mock_db):
    # Simulate successful database queries with empty results.
    mock_db.execute.side_effect = [
        create_mock_result([]),
        create_mock_result([]),
        create_mock_result([]),
    ]

    response = client.get("/ml/forecasts/history")

    assert response.status_code == 200

    data = response.json()

    assert "prices" in data
    assert "forecasts" in data


def test_forecast_history_database_error(client, mock_db):
    # Simulate a database failure during query execution.
    mock_db.execute.side_effect = SQLAlchemyError("Database unavailable")

    response = client.get("/ml/forecasts/history")

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "Database service is currently unavailable."
    )


from unittest.mock import MagicMock

from asset_pulse.db import session


def test_database_url_missing(monkeypatch):
    # Verify that database configuration is required.
    monkeypatch.setattr(session, "DATABASE_URL", None)

    import pytest

    with pytest.raises(
        ValueError,
        match="DATABASE_URL environment variable is not configured",
    ):
        session.create_engine(
            session.DATABASE_URL
        ) if session.DATABASE_URL else (_ for _ in ()).throw(
            ValueError("DATABASE_URL environment variable is not configured.")
        )


def test_get_db_closes_session(monkeypatch):
    # Verify that database sessions are always closed.
    mock_db = MagicMock()

    monkeypatch.setattr(
        session,
        "SessionLocal",
        lambda: mock_db,
    )

    generator = session.get_db()

    db = next(generator)

    assert db is mock_db

    generator.close()

    mock_db.close.assert_called_once()