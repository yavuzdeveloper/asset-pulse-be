
import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock

from asset_pulse.main import app
from asset_pulse.db.session import get_db


@pytest.fixture
def client():
    # Create a test client for sending requests to the FastAPI application.
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def mock_db():
    # Replace the real database dependency with a mock database session.
    db = MagicMock()
    app.dependency_overrides[get_db] = lambda: db

    yield db

    # Remove the dependency override after each test.
    app.dependency_overrides.pop(get_db, None)
