"""
pytest fixtures shared across all tests.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client() -> TestClient:
    """
    Synchronous TestClient wrapping the FastAPI app.
    Used for health check and (once P3 is done) /parse endpoint tests.
    """
    with TestClient(app) as c:
        yield c


@pytest.fixture
def mock_groq() -> MagicMock:
    """
    Stub GroqClient.  Will be fleshed out in P4 with respx fixtures.

    Usage in a test:
        from app.dependencies import get_groq_client
        app.dependency_overrides[get_groq_client] = lambda: mock_groq
    """
    stub = MagicMock()
    stub.complete = MagicMock(return_value={})
    return stub
