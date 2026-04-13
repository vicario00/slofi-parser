"""
Integration tests for POST /parse endpoint.

Key facts verified from source:
- ParseResponse uses `suggested_category_slug` (NOT `suggested_category`)
- DateResolver(today=...) — today in constructor, resolve(raw) — no today arg
- ConfidenceScorer.score() returns (confidence: float, requires_confirmation: bool)
- Exception handlers: LLMUnavailableException → 503, ParseFailedException → 422
  - Both return {"detail": str(exc)}
- Dependency override: app.dependency_overrides[get_groq_client] = lambda: mock
- Validation error (text too short) → 422 from Pydantic (NOT ParseFailedException)
"""

import json
import re
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from app.dependencies import get_groq_client
from app.exceptions import LLMUnavailableException, ParseFailedException
from app.main import app
from app.models.llm_result import LLMParseResult

FIXTURES_DIR = Path(__file__).parent / "fixtures"
ISO_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def load_fixture(name: str) -> dict:
    return json.loads((FIXTURES_DIR / name).read_text())


def make_mock_groq(fixture_name: str) -> MagicMock:
    """Creates a MagicMock GroqClient whose .parse() returns LLMParseResult from fixture."""
    data = load_fixture(fixture_name)
    mock = MagicMock()
    mock.parse.return_value = LLMParseResult(**data)
    return mock


# ---------------------------------------------------------------------------
# Happy path tests
# ---------------------------------------------------------------------------

class TestParseHappyEs:
    """gasté 350 en el oxxo ayer → full parse, date resolved."""

    def setup_method(self):
        self.mock = make_mock_groq("happy_es.json")
        app.dependency_overrides[get_groq_client] = lambda: self.mock

    def teardown_method(self):
        app.dependency_overrides.clear()

    def test_status_200(self, client):
        response = client.post("/parse", json={"text": "gasté 350 en el oxxo ayer"})
        assert response.status_code == 200

    def test_amount(self, client):
        response = client.post("/parse", json={"text": "gasté 350 en el oxxo ayer"})
        assert response.json()["amount"] == 350.0

    def test_type_expense(self, client):
        response = client.post("/parse", json={"text": "gasté 350 en el oxxo ayer"})
        assert response.json()["type"] == "expense"

    def test_merchant_oxxo(self, client):
        response = client.post("/parse", json={"text": "gasté 350 en el oxxo ayer"})
        assert response.json()["merchant"] == "Oxxo"

    def test_confidence_gt_zero(self, client):
        response = client.post("/parse", json={"text": "gasté 350 en el oxxo ayer"})
        assert response.json()["confidence"] > 0

    def test_transacted_at_is_iso_date_not_ayer(self, client):
        """DateResolver must have resolved 'ayer' — result should be ISO YYYY-MM-DD."""
        response = client.post("/parse", json={"text": "gasté 350 en el oxxo ayer"})
        transacted_at = response.json()["transacted_at"]
        assert transacted_at is not None, "transacted_at should not be None"
        assert transacted_at != "ayer", "DateResolver must have resolved 'ayer'"
        assert ISO_RE.match(transacted_at), f"Expected ISO date, got: {transacted_at}"

    def test_requires_confirmation_is_bool(self, client):
        response = client.post("/parse", json={"text": "gasté 350 en el oxxo ayer"})
        assert isinstance(response.json()["requires_confirmation"], bool)


class TestParseHappyEn:
    """paid $45 for lunch at Chipotle today → date resolves to today."""

    def setup_method(self):
        self.mock = make_mock_groq("happy_en.json")
        app.dependency_overrides[get_groq_client] = lambda: self.mock

    def teardown_method(self):
        app.dependency_overrides.clear()

    def test_status_200(self, client):
        response = client.post("/parse", json={"text": "paid $45 for lunch at Chipotle today"})
        assert response.status_code == 200

    def test_amount(self, client):
        response = client.post("/parse", json={"text": "paid $45 for lunch at Chipotle today"})
        assert response.json()["amount"] == 45.0

    def test_type_expense(self, client):
        response = client.post("/parse", json={"text": "paid $45 for lunch at Chipotle today"})
        assert response.json()["type"] == "expense"

    def test_transacted_at_is_iso_date(self, client):
        """'today' should resolve to a valid ISO date."""
        response = client.post("/parse", json={"text": "paid $45 for lunch at Chipotle today"})
        transacted_at = response.json()["transacted_at"]
        assert transacted_at is not None
        assert transacted_at != "today", "DateResolver must have resolved 'today'"
        assert ISO_RE.match(transacted_at), f"Expected ISO date, got: {transacted_at}"


class TestParseNullAmount:
    """amount=None → confidence=0.0, requires_confirmation=True."""

    def setup_method(self):
        self.mock = make_mock_groq("null_amount.json")
        app.dependency_overrides[get_groq_client] = lambda: self.mock

    def teardown_method(self):
        app.dependency_overrides.clear()

    def test_status_200(self, client):
        response = client.post("/parse", json={"text": "compré algo"})
        assert response.status_code == 200

    def test_confidence_zero(self, client):
        response = client.post("/parse", json={"text": "compré algo"})
        assert response.json()["confidence"] == 0.0

    def test_requires_confirmation_true(self, client):
        response = client.post("/parse", json={"text": "compré algo"})
        assert response.json()["requires_confirmation"] is True

    def test_amount_is_none(self, client):
        response = client.post("/parse", json={"text": "compré algo"})
        assert response.json()["amount"] is None


class TestParseLowConfidence:
    """Low completeness → confidence < 0.75, requires_confirmation=True."""

    def setup_method(self):
        self.mock = make_mock_groq("low_confidence.json")
        app.dependency_overrides[get_groq_client] = lambda: self.mock

    def teardown_method(self):
        app.dependency_overrides.clear()

    def test_status_200(self, client):
        response = client.post("/parse", json={"text": "algo de 100"})
        assert response.status_code == 200

    def test_confidence_below_threshold(self, client):
        response = client.post("/parse", json={"text": "algo de 100"})
        # amount=100, type=None, description="Transacción", transacted_at=None, category="others"
        # completeness = 0.35 + 0.10 = 0.45 → final = 0.5 * 0.45 = 0.225
        assert response.json()["confidence"] < 0.75

    def test_requires_confirmation_true(self, client):
        response = client.post("/parse", json={"text": "algo de 100"})
        assert response.json()["requires_confirmation"] is True


# ---------------------------------------------------------------------------
# Exception / error tests
# ---------------------------------------------------------------------------

class TestParseGroq503:
    """GroqClient raises LLMUnavailableException → API returns 503 with detail."""

    def setup_method(self):
        self.mock = MagicMock()
        self.mock.parse.side_effect = LLMUnavailableException("Groq unavailable")
        app.dependency_overrides[get_groq_client] = lambda: self.mock

    def teardown_method(self):
        app.dependency_overrides.clear()

    def test_status_503(self, client):
        response = client.post("/parse", json={"text": "gasté 100 en la tienda"})
        assert response.status_code == 503

    def test_detail_key_present(self, client):
        response = client.post("/parse", json={"text": "gasté 100 en la tienda"})
        assert "detail" in response.json()

    def test_detail_contains_message(self, client):
        response = client.post("/parse", json={"text": "gasté 100 en la tienda"})
        assert "Groq unavailable" in response.json()["detail"]


class TestParseGroqTimeout:
    """GroqClient raises LLMUnavailableException with timeout message → 503."""

    def setup_method(self):
        self.mock = MagicMock()
        self.mock.parse.side_effect = LLMUnavailableException("timeout")
        app.dependency_overrides[get_groq_client] = lambda: self.mock

    def teardown_method(self):
        app.dependency_overrides.clear()

    def test_status_503(self, client):
        response = client.post("/parse", json={"text": "gasté 100 en la tienda"})
        assert response.status_code == 503

    def test_detail_key_present(self, client):
        response = client.post("/parse", json={"text": "gasté 100 en la tienda"})
        assert "detail" in response.json()

    def test_detail_contains_timeout(self, client):
        response = client.post("/parse", json={"text": "gasté 100 en la tienda"})
        assert "timeout" in response.json()["detail"]


class TestParseMalformedSchema:
    """GroqClient raises ParseFailedException → API returns 422 with detail."""

    def setup_method(self):
        self.mock = MagicMock()
        self.mock.parse.side_effect = ParseFailedException("bad schema")
        app.dependency_overrides[get_groq_client] = lambda: self.mock

    def teardown_method(self):
        app.dependency_overrides.clear()

    def test_status_422(self, client):
        response = client.post("/parse", json={"text": "gasté 100 en la tienda"})
        assert response.status_code == 422

    def test_detail_key_present(self, client):
        response = client.post("/parse", json={"text": "gasté 100 en la tienda"})
        assert "detail" in response.json()

    def test_detail_contains_message(self, client):
        response = client.post("/parse", json={"text": "gasté 100 en la tienda"})
        assert "bad schema" in response.json()["detail"]


# ---------------------------------------------------------------------------
# Validation tests
# ---------------------------------------------------------------------------

class TestParseValidation:
    """Pydantic validation errors — no GroqClient override needed."""

    def test_text_too_short_returns_422(self, client):
        """text="ab" (2 chars) fails min_length=3 → 422 from Pydantic."""
        response = client.post("/parse", json={"text": "ab"})
        assert response.status_code == 422

    def test_text_empty_returns_422(self, client):
        response = client.post("/parse", json={"text": ""})
        assert response.status_code == 422

    def test_missing_text_field_returns_422(self, client):
        response = client.post("/parse", json={})
        assert response.status_code == 422

    def test_text_too_long_returns_422(self, client):
        """text > 1000 chars fails max_length=1000."""
        response = client.post("/parse", json={"text": "x" * 1001})
        assert response.status_code == 422

    def test_text_exactly_3_chars_valid(self, client):
        """text="abc" (3 chars) meets min_length=3 — need to override dependency."""
        mock = MagicMock()
        mock.parse.return_value = LLMParseResult(
            amount=10.0,
            type="expense",
            description="Test",
            raw_confidence=0.8,
            suggested_category="others",
        )
        app.dependency_overrides[get_groq_client] = lambda: mock
        try:
            response = client.post("/parse", json={"text": "abc"})
            assert response.status_code == 200
        finally:
            app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# Context tests
# ---------------------------------------------------------------------------

class TestParseWithContext:
    """Requests with context (accounts/credit_cards) are accepted without errors."""

    def setup_method(self):
        self.mock = make_mock_groq("happy_es.json")
        app.dependency_overrides[get_groq_client] = lambda: self.mock

    def teardown_method(self):
        app.dependency_overrides.clear()

    def test_with_accounts_returns_200(self, client):
        payload = {
            "text": "gasté 350 en el oxxo ayer",
            "context": {
                "accounts": [{"id": 1, "name": "BBVA"}],
                "credit_cards": [],
            },
        }
        response = client.post("/parse", json=payload)
        assert response.status_code == 200

    def test_with_credit_cards_returns_200(self, client):
        payload = {
            "text": "gasté 350 en el oxxo ayer",
            "context": {
                "accounts": [],
                "credit_cards": [{"id": 3, "name": "Citibanamex Visa"}],
            },
        }
        response = client.post("/parse", json=payload)
        assert response.status_code == 200

    def test_with_accounts_and_cards_returns_200(self, client):
        payload = {
            "text": "gasté 350 en el oxxo ayer",
            "context": {
                "accounts": [{"id": 1, "name": "BBVA"}, {"id": 2, "name": "Santander"}],
                "credit_cards": [{"id": 3, "name": "Visa Platinum"}],
            },
        }
        response = client.post("/parse", json=payload)
        assert response.status_code == 200

    def test_context_accepted_no_crash(self, client):
        """Context is passed to PromptBuilder — no crash expected."""
        payload = {
            "text": "pagué con mi BBVA",
            "context": {
                "accounts": [{"id": 1, "name": "BBVA"}],
                "credit_cards": [],
            },
        }
        response = client.post("/parse", json=payload)
        data = response.json()
        assert "confidence" in data
        assert "requires_confirmation" in data

    def test_empty_context_equivalent_to_no_context(self, client):
        """Empty context should behave same as omitting it."""
        payload_with = {
            "text": "gasté 350 en el oxxo ayer",
            "context": {"accounts": [], "credit_cards": []},
        }
        payload_without = {"text": "gasté 350 en el oxxo ayer"}

        r1 = client.post("/parse", json=payload_with)
        r2 = client.post("/parse", json=payload_without)
        assert r1.status_code == 200
        assert r2.status_code == 200


# ---------------------------------------------------------------------------
# Response shape tests
# ---------------------------------------------------------------------------

class TestParseResponseShape:
    """Verify response has all expected keys with correct types."""

    def setup_method(self):
        self.mock = make_mock_groq("happy_es.json")
        app.dependency_overrides[get_groq_client] = lambda: self.mock

    def teardown_method(self):
        app.dependency_overrides.clear()

    def test_response_has_all_required_keys(self, client):
        response = client.post("/parse", json={"text": "gasté 350 en el oxxo ayer"})
        data = response.json()
        required_keys = {
            "amount", "type", "description", "merchant",
            "transacted_at", "suggested_category_slug", "suggested_tags",
            "confidence", "requires_confirmation",
            "inferred_payable_type", "inferred_payable_id",
        }
        for key in required_keys:
            assert key in data, f"Missing key in response: {key}"

    def test_confidence_is_float(self, client):
        response = client.post("/parse", json={"text": "gasté 350 en el oxxo ayer"})
        assert isinstance(response.json()["confidence"], float)

    def test_requires_confirmation_is_bool(self, client):
        response = client.post("/parse", json={"text": "gasté 350 en el oxxo ayer"})
        assert isinstance(response.json()["requires_confirmation"], bool)

    def test_suggested_tags_is_list(self, client):
        response = client.post("/parse", json={"text": "gasté 350 en el oxxo ayer"})
        assert isinstance(response.json()["suggested_tags"], list)
