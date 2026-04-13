"""
Unit tests for ConfidenceScorer.

Key facts verified from source:
- FIELD_WEIGHTS: amount=0.35, transacted_at=0.25, type=0.20, description=0.10, category=0.10
- Hard override: amount is None → (0.0, True) regardless of raw_confidence
- description is Optional[str] — None is handled (no weight added)
- category weight added only if suggested_category != "others" AND is not None
- formula: final = round(raw_confidence * completeness, 4)
- requires_confirmation: True if final < threshold (default 0.75)
"""

import pytest

from app.models.llm_result import LLMParseResult
from app.services.confidence_scorer import ConfidenceScorer


def make_result(**kwargs) -> LLMParseResult:
    """Helper — builds an LLMParseResult with sensible defaults."""
    defaults = {
        "amount": 100.0,
        "type": "expense",
        "description": "Test transaction",
        "transacted_at": "2026-04-13",
        "suggested_category": "food_dining",
        "raw_confidence": 1.0,
    }
    defaults.update(kwargs)
    return LLMParseResult(**defaults)


class TestConfidenceScorerAmountNone:
    """Hard override: amount=None always yields (0.0, True)."""

    def test_amount_none_returns_zero(self):
        scorer = ConfidenceScorer()
        result = make_result(amount=None, raw_confidence=0.99)
        confidence, requires = scorer.score(result)
        assert confidence == 0.0

    def test_amount_none_requires_confirmation(self):
        scorer = ConfidenceScorer()
        result = make_result(amount=None, raw_confidence=0.99)
        _, requires = scorer.score(result)
        assert requires is True

    def test_amount_none_ignores_raw_confidence(self):
        scorer = ConfidenceScorer()
        for raw in [0.0, 0.5, 1.0]:
            result = make_result(amount=None, raw_confidence=raw)
            confidence, _ = scorer.score(result)
            assert confidence == 0.0, f"Expected 0.0 for raw={raw}, got {confidence}"


class TestConfidenceScorerAllFields:
    """All fields present → completeness = 1.0 → final = raw_confidence × 1.0."""

    def test_all_fields_completeness_one(self):
        scorer = ConfidenceScorer()
        result = make_result(
            amount=100.0,
            type="expense",
            description="Full transaction",
            transacted_at="2026-04-13",
            suggested_category="food_dining",  # not "others"
            raw_confidence=0.9,
        )
        confidence, _ = scorer.score(result)
        expected = round(0.9 * 1.0, 4)
        assert confidence == expected

    def test_all_fields_high_raw_no_confirmation(self):
        scorer = ConfidenceScorer(threshold=0.75)
        result = make_result(raw_confidence=0.9)
        _, requires = scorer.score(result)
        assert requires is False

    def test_all_fields_raw_one_gives_one(self):
        scorer = ConfidenceScorer()
        result = make_result(raw_confidence=1.0)
        confidence, _ = scorer.score(result)
        assert confidence == 1.0


class TestConfidenceScorerPartialFields:
    """Partial fields: only amount + description present (0.35 + 0.10 = 0.45 completeness)."""

    def test_partial_amount_description_only(self):
        scorer = ConfidenceScorer()
        result = make_result(
            amount=100.0,
            type=None,
            description="Partial",
            transacted_at=None,
            suggested_category="others",
            raw_confidence=1.0,
        )
        # completeness = amount(0.35) + description(0.10) = 0.45
        confidence, _ = scorer.score(result)
        expected = round(1.0 * 0.45, 4)
        assert confidence == pytest.approx(expected, abs=1e-4)

    def test_partial_requires_confirmation(self):
        scorer = ConfidenceScorer(threshold=0.75)
        result = make_result(
            amount=100.0,
            type=None,
            description="Partial",
            transacted_at=None,
            suggested_category="others",
            raw_confidence=0.5,
        )
        # completeness = 0.45 → final = 0.5 * 0.45 = 0.225 < 0.75
        _, requires = scorer.score(result)
        assert requires is True

    def test_description_none_excluded_from_completeness(self):
        scorer = ConfidenceScorer()
        # amount only → completeness = 0.35
        result = make_result(
            amount=100.0,
            type=None,
            description=None,
            transacted_at=None,
            suggested_category="others",
            raw_confidence=1.0,
        )
        confidence, _ = scorer.score(result)
        expected = round(1.0 * 0.35, 4)
        assert confidence == pytest.approx(expected, abs=1e-4)


class TestConfidenceScorerCategoryWeight:
    """category='others' gives no weight; any other valid slug gives 0.10."""

    def test_others_category_no_weight(self):
        scorer = ConfidenceScorer()
        result_others = make_result(
            amount=100.0,
            type="expense",
            description="Test",
            transacted_at="2026-04-13",
            suggested_category="others",
            raw_confidence=1.0,
        )
        # completeness without category weight = 0.35+0.25+0.20+0.10 = 0.90
        confidence, _ = scorer.score(result_others)
        expected = round(1.0 * 0.90, 4)
        assert confidence == pytest.approx(expected, abs=1e-4)

    def test_valid_category_adds_weight(self):
        scorer = ConfidenceScorer()
        result_cat = make_result(
            amount=100.0,
            type="expense",
            description="Test",
            transacted_at="2026-04-13",
            suggested_category="food_dining",  # valid slug
            raw_confidence=1.0,
        )
        # completeness = 0.35+0.25+0.20+0.10+0.10 = 1.00
        confidence, _ = scorer.score(result_cat)
        assert confidence == 1.0

    def test_category_difference_between_others_and_valid(self):
        scorer = ConfidenceScorer()
        base = dict(
            amount=100.0,
            type="expense",
            description="Test",
            transacted_at="2026-04-13",
            raw_confidence=0.8,
        )
        conf_others, _ = scorer.score(make_result(**base, suggested_category="others"))
        conf_valid, _ = scorer.score(
            make_result(**base, suggested_category="transport")
        )
        assert conf_valid > conf_others

    def test_null_category_treated_as_no_weight(self):
        scorer = ConfidenceScorer()
        result = make_result(
            amount=100.0,
            type="expense",
            description="Test",
            transacted_at="2026-04-13",
            suggested_category=None,
            raw_confidence=1.0,
        )
        # None is falsy → no category weight → completeness = 0.90
        confidence, _ = scorer.score(result)
        expected = round(1.0 * 0.90, 4)
        assert confidence == pytest.approx(expected, abs=1e-4)


class TestConfidenceScorerThreshold:
    """requires_confirmation = final < threshold."""

    def test_exactly_at_threshold_no_confirmation(self):
        scorer = ConfidenceScorer(threshold=0.75)
        # All fields → completeness = 1.0 → need raw_confidence = 0.75
        result = make_result(raw_confidence=0.75)
        _, requires = scorer.score(result)
        # 0.75 < 0.75 is False → no confirmation needed
        assert requires is False

    def test_just_below_threshold_requires_confirmation(self):
        scorer = ConfidenceScorer(threshold=0.75)
        result = make_result(raw_confidence=0.74)
        _, requires = scorer.score(result)
        assert requires is True

    def test_custom_threshold(self):
        scorer = ConfidenceScorer(threshold=0.5)
        result = make_result(raw_confidence=0.6)  # 0.6 * 1.0 = 0.6 >= 0.5
        _, requires = scorer.score(result)
        assert requires is False


@pytest.mark.parametrize(
    "raw_confidence, amount, type_, transacted_at, category, expected_completeness",
    [
        # All fields → 1.0
        (0.9, 100.0, "expense", "2026-04-13", "food_dining", 1.0),
        # No category weight (others) → 0.90
        (0.9, 100.0, "expense", "2026-04-13", "others", 0.90),
        # No transacted_at → 0.75
        (0.9, 100.0, "expense", None, "food_dining", 0.75),
        # No type → 0.80
        (0.9, 100.0, None, "2026-04-13", "food_dining", 0.80),
        # amount + description only (description="Test" is always passed) → 0.45
        (1.0, 100.0, None, None, "others", 0.45),
    ],
)
def test_completeness_parametrized(
    raw_confidence, amount, type_, transacted_at, category, expected_completeness
):
    scorer = ConfidenceScorer()
    result = make_result(
        amount=amount,
        type=type_,
        description="Test",
        transacted_at=transacted_at,
        suggested_category=category,
        raw_confidence=raw_confidence,
    )
    confidence, _ = scorer.score(result)
    expected = round(raw_confidence * expected_completeness, 4)
    assert confidence == pytest.approx(expected, abs=1e-4)
