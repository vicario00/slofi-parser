"""
Unit tests for DateResolver.

Key facts verified from source:
- DateResolver.__init__(today: date | None) — today injected in constructor
- DateResolver.resolve(raw: str | None) — raw parameter name
- RELATIVE_BASE uses self._today (a date object, not datetime)
- Pass-through: if already ISO YYYY-MM-DD, dateparser still parses it correctly
- Returns None if raw is None or dateparser returns None
"""

import re
from datetime import date

import pytest

from app.services.date_resolver import DateResolver

TODAY = date(2026, 4, 13)
ISO_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class TestDateResolverNone:
    def test_none_input_returns_none(self):
        resolver = DateResolver(today=TODAY)
        assert resolver.resolve(None) is None


class TestDateResolverISOPassthrough:
    def test_iso_date_returned_as_is(self):
        resolver = DateResolver(today=TODAY)
        assert resolver.resolve("2026-04-10") == "2026-04-10"

    def test_iso_date_different_year(self):
        resolver = DateResolver(today=TODAY)
        assert resolver.resolve("2025-01-01") == "2025-01-01"

    def test_iso_date_format_preserved(self):
        resolver = DateResolver(today=TODAY)
        result = resolver.resolve("2026-04-13")
        assert ISO_RE.match(result), f"Expected ISO format, got {result}"


class TestDateResolverRelativeSpanish:
    def test_ayer_resolves_to_yesterday(self):
        resolver = DateResolver(today=TODAY)
        result = resolver.resolve("ayer")
        assert result == "2026-04-12", f"Expected 2026-04-12, got {result}"

    def test_hoy_resolves_to_today(self):
        resolver = DateResolver(today=TODAY)
        result = resolver.resolve("hoy")
        assert result == "2026-04-13", f"Expected 2026-04-13, got {result}"


class TestDateResolverRelativeEnglish:
    def test_today_resolves_to_today(self):
        resolver = DateResolver(today=TODAY)
        result = resolver.resolve("today")
        assert result == "2026-04-13", f"Expected 2026-04-13, got {result}"

    def test_yesterday_resolves_to_yesterday(self):
        resolver = DateResolver(today=TODAY)
        result = resolver.resolve("yesterday")
        assert result == "2026-04-12", f"Expected 2026-04-12, got {result}"


class TestDateResolverGarbage:
    def test_garbage_does_not_raise(self):
        resolver = DateResolver(today=TODAY)
        # Should not raise — returns None or a valid ISO date
        result = resolver.resolve("garbage xyz 123$$")
        # Either None or a valid ISO date string — both are acceptable
        if result is not None:
            assert ISO_RE.match(result), f"If not None, must be ISO. Got: {result}"

    def test_garbage_returns_none_or_date(self):
        resolver = DateResolver(today=TODAY)
        result = resolver.resolve("xxxxxxxxxxx$$$$@@@@")
        assert result is None or ISO_RE.match(result)


class TestDateResolverDefaultToday:
    def test_uses_date_today_when_not_injected(self):
        """When today is not injected, resolver uses date.today() internally."""
        resolver = DateResolver()
        # "today" should resolve to today's actual date
        result = resolver.resolve("today")
        expected = date.today().isoformat()
        assert result == expected

    def test_today_injection_overrides_default(self):
        fixed_today = date(2025, 6, 15)
        resolver = DateResolver(today=fixed_today)
        result = resolver.resolve("today")
        assert result == "2025-06-15"


@pytest.mark.parametrize(
    "raw, today, expected",
    [
        (None, TODAY, None),
        ("2026-04-10", TODAY, "2026-04-10"),
        ("ayer", TODAY, "2026-04-12"),
        ("today", TODAY, "2026-04-13"),
        ("hoy", TODAY, "2026-04-13"),
        ("yesterday", TODAY, "2026-04-12"),
    ],
)
def test_date_resolver_parametrized(raw, today, expected):
    resolver = DateResolver(today=today)
    result = resolver.resolve(raw)
    assert result == expected
