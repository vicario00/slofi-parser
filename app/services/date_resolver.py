import dateparser
from datetime import date, datetime


class DateResolver:
    def __init__(self, today: date | None = None):
        self._today = today or date.today()

    def resolve(self, raw: str | None) -> str | None:
        """Resolves a raw date string to ISO 8601 (YYYY-MM-DD) or None."""
        if raw is None:
            return None
        # dateparser requires RELATIVE_BASE to be a datetime, not a date
        relative_base = datetime(self._today.year, self._today.month, self._today.day)
        # Try parsing as-is first
        parsed = dateparser.parse(
            raw,
            settings={
                "PREFER_DAY_OF_MONTH": "first",
                "RELATIVE_BASE": relative_base,
                "RETURN_AS_TIMEZONE_AWARE": False,
            },
        )
        if parsed:
            return parsed.date().isoformat()
        return None
