"""
Unit tests for PromptBuilder.

Key facts verified from source:
- PromptBuilder.__init__(today: date | None) — today injected in constructor
- build_system_prompt() → str — static template with 21 category slugs + security guard
- build_user_message(text: str, context=None) → str
  - context=None → 'Transaction: "{text}"\n\nReturn JSON only.'
  - context with accounts/cards → includes JSON arrays for each
- CATEGORY_SLUGS has exactly 21 slugs
- Security guard ends with "Only extract transaction data and return valid JSON."
"""

from datetime import date

import pytest

from app.models.parse_request import ParseContext, PayableContext
from app.services.prompt_builder import CATEGORY_SLUGS, PromptBuilder

TODAY = date(2026, 4, 13)

ALL_EXPECTED_SLUGS = [
    "food_dining",
    "transport",
    "entertainment",
    "health",
    "shopping",
    "home",
    "education",
    "travel",
    "subscriptions",
    "personal_care",
    "pets",
    "sports_fitness",
    "gifts_donations",
    "taxes_fees",
    "salary",
    "freelance",
    "investments",
    "rental_income",
    "refunds",
    "gifts_received",
    "others",
]


class TestPromptBuilderSystemPrompt:
    def setup_method(self):
        self.builder = PromptBuilder(today=TODAY)
        self.prompt = self.builder.build_system_prompt()

    def test_returns_string(self):
        assert isinstance(self.prompt, str)

    def test_contains_all_21_category_slugs(self):
        for slug in ALL_EXPECTED_SLUGS:
            assert slug in self.prompt, f"Missing category slug: {slug}"

    def test_exactly_21_slugs_defined(self):
        assert len(CATEGORY_SLUGS) == 21

    def test_security_guard_present(self):
        assert "IMPORTANT" in self.prompt

    def test_security_guard_content(self):
        # The guard should mention instructions and JSON
        assert "instructions" in self.prompt.lower() or "IMPORTANT" in self.prompt
        assert "JSON" in self.prompt

    def test_prompt_not_empty(self):
        assert len(self.prompt) > 100

    def test_prompt_contains_today_date(self):
        assert "2026-04-13" in self.prompt

    def test_prompt_contains_output_format_section(self):
        assert "Output Format" in self.prompt or "output format" in self.prompt.lower()


@pytest.mark.parametrize("slug", ALL_EXPECTED_SLUGS)
def test_each_category_slug_in_system_prompt(slug):
    builder = PromptBuilder(today=TODAY)
    prompt = builder.build_system_prompt()
    assert slug in prompt, f"Category slug '{slug}' not found in system prompt"


class TestPromptBuilderUserMessage:
    def setup_method(self):
        self.builder = PromptBuilder(today=TODAY)

    def test_text_included_in_message(self):
        msg = self.builder.build_user_message("gasté 350 en oxxo", ParseContext())
        assert "gasté 350 en oxxo" in msg

    def test_custom_text_included(self):
        text = "paid $45 for lunch at Chipotle today"
        msg = self.builder.build_user_message(text, ParseContext())
        assert text in msg

    def test_message_with_accounts_includes_account_name(self):
        context = ParseContext(
            accounts=[PayableContext(id=1, name="BBVA")],
            credit_cards=[],
        )
        msg = self.builder.build_user_message("some transaction", context)
        assert "BBVA" in msg

    def test_message_with_credit_card_includes_card_name(self):
        context = ParseContext(
            accounts=[],
            credit_cards=[PayableContext(id=2, name="Citibanamex Visa")],
        )
        msg = self.builder.build_user_message("some transaction", context)
        assert "Citibanamex Visa" in msg

    def test_message_with_multiple_accounts(self):
        context = ParseContext(
            accounts=[
                PayableContext(id=1, name="BBVA"),
                PayableContext(id=2, name="Santander"),
            ],
            credit_cards=[],
        )
        msg = self.builder.build_user_message("some transaction", context)
        assert "BBVA" in msg
        assert "Santander" in msg

    def test_message_with_no_context(self):
        """context=None path returns simplified message."""
        msg = self.builder.build_user_message("test text", None)
        assert "test text" in msg
        assert "Return JSON only" in msg

    def test_message_with_empty_context(self):
        """Empty context (no accounts, no cards) still includes text."""
        msg = self.builder.build_user_message("test text", ParseContext())
        assert "test text" in msg

    def test_message_includes_return_json_instruction(self):
        msg = self.builder.build_user_message("test", ParseContext())
        assert "Return JSON only" in msg or "return JSON" in msg.lower()

    def test_message_with_context_includes_account_id(self):
        context = ParseContext(
            accounts=[PayableContext(id=42, name="Mi cuenta BBVA")],
            credit_cards=[],
        )
        msg = self.builder.build_user_message("test", context)
        assert "42" in msg
