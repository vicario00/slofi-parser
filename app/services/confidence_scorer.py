from app.models.llm_result import LLMParseResult

FIELD_WEIGHTS = {
    "amount": 0.35,
    "transacted_at": 0.25,
    "type": 0.20,
    "description": 0.10,
    "category": 0.10,  # penalized if suggested_category is null or "others"
}


class ConfidenceScorer:
    def __init__(self, threshold: float = 0.75):
        self.threshold = threshold

    def score(self, result: LLMParseResult) -> tuple[float, bool]:
        """Returns (confidence: float, requires_confirmation: bool)"""
        if result.amount is None:
            return 0.0, True

        completeness = 0.0
        if result.amount is not None:
            completeness += FIELD_WEIGHTS["amount"]
        if result.transacted_at is not None:
            completeness += FIELD_WEIGHTS["transacted_at"]
        if result.type is not None:
            completeness += FIELD_WEIGHTS["type"]
        if result.description is not None:
            completeness += FIELD_WEIGHTS["description"]
        if result.suggested_category and result.suggested_category != "others":
            completeness += FIELD_WEIGHTS["category"]

        final = result.raw_confidence * completeness
        return round(final, 4), final < self.threshold
