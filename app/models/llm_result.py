from typing import Literal, Optional

from pydantic import BaseModel, Field


class LLMParseResult(BaseModel):
    amount: Optional[float] = None
    type: Optional[Literal["income", "expense", "transfer"]] = None
    merchant: Optional[str] = None
    description: Optional[str] = None
    transacted_at: Optional[str] = None  # ISO 8601 date or null
    notes: Optional[str] = None
    suggested_category: Optional[str] = None  # must be one of the 21 slugs or null
    suggested_tags: list[str] = []
    raw_confidence: float = Field(0.0, ge=0.0, le=1.0)  # LLM self-rating
    inferred_payable_type: Optional[Literal["account", "credit_card"]] = None
    inferred_payable_id: Optional[int] = None
    inferred_payable_confidence: float = Field(0.0, ge=0.0, le=1.0)
