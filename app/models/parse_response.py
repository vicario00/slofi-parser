from typing import Literal, Optional

from pydantic import BaseModel


class ParseResponse(BaseModel):
    amount: Optional[float] = None
    type: Optional[Literal["income", "expense", "transfer"]] = None
    merchant: Optional[str] = None
    description: Optional[str] = None
    transacted_at: Optional[str] = None
    notes: Optional[str] = None
    suggested_category_slug: Optional[str] = None
    suggested_tags: list[str] = []
    confidence: float
    requires_confirmation: bool
    inferred_payable_type: Optional[Literal["account", "credit_card"]] = None
    inferred_payable_id: Optional[int] = None
