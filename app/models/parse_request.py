from pydantic import BaseModel, Field


class PayableContext(BaseModel):
    id: int
    name: str  # alias only — never card numbers, balances, or CLABEs


class ParseContext(BaseModel):
    accounts: list[PayableContext] = []
    credit_cards: list[PayableContext] = []


class ParseRequest(BaseModel):
    text: str = Field(..., min_length=3, max_length=1000)
    context: ParseContext = Field(default_factory=ParseContext)
