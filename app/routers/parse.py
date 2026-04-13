from fastapi import APIRouter, Depends

from app.config import Settings
from app.dependencies import GroqClientDep, get_settings
from app.models.parse_request import ParseRequest
from app.models.parse_response import ParseResponse
from app.services.confidence_scorer import ConfidenceScorer
from app.services.date_resolver import DateResolver
from app.services.prompt_builder import PromptBuilder

router = APIRouter(tags=["parse"])

VALID_SLUGS = {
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
}


@router.post("/parse", response_model=ParseResponse)
async def parse_transaction(
    request: ParseRequest,
    groq_client: GroqClientDep,
    settings: Settings = Depends(get_settings),
) -> ParseResponse:
    prompt_builder = PromptBuilder()
    scorer = ConfidenceScorer(threshold=settings.parser_confidence_threshold)
    date_resolver = DateResolver()

    system_prompt = prompt_builder.build_system_prompt()
    user_message = prompt_builder.build_user_message(request.text, request.context)

    # Call LLM
    llm_result = groq_client.parse(system_prompt, user_message)

    # Resolve date
    resolved_date = date_resolver.resolve(llm_result.transacted_at)

    # Score confidence
    confidence, requires_confirmation = scorer.score(llm_result)

    # Validate suggested_category is one of the 21 slugs, fallback to "others"
    category = llm_result.suggested_category if llm_result.suggested_category in VALID_SLUGS else "others"

    return ParseResponse(
        amount=llm_result.amount,
        type=llm_result.type,
        merchant=llm_result.merchant,
        description=llm_result.description,
        transacted_at=resolved_date,
        notes=llm_result.notes,
        suggested_category_slug=category,
        suggested_tags=llm_result.suggested_tags,
        confidence=confidence,
        requires_confirmation=requires_confirmation,
        inferred_payable_type=llm_result.inferred_payable_type,
        inferred_payable_id=llm_result.inferred_payable_id,
    )
