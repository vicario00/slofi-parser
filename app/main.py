from fastapi import FastAPI
from fastapi.responses import JSONResponse

from app.exceptions import LLMUnavailableException, ParseFailedException
from app.routers import parse as parse_router

app = FastAPI(
    title="slofi-parser",
    version="0.1.0",
    description="Stateless LLM-powered financial transaction parser",
)


# ---------------------------------------------------------------------------
# Exception handlers
# ---------------------------------------------------------------------------

@app.exception_handler(LLMUnavailableException)
async def llm_unavailable_handler(request, exc: LLMUnavailableException):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.exception_handler(ParseFailedException)
async def parse_failed_handler(request, exc: ParseFailedException):
    return JSONResponse(status_code=422, content={"detail": str(exc)})


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health", tags=["health"])
async def health_check():
    return {"status": "ok"}


app.include_router(parse_router.router)
