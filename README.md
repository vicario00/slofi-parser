# slofi-parser

Stateless Python/FastAPI microservice that receives raw financial transaction text and returns structured JSON using Groq LLM.

## What it does

Receives a free-text description like `"gasté 350 en el oxxo ayer"` and returns:

```json
{
  "amount": 350.0,
  "type": "expense",
  "description": "Compra en Oxxo",
  "merchant": "Oxxo",
  "transacted_at": "2026-04-12",
  "suggested_category": "shopping",
  "suggested_tags": ["oxxo", "tienda"],
  "confidence": 0.81,
  "raw_confidence": 0.9,
  "notes": null
}
```

## How to run

```bash
# Copy env file and fill in your Groq key
cp .env.example .env

# Install dependencies (Python 3.12+)
pip install -e ".[dev]"

# Run the dev server
uvicorn app.main:app --reload --port 8001
```

## Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `GROQ_API_KEY` | *(required)* | Groq API key |
| `GROQ_MODEL` | `llama-3.1-8b-instant` | Groq model ID |
| `PARSER_CONFIDENCE_THRESHOLD` | `0.75` | Auto-save threshold (used by caller) |
| `PORT` | `8001` | Port the server listens on |

## API

### `GET /health`
Returns `{ "status": "ok" }`.

### `POST /parse`
```json
// Request
{ "text": "gasté 350 en el oxxo ayer", "lang": "es" }

// Response 200
{ "amount": 350.0, "type": "expense", ... "confidence": 0.81 }

// Response 503 — Groq unavailable
{ "error": "LLM_UNAVAILABLE" }

// Response 422 — unparseable LLM output
{ "error": "PARSE_FAILED" }
```

## Running tests

```bash
pytest tests/ -v
```
