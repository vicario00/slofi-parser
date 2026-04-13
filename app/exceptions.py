class LLMUnavailableException(Exception):
    """Raised when Groq is unreachable, returns 503, 429, or times out."""


class ParseFailedException(Exception):
    """Raised when the LLM returns unparseable output or a schema-invalid response."""
