import json

from groq import Groq

from app.exceptions import LLMUnavailableException, ParseFailedException
from app.models.llm_result import LLMParseResult


class GroqClient:
    def __init__(self, api_key: str, model: str):
        self._client = Groq(api_key=api_key)
        self._model = model

    def parse(self, system_prompt: str, user_message: str) -> LLMParseResult:
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
                response_format={"type": "json_object"},
                temperature=0.1,
            )
            raw_json = response.choices[0].message.content
            data = json.loads(raw_json)
            return LLMParseResult(**data)
        except (json.JSONDecodeError, TypeError, ValueError) as e:
            raise ParseFailedException(f"LLM returned invalid schema: {e}") from e
        except Exception as e:
            raise LLMUnavailableException(f"Groq API error: {e}") from e
