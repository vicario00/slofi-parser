"""
FastAPI dependency factories.

Each factory is designed to be overridable via app.dependency_overrides
for ergonomic test mocking without monkeypatching.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

from fastapi import Depends

from app.config import Settings

if TYPE_CHECKING:
    from app.services.groq_client import GroqClient


def get_settings() -> Settings:
    return Settings()


def get_groq_client(settings: Settings = Depends(get_settings)) -> "GroqClient":
    """
    Returns a GroqClient instance configured from settings.

    Override in tests via:
        app.dependency_overrides[get_groq_client] = lambda: MockGroqClient(...)
    """
    from app.services.groq_client import GroqClient as _GroqClient  # lazy import avoids circular refs

    return _GroqClient(api_key=settings.groq_api_key, model=settings.groq_model)


GroqClientDep = Annotated["GroqClient", Depends(get_groq_client)]
