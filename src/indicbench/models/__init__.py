"""Model registry. `build_model(config)` turns one YAML entry into a client."""

from .base import PROVIDERS, Generation, ModelClient, ModelError, build_model
from . import anthropic_api, ollama, openai_compatible, simulated  # noqa: F401  (registration)

__all__ = ["PROVIDERS", "Generation", "ModelClient", "ModelError", "build_model"]
