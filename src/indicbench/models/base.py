"""Provider-neutral model interface."""

from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx


class ModelError(RuntimeError):
    """The request produced no usable output. Recorded as an error, never as a wrong answer."""


@dataclass
class Generation:
    text: str
    finish: str = "stop"  # "stop", "length" or "refusal"
    prompt_tokens: int | None = None
    output_tokens: int | None = None


class ModelClient(ABC):
    """`name` identifies the model in results; `model` is the id sent to the provider."""

    def __init__(self, name: str, model: str, **options: Any):
        self.name, self.model, self.options = name, model, options

    @abstractmethod
    def generate(self, prompt: str, item: dict | None = None, lang: str = "en") -> Generation:
        """Answer one prompt. Only the simulated client may look at `item` and `lang`."""

    def fingerprint(self) -> dict[str, Any]:
        """Whatever pins the exact weights or version. Stored in the run manifest."""
        return {}


PROVIDERS: dict[str, type[ModelClient]] = {}


def provider(name: str) -> Callable[[type[ModelClient]], type[ModelClient]]:
    def add(cls: type[ModelClient]) -> type[ModelClient]:
        PROVIDERS[name] = cls
        return cls

    return add


def build_model(config: dict) -> ModelClient:
    config = dict(config)
    kind = config.pop("provider")
    if kind not in PROVIDERS:
        raise ValueError(f"unknown provider {kind!r}; available: {sorted(PROVIDERS)}")
    config.setdefault("name", config["model"])
    return PROVIDERS[kind](**config)


def read_key(env_var: str) -> str:
    key = os.environ.get(env_var)
    if not key:
        raise ModelError(f"environment variable {env_var} is not set")
    return key


def post_json(url: str, body: dict, headers: dict, timeout: float, retries: int = 4) -> dict:
    """POST with exponential backoff on connection errors, 408, 429 and 5xx."""
    for attempt in range(retries + 1):
        wait = 2.0**attempt
        try:
            response = httpx.post(url, json=body, headers=headers, timeout=timeout)
        except httpx.TransportError as error:
            problem = f"{type(error).__name__}: {error}"
        else:
            if response.is_success:
                return response.json()
            problem = f"HTTP {response.status_code}: {response.text[:300]}"
            if response.status_code not in (408, 429) and response.status_code < 500:
                raise ModelError(problem)
            try:
                wait = max(wait, float(response.headers.get("retry-after", 0)))
            except ValueError:
                pass
        if attempt < retries:
            time.sleep(min(wait, 60))
    raise ModelError(problem)
