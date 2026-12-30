"""Local models served by Ollama."""

from __future__ import annotations

from typing import Any

import httpx

from .base import Generation, ModelClient, ModelError, post_json, provider


@provider("ollama")
class OllamaClient(ModelClient):
    def __init__(
        self,
        name: str,
        model: str,
        base_url: str = "http://localhost:11434",
        temperature: float = 0.0,
        seed: int = 0,
        max_tokens: int = 256,
        num_ctx: int = 4096,
        num_thread: int | None = None,
        think: bool | None = None,
        timeout: float = 600,
    ):
        super().__init__(name, model)
        self.base_url, self.timeout, self.think = base_url.rstrip("/"), timeout, think
        self.request_options = {
            "temperature": temperature,
            "seed": seed,
            "num_predict": max_tokens,
            "num_ctx": num_ctx,
        }
        if num_thread:  # leave cores free on a shared machine
            self.request_options["num_thread"] = num_thread

    def generate(self, prompt: str, item: dict | None = None, lang: str = "en") -> Generation:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": self.request_options,
        }
        if self.think is not None:
            body["think"] = self.think
        data = post_json(f"{self.base_url}/api/chat", body, {}, self.timeout)
        prompt_tokens = data.get("prompt_eval_count")
        limit = self.request_options["num_ctx"] - self.request_options["num_predict"]
        # Ollama drops the start of an over-long prompt without an error. Indic text takes
        # more tokens, so that would look exactly like a cross-lingual gap.
        if prompt_tokens and prompt_tokens > limit:
            raise ModelError(f"prompt has {prompt_tokens} tokens, over the limit of {limit}")
        return Generation(
            text=data["message"]["content"],
            finish="length" if data.get("done_reason") == "length" else "stop",
            prompt_tokens=prompt_tokens,
            output_tokens=data.get("eval_count"),
        )

    def fingerprint(self) -> dict[str, Any]:
        try:
            tags = httpx.get(f"{self.base_url}/api/tags", timeout=10).json()["models"]
            version = httpx.get(f"{self.base_url}/api/version", timeout=10).json()["version"]
        except httpx.HTTPError as error:
            raise ModelError(f"Ollama is not reachable at {self.base_url}: {error}") from error
        for tag in tags:
            if tag["name"] in (self.model, f"{self.model}:latest"):
                return {
                    "digest": tag["digest"],
                    "parameters": tag["details"]["parameter_size"],
                    "quantization": tag["details"]["quantization_level"],
                    "ollama_version": version,
                }
        raise ModelError(f"model {self.model!r} is not pulled; run: ollama pull {self.model}")
