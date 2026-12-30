"""Any server that speaks the OpenAI chat-completions protocol.

This covers OpenAI, Gemini's compatibility endpoint, OpenRouter, Groq, Sarvam, Together
and self-hosted vLLM or llama.cpp servers. Set `base_url` and `api_key_env` per model.
"""

from __future__ import annotations

from typing import Any

from .base import Generation, ModelClient, ModelError, post_json, provider, read_key


@provider("openai_compatible")
class OpenAICompatibleClient(ModelClient):
    def __init__(
        self,
        name: str,
        model: str,
        base_url: str,
        api_key_env: str | None = None,
        temperature: float | None = None,
        max_tokens: int = 4096,
        max_tokens_field: str = "max_tokens",
        extra_body: dict[str, Any] | None = None,
        timeout: float = 600,
    ):
        super().__init__(name, model)
        self.url = f"{base_url.rstrip('/')}/chat/completions"
        self.api_key_env, self.timeout = api_key_env, timeout
        self.body = {"model": model, max_tokens_field: max_tokens, **(extra_body or {})}
        if temperature is not None:  # some reasoning models reject the field
            self.body["temperature"] = temperature

    def generate(self, prompt: str, item: dict | None = None, lang: str = "en") -> Generation:
        headers = {}
        if self.api_key_env:
            headers["Authorization"] = f"Bearer {read_key(self.api_key_env)}"
        body = {**self.body, "messages": [{"role": "user", "content": prompt}]}
        data = post_json(self.url, body, headers, self.timeout)
        try:
            choice = data["choices"][0]
        except (KeyError, IndexError) as error:
            raise ModelError(f"unexpected response: {str(data)[:300]}") from error
        usage = data.get("usage") or {}
        reason = choice.get("finish_reason")
        return Generation(
            text=choice["message"].get("content") or "",
            finish={"length": "length", "content_filter": "refusal"}.get(reason, "stop"),
            prompt_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
        )
