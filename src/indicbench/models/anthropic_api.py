"""Claude models through the official SDK (`pip install "indicbench[anthropic]"`).

Sampling parameters are not sent, because current Claude models reject them; use `effort`
to control reasoning depth. Server-side refusal fallbacks are deliberately left off: they
would answer with a different model than the one being measured.
"""

from __future__ import annotations

from .base import Generation, ModelClient, ModelError, provider


@provider("anthropic")
class AnthropicClient(ModelClient):
    def __init__(
        self,
        name: str,
        model: str,
        effort: str | None = "medium",
        max_tokens: int = 32000,
        max_retries: int = 4,
    ):
        super().__init__(name, model)
        try:
            import anthropic
        except ImportError as error:
            raise ModelError('install the SDK with: pip install "indicbench[anthropic]"') from error
        self._sdk = anthropic
        self._client = anthropic.Anthropic(max_retries=max_retries)
        self.request = {"model": model, "max_tokens": max_tokens}
        if effort:  # leave it out for models without effort support
            self.request["output_config"] = {"effort": effort}

    def generate(self, prompt: str, item: dict | None = None, lang: str = "en") -> Generation:
        try:
            with self._client.messages.stream(
                **self.request, messages=[{"role": "user", "content": prompt}]
            ) as stream:
                message = stream.get_final_message()
        except self._sdk.APIStatusError as error:
            raise ModelError(f"HTTP {error.status_code}: {error.message}") from error
        except self._sdk.APIConnectionError as error:
            raise ModelError(f"connection error: {error}") from error
        return Generation(
            text="".join(b.text for b in message.content if b.type == "text"),
            finish={"max_tokens": "length", "refusal": "refusal"}.get(message.stop_reason, "stop"),
            prompt_tokens=message.usage.input_tokens,
            output_tokens=message.usage.output_tokens,
        )
