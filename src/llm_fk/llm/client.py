"""One OpenAI-compatible Chat Completions transport for all four agents."""
from dataclasses import dataclass, field
import os
from threading import BoundedSemaphore


@dataclass
class ModelResponse:
    content: str
    usage: dict = field(default_factory=dict)
    response_id: str | None = None
    finish_reason: str | None = None


class OpenAIClient:
    def __init__(self, config):
        from openai import OpenAI
        key = os.environ.get(config.api_key_env)
        if not key:
            raise ValueError(f"Set {config.api_key_env} before running detection")
        self.config = config
        self._limit = BoundedSemaphore(config.concurrency)
        self._client = OpenAI(api_key=key, base_url=config.base_url or "https://api.openai.com/v1",
                              timeout=config.timeout, max_retries=config.max_retries)

    def complete(self, messages, *, agent):
        with self._limit:
            response = self._client.chat.completions.create(
                model=self.config.model, messages=messages, **self.config.parameters)
        choice = response.choices[0] if response.choices else None
        usage = response.usage
        return ModelResponse(choice.message.content or "" if choice else "",
                             {"input_tokens": usage.prompt_tokens, "output_tokens": usage.completion_tokens,
                              "total_tokens": usage.total_tokens} if usage else {},
                             response.id, choice.finish_reason if choice else None)

    def close(self):
        self._client.close()
