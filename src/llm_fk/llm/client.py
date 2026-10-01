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
    response_error: str | None = None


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
        choices = getattr(response, "choices", None)
        choice = choices[0] if choices else None
        message = getattr(choice, "message", None)
        content = getattr(message, "content", None)
        # Missing responses and refusals are not explicit empty-text decisions.
        # Record only a category, never provider refusal text or response bodies.
        error = ("missing_choice" if choice is None else
                 "missing_message" if message is None else
                 "refusal" if getattr(message, "refusal", None) else
                 "missing_content" if content is None else None)
        usage = getattr(response, "usage", None)
        return ModelResponse(content if content is not None else "",
                             {"input_tokens": usage.prompt_tokens, "output_tokens": usage.completion_tokens,
                              "total_tokens": usage.total_tokens} if usage else {},
                             getattr(response, "id", None), getattr(choice, "finish_reason", None), error)

    def close(self):
        self._client.close()
