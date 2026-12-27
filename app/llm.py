"""Minimal OpenAI-compatible LLM client with environment configuration."""

from dataclasses import dataclass
import json
import os
from typing import Any
from urllib import error, request


class LLMError(RuntimeError):
    """Base error for LLM configuration or request failures."""


class LLMConfigurationError(LLMError):
    """Raised when required LLM environment variables are missing."""


@dataclass(frozen=True)
class OpenAICompatibleConfig:
    base_url: str
    api_key: str
    model: str
    timeout: float = 30.0

    @property
    def endpoint(self) -> str:
        return f"{self.base_url.rstrip('/')}/chat/completions"


class OpenAICompatibleLLM:
    """Call an OpenAI-compatible ``/chat/completions`` endpoint via urllib."""

    def __init__(self, config: OpenAICompatibleConfig) -> None:
        self.config = config

    @classmethod
    def from_env(cls) -> "OpenAICompatibleLLM":
        api_key = os.getenv("LLM_API_KEY", "").strip()
        if not api_key:
            raise LLMConfigurationError(
                "LLM_API_KEY is not configured; set it before calling the LLM"
            )

        base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com").strip()
        model = os.getenv("LLM_MODEL", "deepseek-chat").strip()
        timeout_raw = os.getenv("LLM_TIMEOUT", "30")
        try:
            timeout = float(timeout_raw)
        except ValueError as exc:
            raise LLMConfigurationError("LLM_TIMEOUT must be a number") from exc
        if timeout <= 0:
            raise LLMConfigurationError("LLM_TIMEOUT must be greater than 0")

        return cls(
            OpenAICompatibleConfig(
                base_url=base_url,
                api_key=api_key,
                model=model,
                timeout=timeout,
            )
        )

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Return the assistant message, including optional ``tool_calls``."""
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": 0,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = request.Request(
            self.config.endpoint,
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json",
            },
        )

        try:
            with request.urlopen(req, timeout=self.config.timeout) as response:
                response_data = json.loads(response.read().decode("utf-8"))
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise LLMError(f"LLM request failed with HTTP {exc.code}: {detail}") from exc
        except (error.URLError, TimeoutError, OSError) as exc:
            raise LLMError(f"LLM request failed: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise LLMError("LLM returned invalid JSON") from exc

        try:
            message = response_data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("LLM response does not contain choices[0].message") from exc
        if not isinstance(message, dict):
            raise LLMError("LLM returned an invalid assistant message")

        content = message.get("content")
        tool_calls = message.get("tool_calls")
        if not tool_calls and (not isinstance(content, str) or not content.strip()):
            raise LLMError("LLM returned neither content nor tool calls")
        return message

    def chat(self, messages: list[dict[str, Any]]) -> str:
        message = self.complete(messages)
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise LLMError("LLM returned an empty answer")
        return content.strip()
