"""DeepSeek Chat Completions transport implemented with the Python standard library."""

from __future__ import annotations

import json
import socket
import time
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .provider import (
    GenerationRequest,
    GenerationResponse,
    OpenAICompatibleSettings,
    ProviderCapabilities,
    ProviderError,
    ProviderUsage,
)


class DeepSeekProvider:
    name = "deepseek"
    version = "chat-completions-v1"

    def __init__(self, settings: OpenAICompatibleSettings, *, opener: Callable[..., Any] = urlopen, environ: dict[str, str] | None = None) -> None:
        self.settings = settings
        self.opener = opener
        self.environ = environ

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(self.name, self.version, True, False)

    @staticmethod
    def _http_error(code: int, detail: str) -> ProviderError:
        safe_detail = detail[:500]
        if code == 401:
            return ProviderError("authentication", f"DeepSeek authentication failed ({code}): {safe_detail}")
        if code == 402:
            return ProviderError("configuration", f"DeepSeek account balance is insufficient ({code}): {safe_detail}")
        if code == 429:
            return ProviderError("rate_limit", f"DeepSeek rate limit reached ({code}): {safe_detail}", retryable=True)
        if code in {408, 504}:
            return ProviderError("timeout", f"DeepSeek request timed out ({code}): {safe_detail}", retryable=True)
        if code in {500, 502, 503}:
            return ProviderError("internal", f"DeepSeek service error ({code}): {safe_detail}", retryable=True)
        return ProviderError("invalid_response", f"DeepSeek rejected the request ({code}): {safe_detail}")

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        api_key = self.settings.resolve_api_key(self.environ)
        model = request.model or self.settings.model
        body: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": "Return valid JSON only. Do not include Markdown fences or explanatory prose."},
                {"role": "user", "content": request.prompt},
            ],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "stream": False,
        }
        if request.response_format == "json_object":
            body["response_format"] = {"type": "json_object"}
        endpoint = self.settings.base_url.rstrip("/") + "/chat/completions"
        http_request = Request(
            endpoint,
            data=json.dumps(body, ensure_ascii=False).encode(),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        started = time.perf_counter()
        try:
            with self.opener(http_request, timeout=request.timeout_seconds) as response:
                raw = response.read().decode("utf-8")
                header_request_id = response.headers.get("x-request-id")
        except HTTPError as exc:
            try:
                detail = exc.read().decode("utf-8", errors="replace")
            except Exception:
                detail = exc.reason or "HTTP error"
            raise self._http_error(exc.code, str(detail)) from exc
        except (TimeoutError, socket.timeout) as exc:
            raise ProviderError("timeout", "DeepSeek request timed out", retryable=True) from exc
        except URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise ProviderError("timeout", "DeepSeek request timed out", retryable=True) from exc
            raise ProviderError("transport", f"DeepSeek transport error: {type(exc.reason).__name__}", retryable=True) from exc
        except OSError as exc:
            raise ProviderError("transport", f"DeepSeek transport error: {type(exc).__name__}", retryable=True) from exc

        try:
            payload = json.loads(raw)
            text = payload["choices"][0]["message"]["content"]
            if not isinstance(text, str) or not text:
                raise TypeError("empty assistant content")
            usage = payload.get("usage") or {}
            request_id = header_request_id or payload.get("id")
        except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            raise ProviderError("invalid_response", f"Invalid DeepSeek response schema: {exc}") from exc
        return GenerationResponse(
            text=text,
            provider=self.name,
            provider_version=self.version,
            model=payload.get("model", model),
            usage=ProviderUsage(int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0)), 0.0),
            latency_ms=round((time.perf_counter() - started) * 1000, 6),
            request_id=request_id,
        )
