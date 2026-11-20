"""Provider-neutral generation contracts and an API-free deterministic mock."""

from __future__ import annotations

import hashlib
import os
import threading
import time
import tempfile
import json
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Literal, Protocol
from pathlib import Path


@dataclass(frozen=True, slots=True)
class GenerationRequest:
    prompt: str
    model: str | None = None
    temperature: float = 0.0
    max_tokens: int = 4096
    seed: int | None = None
    response_format: Literal["json_object", "text"] = "json_object"
    timeout_seconds: float = 60.0

    @property
    def prompt_hash(self) -> str:
        return hashlib.sha256(self.prompt.encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class ProviderUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class GenerationResponse:
    text: str
    provider: str
    provider_version: str
    model: str | None
    usage: ProviderUsage = field(default_factory=ProviderUsage)
    latency_ms: float = 0.0
    request_id: str | None = None
    attempts: int = 1
    cache_hit: bool = False

    def to_dict(self, *, include_text: bool = False) -> dict[str, Any]:
        value = asdict(self)
        if not include_text:
            value["response_sha256"] = hashlib.sha256(value.pop("text").encode()).hexdigest()
        return value


@dataclass(frozen=True, slots=True)
class ProviderCapabilities:
    name: str
    version: str
    supports_json: bool
    supports_seed: bool


class ProviderError(RuntimeError):
    def __init__(self, category: Literal["configuration", "authentication", "rate_limit", "timeout", "transport", "invalid_response", "internal"], message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.category = category
        self.retryable = retryable


class ProviderNotConfigured(ProviderError):
    def __init__(self, message: str = "No external text provider is configured") -> None:
        super().__init__("configuration", message, retryable=False)


class TextProvider(Protocol):
    def capabilities(self) -> ProviderCapabilities: ...

    def generate(self, request: GenerationRequest) -> GenerationResponse: ...


MockItem = str | GenerationResponse | Exception | Callable[[GenerationRequest], str | GenerationResponse]


class MockTextProvider:
    """Scriptable provider used by local generation and failure-path tests."""

    def __init__(self, responses: Iterable[MockItem], *, name: str = "mock", version: str = "1") -> None:
        self._responses = iter(responses)
        self.name = name
        self.version = version
        self.requests: list[GenerationRequest] = []

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(self.name, self.version, True, True)

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.requests.append(request)
        started = time.perf_counter()
        try:
            item = next(self._responses)
        except StopIteration as exc:
            raise ProviderError("internal", "Mock provider has no response remaining") from exc
        if isinstance(item, Exception):
            raise item
        if callable(item):
            item = item(request)
        if isinstance(item, GenerationResponse):
            return item
        tokens_in = len(request.prompt.split())
        tokens_out = len(item.split())
        return GenerationResponse(
            item,
            self.name,
            self.version,
            request.model or "mock-model",
            ProviderUsage(tokens_in, tokens_out, 0.0),
            round((time.perf_counter() - started) * 1000, 6),
            f"mock-{len(self.requests)}",
        )


@dataclass(frozen=True, slots=True)
class ProviderRetryPolicy:
    max_attempts: int = 3
    backoff_seconds: float = 0.0

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        if self.backoff_seconds < 0:
            raise ValueError("backoff_seconds cannot be negative")


class RetryingProvider:
    """Bounded retry wrapper; it never retries permanent/provider-policy errors."""

    def __init__(self, provider: TextProvider, policy: ProviderRetryPolicy | None = None, *, sleeper: Callable[[float], None] = time.sleep) -> None:
        self.provider = provider
        self.policy = policy or ProviderRetryPolicy()
        self.sleeper = sleeper

    def capabilities(self) -> ProviderCapabilities:
        return self.provider.capabilities()

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        for attempt in range(1, self.policy.max_attempts + 1):
            try:
                return replace(self.provider.generate(request), attempts=attempt)
            except ProviderError as exc:
                if not exc.retryable or attempt == self.policy.max_attempts:
                    raise
                if self.policy.backoff_seconds:
                    self.sleeper(self.policy.backoff_seconds * attempt)
        raise AssertionError("unreachable")


class RateLimitedProvider:
    """Thread-safe fixed-spacing limiter kept outside vendor-specific transports."""

    def __init__(
        self,
        provider: TextProvider,
        requests_per_minute: float,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if requests_per_minute <= 0:
            raise ValueError("requests_per_minute must be positive")
        self.provider = provider
        self.interval = 60.0 / requests_per_minute
        self.clock = clock
        self.sleeper = sleeper
        self._next_allowed = 0.0
        self._lock = threading.Lock()

    def capabilities(self) -> ProviderCapabilities:
        return self.provider.capabilities()

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        with self._lock:
            now = self.clock()
            wait = max(0.0, self._next_allowed - now)
            if wait:
                self.sleeper(wait)
                now = self.clock()
            self._next_allowed = max(now, self._next_allowed) + self.interval
        return self.provider.generate(request)


class FileCachedProvider:
    """Content-addressed response cache for reproducible paid-provider runs."""

    def __init__(self, provider: TextProvider, cache_dir: str | Path) -> None:
        self.provider = provider
        self.cache_dir = Path(cache_dir)

    def capabilities(self) -> ProviderCapabilities:
        return self.provider.capabilities()

    @staticmethod
    def _key(request: GenerationRequest) -> str:
        payload = {
            "prompt_hash": request.prompt_hash,
            "model": request.model,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "seed": request.seed,
            "response_format": request.response_format,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        key = self._key(request)
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            value = json.loads(path.read_text(encoding="utf-8"))
            return GenerationResponse(
                text=value["text"],
                provider=value["provider"],
                provider_version=value["provider_version"],
                model=value.get("model"),
                usage=ProviderUsage(**value.get("usage", {})),
                latency_ms=float(value.get("latency_ms", 0.0)),
                request_id=value.get("request_id"),
                attempts=int(value.get("attempts", 1)),
                cache_hit=True,
            )
        response = self.provider.generate(request)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        content = json.dumps(response.to_dict(include_text=True), ensure_ascii=False, sort_keys=True) + "\n"
        descriptor, temporary = tempfile.mkstemp(prefix=f".{key}.", dir=self.cache_dir, text=True)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        except BaseException:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
            raise
        return response


@dataclass(frozen=True, slots=True)
class OpenAICompatibleSettings:
    """Non-secret connection settings for an OpenAI-compatible HTTP adapter."""

    base_url: str
    model: str
    api_key_env: str = "HYBRID_LLM_API_KEY"
    timeout_seconds: float = 60.0
    requests_per_minute: float = 60.0

    def __post_init__(self) -> None:
        if not self.base_url.startswith(("https://", "http://")):
            raise ValueError("base_url must be an HTTP(S) URL")
        if not self.model:
            raise ValueError("model is required")
        if self.timeout_seconds <= 0 or self.requests_per_minute <= 0:
            raise ValueError("timeout and requests_per_minute must be positive")

    @classmethod
    def from_environment(cls, environ: dict[str, str] | None = None) -> "OpenAICompatibleSettings":
        values = environ if environ is not None else os.environ
        base_url = values.get("HYBRID_LLM_BASE_URL")
        model = values.get("HYBRID_LLM_MODEL")
        if not base_url or not model:
            raise ProviderNotConfigured("HYBRID_LLM_BASE_URL and HYBRID_LLM_MODEL are required")
        return cls(
            base_url,
            model,
            values.get("HYBRID_LLM_API_KEY_ENV", "HYBRID_LLM_API_KEY"),
            float(values.get("HYBRID_LLM_TIMEOUT_SECONDS", "60")),
            float(values.get("HYBRID_LLM_REQUESTS_PER_MINUTE", "60")),
        )

    def resolve_api_key(self, environ: dict[str, str] | None = None) -> str:
        values = environ if environ is not None else os.environ
        key = values.get(self.api_key_env)
        if not key:
            raise ProviderNotConfigured(f"API key environment variable is not set: {self.api_key_env}")
        return key

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_local_environment(path: str | Path = ".env.local", environ: dict[str, str] | None = None) -> bool:
    """Load only HYBRID_LLM_* keys from a private local file without logging values."""

    source = Path(path)
    if not source.exists():
        return False
    if source.stat().st_mode & 0o077:
        raise ProviderNotConfigured(f"Local environment file must not be group/world accessible: {source}")
    target = environ if environ is not None else os.environ
    for number, raw in enumerate(source.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        key, separator, value = line.partition("=")
        key = key.strip()
        if not separator or not key.startswith("HYBRID_LLM_"):
            raise ProviderNotConfigured(f"Invalid local environment entry on line {number}")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        target.setdefault(key, value)
    return True


def write_local_environment(
    api_key: str,
    path: str | Path = ".env.local",
    *,
    base_url: str = "https://api.deepseek.com",
    model: str = "deepseek-flash",
) -> Path:
    """Atomically write a private local provider config; never return or log the key."""

    if not api_key.startswith("sk-") or len(api_key) < 8:
        raise ValueError("DeepSeek API key must start with sk-")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(
        (
            f"HYBRID_LLM_BASE_URL={base_url}",
            f"HYBRID_LLM_MODEL={model}",
            f"HYBRID_LLM_API_KEY={api_key}",
            "",
        )
    )
    descriptor, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent, text=True)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        destination.chmod(0o600)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    return destination

