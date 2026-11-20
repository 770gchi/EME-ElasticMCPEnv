"""Frozen, non-secret configuration for comparable LLM benchmark runs."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any

from .llm import LLM_WORLD_MODEL_PROMPT_VERSION


PROTOCOL_SCHEMA_VERSION = 1
SUPPORTED_LLM_MODES = ("direct", "trace_rag", "worldbook")


@dataclass(frozen=True, slots=True)
class LLMBenchmarkProtocol:
    provider_base_url: str
    model: str
    modes: tuple[str, ...]
    temperature: float
    max_tokens: int
    top_k: int
    max_prompt_chars: int
    max_repairs: int
    timeout_seconds: float
    retry_attempts: int
    construction_sha256: str
    environment_sha256: str
    prompt_version: str = LLM_WORLD_MODEL_PROMPT_VERSION
    schema_version: int = PROTOCOL_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not self.provider_base_url.startswith(("https://", "http://")) or not self.model or not self.modes or set(self.modes) - set(SUPPORTED_LLM_MODES):
            raise ValueError("invalid model or modes")
        if len(self.modes) != len(set(self.modes)):
            raise ValueError("modes must be unique")
        if self.temperature < 0 or self.max_tokens < 1 or self.top_k < 0 or self.max_prompt_chars < 1000:
            raise ValueError("invalid generation configuration")
        if self.max_repairs not in {0, 1}:
            raise ValueError("max_repairs must be 0 or 1")
        if self.timeout_seconds <= 0 or self.retry_attempts < 1:
            raise ValueError("invalid timeout or retry policy")
        if any(len(value) != 64 or any(character not in "0123456789abcdef" for character in value) for value in (self.construction_sha256, self.environment_sha256)):
            raise ValueError("input hashes must be SHA-256 hex digests")
        if self.prompt_version != LLM_WORLD_MODEL_PROMPT_VERSION or self.schema_version != PROTOCOL_SCHEMA_VERSION:
            raise ValueError("unsupported protocol or prompt version")

    def payload(self) -> dict[str, Any]:
        value = asdict(self)
        value["modes"] = list(self.modes)
        return value

    @property
    def configuration_hash(self) -> str:
        encoded = json.dumps(self.payload(), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        return hashlib.sha256(encoded).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {**self.payload(), "configuration_hash": self.configuration_hash}

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "LLMBenchmarkProtocol":
        allowed = {
            "provider_base_url", "model", "modes", "temperature", "max_tokens", "top_k", "max_prompt_chars",
            "max_repairs", "timeout_seconds", "retry_attempts", "construction_sha256", "environment_sha256", "prompt_version",
            "schema_version", "configuration_hash",
        }
        if set(value) - allowed:
            raise ValueError("unknown protocol fields")
        expected_hash = value.get("configuration_hash")
        kwargs = {key: item for key, item in value.items() if key != "configuration_hash"}
        kwargs["modes"] = tuple(kwargs.get("modes", ()))
        protocol = cls(**kwargs)
        if expected_hash != protocol.configuration_hash:
            raise ValueError("protocol configuration hash mismatch")
        return protocol
