"""Recursive, deterministic redaction for externally persisted logs."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class RedactionPolicy:
    secret_fields: frozenset[str] = frozenset({"address", "token", "authorization", "api_key", "secret", "password"})
    identifier_fields: frozenset[str] = frozenset({"user_id", "email", "phone"})


class Redactor:
    def __init__(self, policy: RedactionPolicy | None = None) -> None:
        self.policy = policy or RedactionPolicy()

    @staticmethod
    def _pseudonym(value: Any) -> str:
        digest = hashlib.sha256(str(value).encode()).hexdigest()[:12]
        return f"<redacted:{digest}>"

    def redact(self, value: Any, *, parent_key: str | None = None) -> Any:
        if isinstance(value, dict):
            output: dict[str, Any] = {}
            for key, item in value.items():
                normalized = key.lower()
                output_key = self._pseudonym(key) if parent_key == "users" else key
                if normalized in self.policy.secret_fields or any(field in normalized for field in self.policy.secret_fields):
                    output[output_key] = "<redacted>"
                elif normalized in self.policy.identifier_fields:
                    output[output_key] = self._pseudonym(item)
                else:
                    output[output_key] = self.redact(item, parent_key=normalized)
            return output
        if isinstance(value, list):
            return [self.redact(item, parent_key=parent_key) for item in value]
        if isinstance(value, tuple):
            return [self.redact(item, parent_key=parent_key) for item in value]
        return value

