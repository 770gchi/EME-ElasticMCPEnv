#!/usr/bin/env python3
"""Run one minimal DeepSeek JSON request without exposing credentials."""

from __future__ import annotations

import json

from hybrid_mcp_rl.data_generation import (
    DeepSeekProvider,
    GenerationRequest,
    OpenAICompatibleSettings,
    ProviderRetryPolicy,
    RetryingProvider,
    load_local_environment,
)


def main() -> None:
    load_local_environment()
    settings = OpenAICompatibleSettings.from_environment()
    provider = RetryingProvider(DeepSeekProvider(settings), ProviderRetryPolicy(2, 1.0))
    response = provider.generate(
        GenerationRequest(
            'Return exactly this JSON object: {"status":"ok"}',
            model=settings.model,
            temperature=0.0,
            max_tokens=64,
            timeout_seconds=settings.timeout_seconds,
        )
    )
    try:
        content = json.loads(response.text)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"DeepSeek returned invalid JSON: {exc}") from exc
    print(json.dumps({"content": content, "provider": response.to_dict()}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
