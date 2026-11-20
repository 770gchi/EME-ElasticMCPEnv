import pytest

from hybrid_mcp_rl.benchmarks import LLMBenchmarkProtocol


def protocol():
    return LLMBenchmarkProtocol(
        provider_base_url="https://provider.test",
        model="model",
        modes=("direct", "trace_rag", "worldbook"),
        temperature=0.0,
        max_tokens=8192,
        top_k=1,
        max_prompt_chars=200_000,
        max_repairs=1,
        timeout_seconds=60,
        retry_attempts=3,
        construction_sha256="a" * 64,
        environment_sha256="b" * 64,
    )


def test_protocol_round_trip_has_stable_verified_hash_and_no_credentials():
    original = protocol()
    encoded = original.to_dict()

    assert LLMBenchmarkProtocol.from_dict(encoded) == original
    assert encoded["configuration_hash"] == original.configuration_hash
    assert "key" not in str(encoded).lower()


def test_protocol_rejects_tampering_unknown_fields_and_duplicate_modes():
    tampered = protocol().to_dict()
    tampered["top_k"] = 3
    with pytest.raises(ValueError, match="hash mismatch"):
        LLMBenchmarkProtocol.from_dict(tampered)

    unknown = protocol().to_dict() | {"api_key": "secret"}
    with pytest.raises(ValueError, match="unknown"):
        LLMBenchmarkProtocol.from_dict(unknown)

    with pytest.raises(ValueError, match="unique"):
        LLMBenchmarkProtocol(
            provider_base_url="https://provider.test", model="model", modes=("direct", "direct"), temperature=0, max_tokens=1,
            top_k=1, max_prompt_chars=1000, max_repairs=0,
            timeout_seconds=60, retry_attempts=3,
            construction_sha256="a" * 64, environment_sha256="b" * 64,
        )
