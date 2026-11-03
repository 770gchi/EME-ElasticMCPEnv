import io
import json
import socket
from urllib.error import HTTPError, URLError

import pytest

from hybrid_mcp_rl.data_generation import (
    DeepSeekProvider,
    GenerationRequest,
    OpenAICompatibleSettings,
    ProviderError,
    load_local_environment,
    write_local_environment,
)


class FakeResponse:
    def __init__(self, payload, headers=None):
        self.payload = json.dumps(payload).encode()
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self.payload


def settings():
    return OpenAICompatibleSettings("https://api.deepseek.com", "deepseek-flash")


def test_deepseek_transport_builds_safe_chat_request_and_parses_usage():
    captured = {}

    def opener(request, timeout):
        captured["request"] = request
        captured["timeout"] = timeout
        return FakeResponse(
            {
                "id": "response-1",
                "model": "deepseek-flash",
                "choices": [{"message": {"content": '{"status":"ok"}'}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 4},
            },
            {"x-request-id": "header-1"},
        )

    provider = DeepSeekProvider(settings(), opener=opener, environ={"HYBRID_LLM_API_KEY": "sk-test-secret"})
    response = provider.generate(GenerationRequest("return JSON", timeout_seconds=7))
    body = json.loads(captured["request"].data)

    assert captured["request"].full_url == "https://api.deepseek.com/chat/completions"
    assert captured["timeout"] == 7
    assert captured["request"].get_header("Authorization") == "Bearer sk-test-secret"
    assert body["model"] == "deepseek-flash"
    assert body["response_format"] == {"type": "json_object"}
    assert body["stream"] is False
    assert response.text == '{"status":"ok"}'
    assert response.usage.input_tokens == 12 and response.usage.output_tokens == 4
    assert response.request_id == "header-1"
    assert "sk-test-secret" not in json.dumps(response.to_dict())


@pytest.mark.parametrize(
    ("code", "category", "retryable"),
    [(401, "authentication", False), (402, "configuration", False), (429, "rate_limit", True), (503, "internal", True), (422, "invalid_response", False)],
)
def test_deepseek_http_errors_are_classified(code, category, retryable):
    def opener(*args, **kwargs):
        raise HTTPError("https://api.deepseek.com/chat/completions", code, "failure", {}, io.BytesIO(b'{"error":"safe"}'))

    provider = DeepSeekProvider(settings(), opener=opener, environ={"HYBRID_LLM_API_KEY": "sk-test"})
    with pytest.raises(ProviderError) as caught:
        provider.generate(GenerationRequest("x"))
    assert caught.value.category == category and caught.value.retryable is retryable


def test_deepseek_timeout_is_retryable():
    def opener(*args, **kwargs):
        raise URLError(socket.timeout())

    provider = DeepSeekProvider(settings(), opener=opener, environ={"HYBRID_LLM_API_KEY": "sk-test"})
    with pytest.raises(ProviderError) as caught:
        provider.generate(GenerationRequest("x"))
    assert caught.value.category == "timeout" and caught.value.retryable


def test_private_local_environment_loader_never_requires_key_in_source(tmp_path):
    path = tmp_path / ".env.local"
    path.write_text(
        "HYBRID_LLM_BASE_URL=https://api.deepseek.com\n"
        "HYBRID_LLM_MODEL=deepseek-flash\n"
        "HYBRID_LLM_API_KEY='sk-local'\n"
    )
    path.chmod(0o600)
    values = {}

    assert load_local_environment(path, values)
    assert values["HYBRID_LLM_API_KEY"] == "sk-local"
    config = OpenAICompatibleSettings.from_environment(values)
    assert config.resolve_api_key(values) == "sk-local"
    assert "sk-local" not in json.dumps(config.to_dict())

    path.chmod(0o644)
    with pytest.raises(ProviderError, match="group/world"):
        load_local_environment(path, {})


def test_private_local_environment_writer_is_atomic_ignored_style_and_mode_600(tmp_path):
    path = write_local_environment("sk-private-value", tmp_path / ".env.local")

    assert path.stat().st_mode & 0o777 == 0o600
    assert "sk-private-value" in path.read_text()
    values = {}
    assert load_local_environment(path, values)
    assert values["HYBRID_LLM_MODEL"] == "deepseek-flash"
    assert not list(tmp_path.glob("..env.local.*"))

    with pytest.raises(ValueError, match="start with sk-"):
        write_local_environment("wrong", tmp_path / "bad.env")
