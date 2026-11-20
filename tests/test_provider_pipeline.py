import json
from dataclasses import replace

import pytest

from hybrid_mcp_rl.data_generation import (
    GenerationRequest,
    MockTextProvider,
    OpenAICompatibleSettings,
    ProviderError,
    ProviderGenerationPipeline,
    ProviderRetryPolicy,
    RateLimitedProvider,
    RetryingProvider,
    generate_dataset,
    parse_candidate,
)
from hybrid_mcp_rl.data_generation.parsing import CandidateParseError


def bundle(task, trajectory):
    return json.dumps({"task": task.to_dict(), "trajectory": trajectory.to_dict()}, ensure_ascii=False)


def test_mock_provider_records_structured_usage_without_credentials():
    provider = MockTextProvider(['{"ok": true}'])
    request = GenerationRequest("return json", model="mock-model", temperature=0.1, seed=7)

    response = provider.generate(request)
    recorded = response.to_dict()

    assert response.text == '{"ok": true}'
    assert recorded["usage"]["input_tokens"] == 2
    assert recorded["response_sha256"]
    assert "text" not in recorded
    assert provider.requests == [request]


def test_retrying_provider_retries_only_retryable_errors():
    transient = MockTextProvider([ProviderError("timeout", "slow", retryable=True), "{}"])
    response = RetryingProvider(transient, ProviderRetryPolicy(2)).generate(GenerationRequest("x"))

    assert response.attempts == 2
    assert len(transient.requests) == 2

    permanent = MockTextProvider([ProviderError("authentication", "bad key"), "{}"])
    with pytest.raises(ProviderError, match="bad key"):
        RetryingProvider(permanent, ProviderRetryPolicy(3)).generate(GenerationRequest("x"))
    assert len(permanent.requests) == 1


def test_provider_backoff_rate_limit_and_secret_settings_are_offline_safe():
    sleeps = []
    transient = MockTextProvider([ProviderError("rate_limit", "busy", retryable=True), "{}"])
    response = RetryingProvider(
        transient,
        ProviderRetryPolicy(2, backoff_seconds=0.25),
        sleeper=sleeps.append,
    ).generate(GenerationRequest("x", timeout_seconds=3))
    assert response.attempts == 2 and sleeps == [0.25]

    current = [0.0]

    def sleep_and_advance(seconds):
        sleeps.append(seconds)
        current[0] += seconds

    underlying = MockTextProvider(["{}", "{}"])
    limited = RateLimitedProvider(underlying, 60, clock=lambda: current[0], sleeper=sleep_and_advance)
    limited.generate(GenerationRequest("one"))
    limited.generate(GenerationRequest("two"))
    assert sleeps[-1] == 1.0

    settings = OpenAICompatibleSettings.from_environment(
        {
            "HYBRID_LLM_BASE_URL": "https://provider.invalid/v1",
            "HYBRID_LLM_MODEL": "example-model",
            "HYBRID_LLM_API_KEY": "do-not-serialize",
        }
    )
    assert settings.resolve_api_key({"HYBRID_LLM_API_KEY": "do-not-serialize"}) == "do-not-serialize"
    assert "do-not-serialize" not in json.dumps(settings.to_dict())
    with pytest.raises(ProviderError, match="API key environment variable"):
        settings.resolve_api_key({})


def test_candidate_parser_accepts_json_fence_but_rejects_trailing_prose():
    tasks, trajectories, _, _ = generate_dataset()
    payload = bundle(tasks[0], trajectories[0])

    parsed = parse_candidate(f"```json\n{payload}\n```")

    assert parsed.task.task_id == tasks[0].task_id
    with pytest.raises(CandidateParseError) as caught:
        parse_candidate(payload + " trailing")
    assert caught.value.category == "trailing_content"


def test_tool_call_plan_is_executed_by_reference_environment_not_model():
    tasks, trajectories, _, _ = generate_dataset()
    task = tasks[2]
    call = trajectories[2].messages[1].tool_calls[0]
    proposal = json.dumps({"task": task.to_dict(), "tool_calls": [{"name": call.name, "arguments": call.arguments}]})
    pipeline = ProviderGenerationPipeline(MockTextProvider([proposal]), seed=5)

    result = pipeline.run([task])

    assert result.manifest["accepted"] == 1
    tool_message = next(message for message in result.accepted_trajectories[0].messages if message.role == "tool")
    assert tool_message.content["ok"] is True
    assert tool_message.content["transitions"]
    assert result.verification_reports[0].passed


def test_novelty_gate_rejects_source_copy():
    tasks, trajectories, _, _ = generate_dataset()
    task = tasks[0]
    call = trajectories[0].messages[1].tool_calls[0]
    proposal = json.dumps({"task": task.to_dict(), "tool_calls": [{"name": call.name, "arguments": call.arguments}]})

    result = ProviderGenerationPipeline(MockTextProvider([proposal]), require_novelty=True).run([task])

    assert result.manifest["accepted"] == 0
    assert result.manifest["failure_classifications"] == {"novelty:source_copy": 1}


def test_novelty_gate_rejects_id_from_existing_corpus_namespace():
    tasks, trajectories, _, _ = generate_dataset()
    source = tasks[0]
    candidate = replace(source, task_id=tasks[1].task_id, user_request="A genuinely different request wording.")
    call = trajectories[0].messages[1].tool_calls[0]
    proposal = json.dumps({"task": candidate.to_dict(), "tool_calls": [{"name": call.name, "arguments": call.arguments}]})

    result = ProviderGenerationPipeline(MockTextProvider([proposal]), require_novelty=True).run([source])

    assert result.manifest["failure_classifications"] == {"novelty:invalid_task_namespace": 1}


def test_pipeline_repairs_invalid_json_and_classifies_provider_and_verifier_failures():
    tasks, trajectories, _, _ = generate_dataset()
    malformed_messages = list(trajectories[3].messages)
    call = malformed_messages[1].tool_calls[0]
    malformed_messages[1] = replace(malformed_messages[1], tool_calls=(replace(call, name="invented_tool"),))
    hallucinated = replace(trajectories[3], messages=tuple(malformed_messages))
    provider = MockTextProvider(
        [
            bundle(tasks[0], trajectories[0]),
            "not json",
            bundle(tasks[1], trajectories[1]),
            ProviderError("timeout", "provider timed out", retryable=False),
            bundle(tasks[3], hallucinated),
        ]
    )
    pipeline = ProviderGenerationPipeline(provider, model="mock-model", seed=9, max_repairs=1)

    result = pipeline.run(tasks[:4])

    assert [task.task_id for task in result.accepted_tasks] == [tasks[0].task_id, tasks[1].task_id]
    assert all(report.passed for report in result.verification_reports)
    assert result.manifest["accepted"] == 2
    assert result.manifest["rejected"] == 2
    assert result.manifest["generation_requests"] == 4
    assert result.manifest["failure_classifications"] == {
        "provider:timeout": 1,
        "verifier:tool_not_available": 1,
    }
    assert provider.requests[2].prompt.startswith("PROMPT_VERSION=task-trajectory-v1:repair")
    repaired_generator = result.accepted_trajectories[1].generator
    assert repaired_generator["prompt_hash"] == provider.requests[2].prompt_hash
    assert repaired_generator["original_prompt_hash"] == provider.requests[1].prompt_hash
    assert repaired_generator["seed"] == provider.requests[2].seed == 10
    assert repaired_generator["repair_index"] == 1


def test_pipeline_writes_coherent_audit_and_both_sft_formats(tmp_path):
    tasks, trajectories, _, _ = generate_dataset()
    selected_tasks, selected_trajectories = tasks[:3], trajectories[:3]
    provider = MockTextProvider([bundle(task, trajectory) for task, trajectory in zip(selected_tasks, selected_trajectories, strict=True)])
    pipeline = ProviderGenerationPipeline(provider, model="mock-model", seed=17)

    manifest = pipeline.run_and_write(selected_tasks, tmp_path)

    assert manifest["accepted"] == 3 and manifest["rejected"] == 0
    assert manifest["files"]["sft_generic_messages.jsonl"]["records"] == 3
    assert manifest["files"]["sft_openai_chat.jsonl"]["records"] == 3
    assert manifest["files"]["verification.jsonl"]["records"] == 3
    assert not list(tmp_path.glob(".*.tmp"))
    openai_record = json.loads((tmp_path / "sft_openai_chat.jsonl").read_text().splitlines()[0])
    assistant = next(message for message in openai_record["messages"] if message["role"] == "assistant" and message.get("tool_calls"))
    assert assistant["tool_calls"][0]["type"] == "function"
    assert isinstance(assistant["tool_calls"][0]["function"]["arguments"], str)
    assert openai_record["tools"][0]["function"]["parameters"]["additionalProperties"] is False
    records = (tmp_path / "generation_records.jsonl").read_text()
    assert "API_KEY" not in records and "secret" not in records.casefold()


def test_pipeline_persists_rejection_without_partial_accepted_artifact(tmp_path):
    tasks, _, _, _ = generate_dataset()
    provider = MockTextProvider([ProviderError("transport", "offline", retryable=False)])

    manifest = ProviderGenerationPipeline(provider, max_repairs=0).run_and_write(tasks[:1], tmp_path)

    assert manifest["accepted"] == 0 and manifest["rejected"] == 1
    assert (tmp_path / "accepted_tasks.jsonl").read_text() == ""
    rejection = json.loads((tmp_path / "rejected.jsonl").read_text())
    assert rejection["category"] == "provider" and rejection["code"] == "transport"
    assert (tmp_path / "manifest.json").exists()
