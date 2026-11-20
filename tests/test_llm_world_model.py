import json

from hybrid_mcp_rl.benchmarks import LLMWorldModelConfig, StructuredLLMWorldModelBaseline
from hybrid_mcp_rl.benchmarks.models import ReconstructionCase, ReconstructionInput
from hybrid_mcp_rl.data_generation import MockTextProvider
from hybrid_mcp_rl.traces import Observation


def case(case_id="case", order_id="o1"):
    state = {"orders": {order_id: {"order_id": order_id, "status": "pending"}}}
    return ReconstructionCase(
        ReconstructionInput(case_id, case_id, case_id, "get_order", {"order_id": order_id}, state),
        Observation(case_id, True, state["orders"][order_id], None, state, state),
        case_id,
    )


def response(order_id="o2"):
    data = {"order_id": order_id, "status": "pending"}
    return json.dumps({"ok": True, "data": data, "error": None, "state_patch": [], "confidence": 0.8})


def test_direct_prompt_excludes_build_labels_and_parses_strict_observation():
    provider = MockTextProvider([response()])
    baseline = StructuredLLMWorldModelBaseline(provider, [case("build")], LLMWorldModelConfig("direct", "Retail test"))
    query = case("test", "o2").input

    prediction = baseline.predict(query)
    prompt = json.loads(provider.requests[0].prompt)

    assert prediction.supported and prediction.observation.data["order_id"] == "o2"
    assert prompt["knowledge_type"] == "NONE" and prompt["knowledge"] == []
    assert "reference_observation" not in provider.requests[0].prompt


def test_trace_rag_and_worldbook_receive_only_their_declared_build_knowledge():
    for mode, expected_type in (("trace_rag", "BUILD_TRACE_EXAMPLES"), ("worldbook", "INDUCED_WORLDBOOK_RULES")):
        provider = MockTextProvider([response()])
        build_cases = [case("build-a"), case("build-b")]
        baseline = StructuredLLMWorldModelBaseline(provider, build_cases, LLMWorldModelConfig(mode, "Retail test", top_k=1))

        prediction = baseline.predict(case("test", "o2").input)
        prompt = json.loads(provider.requests[0].prompt)

        assert prediction.supported
        assert prompt["knowledge_type"] == expected_type
        if mode == "trace_rag":
            assert prompt["knowledge"][0]["reference_observation"]["ok"] is True
        else:
            assert prompt["knowledge"]
            assert all("rule_id" in rule for rule in prompt["knowledge"])


def test_invalid_model_output_and_prompt_overflow_abstain_without_fabrication():
    invalid_provider = MockTextProvider(['{"ok":true,"data":{},"error":{"code":"bad"},"state_patch":[]}'])
    invalid = StructuredLLMWorldModelBaseline(invalid_provider, [], LLMWorldModelConfig("direct", "Retail test", max_repairs=0))

    assert not invalid.predict(case("test").input).supported
    assert invalid.generation_records[0]["accepted"] is False

    unused_provider = MockTextProvider([])
    huge = StructuredLLMWorldModelBaseline(unused_provider, [], LLMWorldModelConfig("direct", "x" * 2000, max_prompt_chars=1000))
    prediction = huge.predict(case("overflow").input)

    assert not prediction.supported
    assert prediction.metadata["reason"] == "prompt_budget_exceeded"
    assert not unused_provider.requests
    assert huge.generation_summary()["provider_calls"] == 0


def test_invalid_json_gets_one_audited_repair_with_prompt_lineage():
    provider = MockTextProvider(
        [
            '{"ok":true,"data":{},"error":null,"state_patch":[',
            json.dumps({"ok": True, "data": {}, "error": None, "state_patch": [], "confidence": 0.7}),
        ]
    )
    baseline = StructuredLLMWorldModelBaseline(provider, [], LLMWorldModelConfig("direct", "Retail test"))

    prediction = baseline.predict(case("repair").input)

    assert prediction.supported
    assert prediction.metadata["repair_count"] == 1
    assert prediction.metadata["prompt_hash"] != prediction.metadata["original_prompt_hash"]
    assert [record["attempt_kind"] for record in baseline.generation_records] == ["initial", "repair"]
    assert [record["accepted"] for record in baseline.generation_records] == [False, True]
    assert baseline.generation_summary()["provider_calls"] == 2


def test_state_patch_is_applied_locally_and_rejects_new_top_level_state():
    changed = json.dumps(
        {
            "ok": True,
            "data": {},
            "error": None,
            "state_patch": [{"op": "set", "path": ["orders", "o1", "status"], "value": "cancelled"}],
        }
    )
    baseline = StructuredLLMWorldModelBaseline(MockTextProvider([changed]), [], LLMWorldModelConfig("direct", "Retail test"))

    prediction = baseline.predict(case("patch").input)

    assert prediction.observation.state_after["orders"]["o1"]["status"] == "cancelled"

    unsafe = json.dumps({"ok": True, "data": {}, "error": None, "state_patch": [{"op": "set", "path": ["secrets"], "value": {}}]})
    rejected = StructuredLLMWorldModelBaseline(MockTextProvider([unsafe]), [], LLMWorldModelConfig("direct", "Retail test", max_repairs=0))
    assert not rejected.predict(case("unsafe").input).supported


def test_worldbook_prompt_provenance_matches_included_rules_under_budget():
    provider = MockTextProvider([response()])
    build_cases = [case("build-a"), case("build-b")]
    baseline = StructuredLLMWorldModelBaseline(
        provider,
        build_cases,
        LLMWorldModelConfig("worldbook", "Retail test", max_prompt_chars=1800),
    )

    prediction = baseline.predict(case("test", "o2").input)
    prompt = json.loads(provider.requests[0].prompt)

    assert prompt["knowledge"]
    assert all("evidence_ids" not in rule for rule in prompt["knowledge"])
    assert set(prediction.provenance) <= {"build-a", "build-b"}


def test_exported_environment_contract_exposes_only_current_tool_schema():
    provider = MockTextProvider([response()])
    contract = json.dumps(
        {
            "domain": "retail",
            "policy": "shared policy",
            "tools": {"get_order": {"description": "read"}, "delete_order": {"description": "write"}},
        }
    )
    baseline = StructuredLLMWorldModelBaseline(provider, [], LLMWorldModelConfig("direct", contract))

    baseline.predict(case("test", "o2").input)
    environment = json.loads(provider.requests[0].prompt)["environment_description"]

    assert environment == {"domain": "retail", "policy": "shared policy", "tool": {"description": "read"}}
    assert "delete_order" not in provider.requests[0].prompt
