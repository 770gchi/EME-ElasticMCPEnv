import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "integrations/tau2/run_retail_w2r.py"
SPEC = importlib.util.spec_from_file_location("tau2_w2r_bridge", SCRIPT)
assert SPEC and SPEC.loader
bridge = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bridge)


def valid_input():
    return {
        "schema_version": 1,
        "source_commit": bridge.PINNED_TAU2_COMMIT,
        "domain": "retail",
        "episodes": [
            {
                "task_id": "task-1",
                "wm_success": True,
                "actions": [{"tool_name": "write", "arguments": {"value": 1}, "wm_ok": True}],
            }
        ],
    }


def test_input_validation_rejects_version_duplicates_and_unknown_action_fields():
    assert len(bridge._validate_input(valid_input())) == 1
    wrong = valid_input() | {"source_commit": "wrong"}
    with pytest.raises(ValueError, match="checkout"):
        bridge._validate_input(wrong)
    duplicate = valid_input()
    duplicate["episodes"] = [*duplicate["episodes"], dict(duplicate["episodes"][0])]
    with pytest.raises(ValueError, match="duplicate"):
        bridge._validate_input(duplicate)
    unknown = valid_input()
    unknown["episodes"][0]["actions"][0]["answer"] = 1
    with pytest.raises(ValueError, match="fields"):
        bridge._validate_input(unknown)
    unsupported_error_code = valid_input()
    unsupported_error_code["episodes"][0]["actions"][0]["wm_error_code"] = "not_found"
    with pytest.raises(ValueError, match="canonical error code"):
        bridge._validate_input(unsupported_error_code)


class Message:
    def __init__(self, **values):
        self.__dict__.update(values)


class Environment:
    def __init__(self):
        self.values = []

    def set_state(self, **kwargs):
        self.values = []

    def get_response(self, call):
        self.values.append(call.arguments["value"])
        return SimpleNamespace(error=False)


class Reward:
    def model_dump(self, mode="json"):
        assert mode == "json"
        return {
            "reward": 1.0,
            "db_check": {"db_match": True, "db_reward": 1.0},
            "env_assertions": [],
            "reward_basis": ["DB"],
            "reward_breakdown": {"DB": 1.0},
        }


class Evaluator:
    @classmethod
    def calculate_reward(cls, **kwargs):
        assert len(kwargs["full_trajectory"]) == 2
        return Reward()


def test_episode_uses_official_evaluator_result_and_reports_observation_agreement():
    task = SimpleNamespace(id="task-1", initial_state=None)
    episode = valid_input()["episodes"][0]
    result = bridge._evaluate_episode(
        episode,
        task,
        get_environment=Environment,
        environment_evaluator=Evaluator,
        assistant_message=Message,
        user_message=Message,
        tool_call=Message,
    )

    assert result["w2r_success"] and result["db_match"]
    assert result["official_environment_reward"] == 1.0
    assert result["environment_evaluable"]
    assert result["first_divergence_step"] is None
    report = bridge._report([result])
    assert report["summary"]["w2r_success_rate"] == 1.0
