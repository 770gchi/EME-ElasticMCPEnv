from hybrid_mcp_rl.common.models import ToolCall
from hybrid_mcp_rl.envs.program import ProgramExecutor
from hybrid_mcp_rl.envs.store import EpisodeStore


def test_episode_state_is_independent_and_resettable():
    store = EpisodeStore()
    executor = ProgramExecutor(store)
    store.reset("a")
    store.reset("b")
    result = executor.execute(ToolCall("change_address", {"order_id": "ord-400", "new_address": "10 Test Street"}, "a"))
    assert result.ok
    assert store.get_order("a", "ord-400")["address"] == "10 Test Street"
    assert store.get_order("b", "ord-400")["address"] == "4 Change Ave"
    store.reset("a")
    assert store.get_order("a", "ord-400")["address"] == "4 Change Ave"


def test_program_returns_structured_errors():
    executor = ProgramExecutor(EpisodeStore())
    result = executor.execute(ToolCall("change_address", {"order_id": "ord-100", "new_address": "10 Test Street"}, "ep"))
    assert not result.ok
    assert result.error["code"] == "invalid_order_state"

