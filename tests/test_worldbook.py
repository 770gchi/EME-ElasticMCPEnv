from pathlib import Path

from hybrid_mcp_rl.common.models import ToolCall
from hybrid_mcp_rl.envs.store import EpisodeStore
from hybrid_mcp_rl.worldbook.simulator import WorldbookSimulator

ROOT = Path(__file__).resolve().parents[1]


def test_simulator_commits_only_evidence_backed_rule():
    store = EpisodeStore()
    simulator = WorldbookSimulator(store, ROOT / "examples/ecommerce_support/worldbook/refund_rules.json")
    result = simulator.execute(ToolCall("create_refund", {"order_id": "ord-100", "reason": "damaged"}, "ep", "refund-call-1"))
    assert result.ok
    assert result.executor_type == "simulator"
    assert "trace-refund-001" in result.provenance
    assert store.get_order("ep", "ord-100")["refunded"] is True


def test_uncovered_state_needs_calibration_without_mutation():
    store = EpisodeStore()
    simulator = WorldbookSimulator(store, ROOT / "examples/ecommerce_support/worldbook/refund_rules.json")
    result = simulator.execute(ToolCall("create_refund", {"order_id": "ord-200", "reason": "damaged"}, "ep", "refund-call-2"))
    assert not result.ok and result.needs_calibration
    assert store.get_order("ep", "ord-200")["refunded"] is False

