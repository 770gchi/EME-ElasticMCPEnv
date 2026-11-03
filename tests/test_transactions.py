import pytest

from hybrid_mcp_rl import HybridEnvironment
from hybrid_mcp_rl.envs.store import EpisodeStore, SCHEMA_VERSION


def test_call_id_makes_coupon_side_effect_idempotent():
    env = HybridEnvironment()
    first = env.call("send_coupon", {"user_id": "user-1", "amount": 5}, "idem", "coupon-call-1")
    second = env.call("send_coupon", {"user_id": "user-1", "amount": 5}, "idem", "coupon-call-1")

    assert first.ok and second.ok and second.idempotent_replay
    assert env.store.get_user("idem", "user-1")["coupon_balance"] == 5
    assert len(env.store.snapshot("idem")["coupon_ledger"]) == 1
    assert len(env.store.events("idem")) == 1
    assert env.metrics()["idempotent_hits"] == 1


def test_reusing_call_id_with_different_payload_is_rejected():
    env = HybridEnvironment()
    env.call("send_coupon", {"user_id": "user-1", "amount": 5}, "conflict", "same-id")
    result = env.call("send_coupon", {"user_id": "user-1", "amount": 6}, "conflict", "same-id")

    assert not result.ok
    assert result.error["code"] == "idempotency_conflict"
    assert env.store.get_user("conflict", "user-1")["coupon_balance"] == 5
    assert len(env.store.events("conflict")) == 1


def test_refund_has_ledger_and_replay_matches_live_state():
    env = HybridEnvironment()
    result = env.call("create_refund", {"order_id": "ord-100", "reason": "damaged"}, "replay", "refund-1")

    assert result.ok
    snapshot = env.store.snapshot("replay")
    assert snapshot["refunds"]["refund-1"]["executor_type"] == "simulator"
    assert {transition["entity_type"] for transition in result.transitions} == {"order", "refund"}
    assert env.store.replay("replay") == snapshot


def test_atomic_context_rolls_back_all_mutations():
    store = EpisodeStore()
    before = store.reset("rollback")

    with pytest.raises(RuntimeError):
        with store.atomic():
            store.add_coupon("rollback", "user-1", 9, "will-rollback")
            raise RuntimeError("injected failure")

    assert store.snapshot("rollback") == before


def test_persistent_database_survives_restart(tmp_path):
    database = tmp_path / "episodes.sqlite3"
    env = HybridEnvironment(database=str(database))
    env.call("send_coupon", {"user_id": "user-1", "amount": 7}, "persistent", "persist-1")
    env.store.connection.close()

    reopened = HybridEnvironment(database=str(database))
    assert reopened.store.schema_version == SCHEMA_VERSION
    assert reopened.store.get_user("persistent", "user-1")["coupon_balance"] == 7
    assert reopened.store.replay("persistent") == reopened.store.snapshot("persistent")

