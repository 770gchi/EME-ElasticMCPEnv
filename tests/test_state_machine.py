import sqlite3
import random

import pytest

from hybrid_mcp_rl import HybridEnvironment
from hybrid_mcp_rl.envs.store import EpisodeStore, SCHEMA_VERSION


def test_order_state_machine_allows_only_forward_transitions():
    store = EpisodeStore()
    store.reset("states")

    processing = store.transition_order_status("states", "ord-400", "shipped")
    delivered = store.transition_order_status("states", "ord-400", "delivered")

    assert processing[0].after["version"] == 1
    assert delivered[0].after["version"] == 2
    with pytest.raises(ValueError, match="Invalid order transition"):
        store.transition_order_status("states", "ord-400", "processing")


def test_episode_optimistic_version_rejects_stale_writer():
    env = HybridEnvironment()
    env.reset("versions")

    first = env.call(
        "change_address",
        {"order_id": "ord-400", "new_address": "10 Version Street"},
        "versions",
        "version-call-1",
        expected_state_version=0,
    )
    stale = env.call(
        "send_coupon",
        {"user_id": "user-1", "amount": 5},
        "versions",
        "version-call-2",
        expected_state_version=0,
    )
    fresh = env.call(
        "send_coupon",
        {"user_id": "user-1", "amount": 5},
        "versions",
        "version-call-3",
        expected_state_version=1,
    )

    assert first.ok and (first.state_version_before, first.state_version_after) == (0, 1)
    assert not stale.ok and stale.error["code"] == "version_conflict"
    assert (stale.state_version_before, stale.state_version_after) == (1, 1)
    assert fresh.ok and fresh.state_version_after == 2
    assert env.store.get_state_version("versions") == 2
    assert env.store.get_user("versions", "user-1")["coupon_balance"] == 5


def test_read_and_failed_call_do_not_increment_version():
    env = HybridEnvironment()
    read = env.call("get_order", {"order_id": "ord-100"}, "read-version", "read-1", 0)
    denied = env.call("change_address", {"order_id": "ord-100", "new_address": "99 No Street"}, "read-version", "denied-1", 0)

    assert read.ok and read.state_version_after == 0
    assert not denied.ok and denied.state_version_after == 0
    assert env.store.get_state_version("read-version") == 0


def test_legacy_database_is_migrated_to_current_schema(tmp_path):
    database = tmp_path / "legacy.sqlite3"
    connection = sqlite3.connect(database)
    connection.executescript(
        """
        CREATE TABLE episodes (episode_id TEXT PRIMARY KEY, created_at TEXT);
        CREATE TABLE orders (
          episode_id TEXT, order_id TEXT, user_id TEXT, status TEXT, total REAL,
          address TEXT, days_since_delivery INTEGER, refund_risk TEXT, refunded INTEGER,
          PRIMARY KEY (episode_id, order_id)
        );
        CREATE TABLE users (episode_id TEXT, user_id TEXT, coupon_balance REAL, PRIMARY KEY (episode_id, user_id));
        CREATE TABLE events (
          event_id INTEGER PRIMARY KEY AUTOINCREMENT, episode_id TEXT, tool_name TEXT,
          arguments_json TEXT, result_json TEXT, state_before_json TEXT, state_after_json TEXT,
          created_at TEXT
        );
        PRAGMA user_version=1;
        """
    )
    connection.close()

    store = EpisodeStore(str(database))
    episode_columns = {row["name"] for row in store.connection.execute("PRAGMA table_info(episodes)")}
    order_columns = {row["name"] for row in store.connection.execute("PRAGMA table_info(orders)")}

    assert store.migration == (1, SCHEMA_VERSION)
    assert {"seed_version", "state_version"} <= episode_columns
    assert "version" in order_columns
    assert store.schema_version == SCHEMA_VERSION


def test_two_environment_instances_reject_stale_shared_database_write(tmp_path):
    database = tmp_path / "shared.sqlite3"
    first = HybridEnvironment(database=str(database))
    first.reset("shared")
    second = HybridEnvironment(database=str(database))
    assert first.store.get_state_version("shared") == second.store.get_state_version("shared") == 0

    accepted = first.call("send_coupon", {"user_id": "user-1", "amount": 3}, "shared", "writer-1", 0)
    rejected = second.call("send_coupon", {"user_id": "user-1", "amount": 4}, "shared", "writer-2", 0)

    assert accepted.ok
    assert not rejected.ok and rejected.error["code"] == "version_conflict"
    assert second.store.get_user("shared", "user-1")["coupon_balance"] == 3


def test_one_hundred_seeded_episodes_replay_to_exact_live_state():
    rng = random.Random(20261029)
    env = HybridEnvironment()

    for index in range(100):
        episode_id = f"random-{index}"
        env.reset(episode_id)
        amount = rng.randint(1, 50)
        calls = [
            ("get_order", {"order_id": "ord-100"}),
            ("send_coupon", {"user_id": "user-1", "amount": amount}),
            ("change_address", {"order_id": "ord-400", "new_address": f"{index + 10} Replay Street"}),
            ("create_refund", {"order_id": "ord-100", "reason": "replay validation"}),
        ]
        rng.shuffle(calls)
        for step, (tool_name, arguments) in enumerate(calls):
            env.call(tool_name, arguments, episode_id, f"{episode_id}-{step}")
        assert env.store.replay(episode_id) == env.store.snapshot(episode_id)

