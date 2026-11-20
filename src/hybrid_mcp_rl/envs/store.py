"""Episode-scoped SQLite state, mutations, audit log, and replay support."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from copy import deepcopy
from typing import Any, Iterator

from hybrid_mcp_rl.common.models import StateTransition
from hybrid_mcp_rl.envs.migrations import CURRENT_SCHEMA_VERSION, migrate_connection
from hybrid_mcp_rl.envs.models import CouponLedgerEntry, OrderState, RefundRecord, UserState

SCHEMA_VERSION = CURRENT_SCHEMA_VERSION

ALLOWED_ORDER_TRANSITIONS: dict[str, frozenset[str]] = {
    "pending": frozenset({"processing"}),
    "processing": frozenset({"shipped"}),
    "shipped": frozenset({"delivered"}),
    "delivered": frozenset({"refunded"}),
    "refunded": frozenset(),
}

DEFAULT_STATE: dict[str, Any] = {
    "orders": {
        "ord-100": {"order_id": "ord-100", "user_id": "user-1", "status": "delivered", "total": 48.0, "address": "1 Main St", "days_since_delivery": 7, "refund_risk": "normal", "refunded": False},
        "ord-200": {"order_id": "ord-200", "user_id": "user-2", "status": "delivered", "total": 250.0, "address": "2 High St", "days_since_delivery": 5, "refund_risk": "high_value", "refunded": False},
        "ord-300": {"order_id": "ord-300", "user_id": "user-3", "status": "delivered", "total": 75.0, "address": "3 Old Rd", "days_since_delivery": 45, "refund_risk": "policy_conflict", "refunded": False},
        "ord-400": {"order_id": "ord-400", "user_id": "user-1", "status": "processing", "total": 32.0, "address": "4 Change Ave", "days_since_delivery": None, "refund_risk": "normal", "refunded": False},
    },
    "users": {
        "user-1": {"user_id": "user-1", "coupon_balance": 0.0},
        "user-2": {"user_id": "user-2", "coupon_balance": 0.0},
        "user-3": {"user_id": "user-3", "coupon_balance": 0.0},
    },
    "refunds": {},
    "coupon_ledger": {},
}


class EpisodeStore:
    def __init__(self, database: str = ":memory:", seed_state: dict[str, Any] | None = None) -> None:
        self.connection = sqlite3.connect(database, isolation_level=None)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys=ON")
        self.seed_state = deepcopy(seed_state or DEFAULT_STATE)
        self.seed_state.setdefault("refunds", {})
        self.seed_state.setdefault("coupon_ledger", {})
        for order in self.seed_state["orders"].values():
            order.setdefault("version", 0)
        self._create_schema()

    def _create_schema(self) -> None:
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS episodes (
              episode_id TEXT PRIMARY KEY, seed_version INTEGER NOT NULL DEFAULT 1,
              state_version INTEGER NOT NULL DEFAULT 0,
              created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS orders (
              episode_id TEXT, order_id TEXT, user_id TEXT, status TEXT, total REAL,
              address TEXT, days_since_delivery INTEGER, refund_risk TEXT, refunded INTEGER,
              version INTEGER NOT NULL DEFAULT 0,
              PRIMARY KEY (episode_id, order_id)
            );
            CREATE TABLE IF NOT EXISTS users (
              episode_id TEXT, user_id TEXT, coupon_balance REAL,
              PRIMARY KEY (episode_id, user_id)
            );
            CREATE TABLE IF NOT EXISTS refunds (
              episode_id TEXT, refund_id TEXT, order_id TEXT, amount REAL, reason TEXT,
              executor_type TEXT, call_id TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP,
              PRIMARY KEY (episode_id, refund_id), UNIQUE (episode_id, order_id)
            );
            CREATE TABLE IF NOT EXISTS coupon_ledger (
              episode_id TEXT, ledger_id TEXT, user_id TEXT, amount REAL, call_id TEXT,
              created_at TEXT DEFAULT CURRENT_TIMESTAMP,
              PRIMARY KEY (episode_id, ledger_id)
            );
            CREATE TABLE IF NOT EXISTS events (
              event_id INTEGER PRIMARY KEY AUTOINCREMENT, episode_id TEXT, call_id TEXT,
              tool_name TEXT, call_json TEXT, arguments_json TEXT, result_json TEXT,
              transitions_json TEXT NOT NULL DEFAULT '[]', route_json TEXT,
              state_before_json TEXT, state_after_json TEXT,
              created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            """
        )
        self.migration = migrate_connection(self.connection)

    def close(self) -> None:
        self.connection.close()

    @contextmanager
    def atomic(self) -> Iterator[None]:
        """Commit state and audit writes together, or roll all of them back."""

        if self.connection.in_transaction:
            yield
            return
        self.connection.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self.connection.rollback()
            raise
        else:
            self.connection.commit()

    def ensure_episode(self, episode_id: str) -> None:
        found = self.connection.execute("SELECT 1 FROM episodes WHERE episode_id=?", (episode_id,)).fetchone()
        if not found:
            self.reset(episode_id)

    def reset(self, episode_id: str) -> dict[str, Any]:
        with self.atomic():
            for table in ("orders", "users", "refunds", "coupon_ledger", "events"):
                self.connection.execute(f"DELETE FROM {table} WHERE episode_id=?", (episode_id,))
            self.connection.execute("INSERT OR IGNORE INTO episodes(episode_id, seed_version, state_version) VALUES (?, 1, 0)", (episode_id,))
            self.connection.execute("UPDATE episodes SET seed_version=1, state_version=0 WHERE episode_id=?", (episode_id,))
            for order in self.seed_state["orders"].values():
                self.connection.execute(
                    """INSERT INTO orders(
                         episode_id, order_id, user_id, status, total, address,
                         days_since_delivery, refund_risk, refunded, version
                       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (episode_id, order["order_id"], order["user_id"], order["status"], order["total"], order["address"], order["days_since_delivery"], order["refund_risk"], int(order["refunded"]), order["version"]),
                )
            for user in self.seed_state["users"].values():
                self.connection.execute("INSERT INTO users VALUES (?, ?, ?)", (episode_id, user["user_id"], user["coupon_balance"]))
        return self.snapshot(episode_id)

    def get_order(self, episode_id: str, order_id: str) -> dict[str, Any] | None:
        self.ensure_episode(episode_id)
        row = self.connection.execute("SELECT * FROM orders WHERE episode_id=? AND order_id=?", (episode_id, order_id)).fetchone()
        if not row:
            return None
        return self._order_from_row(row)

    def get_user(self, episode_id: str, user_id: str) -> dict[str, Any] | None:
        self.ensure_episode(episode_id)
        row = self.connection.execute("SELECT * FROM users WHERE episode_id=? AND user_id=?", (episode_id, user_id)).fetchone()
        if not row:
            return None
        return UserState(user_id=row["user_id"], coupon_balance=float(row["coupon_balance"])).to_dict()

    @staticmethod
    def _order_from_row(row: sqlite3.Row) -> dict[str, Any]:
        return OrderState(
            order_id=row["order_id"],
            user_id=row["user_id"],
            status=row["status"],
            total=float(row["total"]),
            address=row["address"],
            days_since_delivery=row["days_since_delivery"],
            refund_risk=row["refund_risk"],
            refunded=bool(row["refunded"]),
            version=int(row["version"]),
        ).to_dict()

    def get_state_version(self, episode_id: str) -> int:
        self.ensure_episode(episode_id)
        row = self.connection.execute("SELECT state_version FROM episodes WHERE episode_id=?", (episode_id,)).fetchone()
        return int(row["state_version"])

    def increment_state_version(self, episode_id: str, expected_version: int) -> int:
        cursor = self.connection.execute(
            "UPDATE episodes SET state_version=state_version+1 WHERE episode_id=? AND state_version=?",
            (episode_id, expected_version),
        )
        if cursor.rowcount != 1:
            raise RuntimeError("episode state version changed during transaction")
        return expected_version + 1

    @staticmethod
    def validate_order_transition(current: str, target: str) -> None:
        if target not in ALLOWED_ORDER_TRANSITIONS.get(current, frozenset()):
            raise ValueError(f"Invalid order transition: {current} -> {target}")

    def transition_order_status(self, episode_id: str, order_id: str, target: str) -> list[StateTransition]:
        before = self.get_order(episode_id, order_id)
        if before is None:
            raise ValueError(f"Order {order_id} does not exist")
        self.validate_order_transition(before["status"], target)
        self.connection.execute(
            "UPDATE orders SET status=?, version=version+1 WHERE episode_id=? AND order_id=?",
            (target, episode_id, order_id),
        )
        after = self.get_order(episode_id, order_id)
        return [StateTransition("order", order_id, "update", before, after)]

    def update_address(self, episode_id: str, order_id: str, address: str) -> list[StateTransition]:
        before = self.get_order(episode_id, order_id)
        self.connection.execute("UPDATE orders SET address=?, version=version+1 WHERE episode_id=? AND order_id=?", (address, episode_id, order_id))
        after = self.get_order(episode_id, order_id)
        return [StateTransition("order", order_id, "update", before, after)]

    def add_coupon(self, episode_id: str, user_id: str, amount: float, call_id: str) -> list[StateTransition]:
        before = self.get_user(episode_id, user_id)
        self.connection.execute("UPDATE users SET coupon_balance=coupon_balance+? WHERE episode_id=? AND user_id=?", (amount, episode_id, user_id))
        after = self.get_user(episode_id, user_id)
        ledger = CouponLedgerEntry(call_id, user_id, amount, call_id).to_dict()
        self.connection.execute(
            "INSERT INTO coupon_ledger(episode_id, ledger_id, user_id, amount, call_id) VALUES (?, ?, ?, ?, ?)",
            (episode_id, call_id, user_id, amount, call_id),
        )
        return [
            StateTransition("user", user_id, "update", before, after),
            StateTransition("coupon_ledger", call_id, "create", None, ledger),
        ]

    def create_refund(self, episode_id: str, order_id: str, reason: str, call_id: str, executor_type: str) -> list[StateTransition]:
        before = self.get_order(episode_id, order_id)
        if before is None:
            raise ValueError(f"Order {order_id} does not exist")
        self.validate_order_transition(before["status"], "refunded")
        refund = RefundRecord(call_id, order_id, before["total"], reason, executor_type, call_id).to_dict()
        self.connection.execute("UPDATE orders SET refunded=1, status='refunded', version=version+1 WHERE episode_id=? AND order_id=?", (episode_id, order_id))
        self.connection.execute(
            "INSERT INTO refunds(episode_id, refund_id, order_id, amount, reason, executor_type, call_id) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (episode_id, call_id, order_id, before["total"], reason, executor_type, call_id),
        )
        after = self.get_order(episode_id, order_id)
        return [
            StateTransition("order", order_id, "update", before, after),
            StateTransition("refund", call_id, "create", None, refund),
        ]

    def mark_refunded(self, episode_id: str, order_id: str, reason: str = "unspecified", call_id: str = "legacy", executor_type: str = "simulator") -> list[StateTransition]:
        """Compatibility wrapper; new code should call create_refund explicitly."""

        return self.create_refund(episode_id, order_id, reason, call_id, executor_type)

    def snapshot(self, episode_id: str) -> dict[str, Any]:
        self.ensure_episode(episode_id)
        orders = self.connection.execute("SELECT * FROM orders WHERE episode_id=? ORDER BY order_id", (episode_id,)).fetchall()
        users = self.connection.execute("SELECT * FROM users WHERE episode_id=? ORDER BY user_id", (episode_id,)).fetchall()
        refunds = self.connection.execute("SELECT refund_id, order_id, amount, reason, executor_type, call_id FROM refunds WHERE episode_id=? ORDER BY refund_id", (episode_id,)).fetchall()
        ledger = self.connection.execute("SELECT ledger_id, user_id, amount, call_id FROM coupon_ledger WHERE episode_id=? ORDER BY ledger_id", (episode_id,)).fetchall()
        return {
            "orders": {row["order_id"]: self._order_from_row(row) for row in orders},
            "users": {row["user_id"]: UserState(row["user_id"], float(row["coupon_balance"])).to_dict() for row in users},
            "refunds": {row["refund_id"]: RefundRecord(**dict(row)).to_dict() for row in refunds},
            "coupon_ledger": {row["ledger_id"]: CouponLedgerEntry(**dict(row)).to_dict() for row in ledger},
        }

    def record_event(
        self,
        *,
        episode_id: str,
        call_id: str,
        tool_name: str,
        call: dict[str, Any],
        arguments: dict[str, Any],
        result: dict[str, Any],
        transitions: list[dict[str, Any]],
        route: dict[str, Any],
        before: dict[str, Any],
        after: dict[str, Any],
    ) -> None:
        values = (call, arguments, result, transitions, route, before, after)
        self.connection.execute(
            """INSERT INTO events(
                 episode_id, call_id, tool_name, call_json, arguments_json, result_json,
                 transitions_json, route_json, state_before_json, state_after_json
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (episode_id, call_id, tool_name, *(json.dumps(value, sort_keys=True) for value in values)),
        )

    def event_by_call_id(self, episode_id: str, call_id: str) -> dict[str, Any] | None:
        row = self.connection.execute("SELECT * FROM events WHERE episode_id=? AND call_id=?", (episode_id, call_id)).fetchone()
        return self._event_from_row(row) if row else None

    def events(self, episode_id: str) -> list[dict[str, Any]]:
        rows = self.connection.execute("SELECT * FROM events WHERE episode_id=? ORDER BY event_id", (episode_id,)).fetchall()
        return [self._event_from_row(row) for row in rows]

    @staticmethod
    def _event_from_row(row: sqlite3.Row) -> dict[str, Any]:
        def load(name: str, default: Any = None) -> Any:
            return json.loads(row[name]) if name in row.keys() and row[name] is not None else default

        return {
            "event_id": row["event_id"],
            "call_id": row["call_id"] if "call_id" in row.keys() else None,
            "tool_name": row["tool_name"],
            "call": load("call_json"),
            "arguments": load("arguments_json", {}),
            "result": load("result_json", {}),
            "transitions": load("transitions_json", []),
            "route": load("route_json"),
            "state_before": load("state_before_json", {}),
            "state_after": load("state_after_json", {}),
        }

    def replay(self, episode_id: str) -> dict[str, Any]:
        """Rebuild state from seed plus canonical transitions, never from after snapshots."""

        state = deepcopy(self.seed_state)
        collections = {"order": "orders", "user": "users", "refund": "refunds", "coupon_ledger": "coupon_ledger"}
        for event in self.events(episode_id):
            for raw in event["transitions"]:
                transition = StateTransition.from_dict(raw)
                collection = state[collections[transition.entity_type]]
                if transition.operation == "delete":
                    collection.pop(transition.entity_id, None)
                elif transition.after is not None:
                    collection[transition.entity_id] = deepcopy(transition.after)
        return state

    @property
    def schema_version(self) -> int:
        return int(self.connection.execute("PRAGMA user_version").fetchone()[0])

