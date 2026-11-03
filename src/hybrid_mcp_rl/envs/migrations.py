"""Ordered, idempotent SQLite schema migrations."""

from __future__ import annotations

import sqlite3

CURRENT_SCHEMA_VERSION = 3


def _columns(connection: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}


def _add_column(connection: sqlite3.Connection, table: str, name: str, definition: str) -> None:
    if name not in _columns(connection, table):
        connection.execute(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")


def migrate_connection(connection: sqlite3.Connection) -> tuple[int, int]:
    """Upgrade an initialized database in place and return (from, to)."""

    previous = int(connection.execute("PRAGMA user_version").fetchone()[0])

    # v2: call identity, replayable transitions, route audit, and ledgers.
    _add_column(connection, "episodes", "seed_version", "INTEGER NOT NULL DEFAULT 1")
    for name, definition in {
        "call_id": "TEXT",
        "call_json": "TEXT",
        "transitions_json": "TEXT NOT NULL DEFAULT '[]'",
        "route_json": "TEXT",
    }.items():
        _add_column(connection, "events", name, definition)
    connection.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_events_episode_call ON events(episode_id, call_id) WHERE call_id IS NOT NULL"
    )

    # v3: optimistic episode concurrency and per-order entity versions.
    _add_column(connection, "episodes", "state_version", "INTEGER NOT NULL DEFAULT 0")
    _add_column(connection, "orders", "version", "INTEGER NOT NULL DEFAULT 0")

    connection.execute(f"PRAGMA user_version={CURRENT_SCHEMA_VERSION}")
    return previous, CURRENT_SCHEMA_VERSION

