#!/usr/bin/env python3
"""Upgrade a persistent Hybrid MCP SQLite database to the current schema."""

from __future__ import annotations

import argparse
from pathlib import Path

from hybrid_mcp_rl.envs.store import EpisodeStore


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path, help="SQLite database file to migrate in place")
    args = parser.parse_args()
    if not args.database.exists():
        parser.error(f"database does not exist: {args.database}")
    store = EpisodeStore(str(args.database))
    previous, current = store.migration
    store.connection.close()
    print(f"Migrated {args.database}: schema v{previous} -> v{current}")


if __name__ == "__main__":
    main()

