"""Console entry point for explicit database migrations."""

from __future__ import annotations

import argparse
from pathlib import Path

from .store import EpisodeStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Migrate a Hybrid MCP SQLite database")
    parser.add_argument("database", type=Path)
    args = parser.parse_args()
    if not args.database.exists():
        parser.error(f"database does not exist: {args.database}")
    store = EpisodeStore(str(args.database))
    previous, current = store.migration
    store.connection.close()
    print(f"Migrated {args.database}: schema v{previous} -> v{current}")

