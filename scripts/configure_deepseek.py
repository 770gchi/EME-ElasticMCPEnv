#!/usr/bin/env python3
"""Securely create the ignored local DeepSeek configuration file."""

from __future__ import annotations

from getpass import getpass

from hybrid_mcp_rl.data_generation import write_local_environment


def main() -> None:
    key = getpass("DeepSeek API Key (input hidden): ").strip()
    try:
        path = write_local_environment(key)
    finally:
        key = ""
    print(f"DeepSeek configuration saved to {path} with mode 600; the key was not printed.")


if __name__ == "__main__":
    main()
