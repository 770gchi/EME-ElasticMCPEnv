#!/usr/bin/env python3
"""Manage proposal, validation, human review, promotion, and rollback lifecycle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hybrid_mcp_rl.traces import load_jsonl
from hybrid_mcp_rl.worldbook.lifecycle import WorldbookRegistry, proposal_from_record, validate_proposal


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)

    init = commands.add_parser("init")
    init.add_argument("--worldbook", type=Path, required=True)

    propose = commands.add_parser("propose")
    propose.add_argument("--calibration", type=Path, required=True)

    validate = commands.add_parser("validate")
    validate.add_argument("proposal_id")
    validate.add_argument("--historical", type=Path, required=True)
    validate.add_argument("--held-out", type=Path, required=True)
    validate.add_argument("--minimum-accuracy", type=float, default=1.0)
    validate.add_argument("--minimum-records", type=int, default=1)

    review = commands.add_parser("review")
    review.add_argument("proposal_id")
    decision = review.add_mutually_exclusive_group(required=True)
    decision.add_argument("--approve", action="store_true")
    decision.add_argument("--reject", action="store_true")
    review.add_argument("--reviewer", required=True)

    promote = commands.add_parser("promote")
    promote.add_argument("proposal_id")

    rollback = commands.add_parser("rollback")
    rollback.add_argument("--target")

    commands.add_parser("status")
    args = parser.parse_args()
    registry = WorldbookRegistry(args.registry)

    if args.command == "init":
        print(json.dumps({"active": registry.initialize(read_json(args.worldbook))}, indent=2))
    elif args.command == "propose":
        document = registry.active_document()
        records = [json.loads(line) for line in args.calibration.read_text(encoding="utf-8").splitlines() if line.strip()]
        submitted: list[str] = []
        for record in records:
            proposal = proposal_from_record(record, document)
            if proposal is not None:
                registry.submit(proposal)
                submitted.append(proposal.proposal_id)
        print(json.dumps({"submitted": submitted}, indent=2))
    elif args.command == "validate":
        proposal = registry.load_proposal(args.proposal_id)
        validated = validate_proposal(
            proposal,
            registry.active_document(),
            load_jsonl(args.historical),
            load_jsonl(args.held_out),
            minimum_accuracy=args.minimum_accuracy,
            minimum_calibration_records=args.minimum_records,
        )
        registry.save_proposal(validated)
        print(json.dumps(validated.validation.to_dict(), indent=2))
        if not validated.validation.passed:
            raise SystemExit(1)
    elif args.command == "review":
        reviewed = registry.review(args.proposal_id, approve=args.approve, reviewer=args.reviewer)
        print(json.dumps({"proposal_id": reviewed.proposal_id, "status": reviewed.status, "reviewer": reviewed.reviewer}, indent=2))
    elif args.command == "promote":
        print(json.dumps({"active": registry.promote(args.proposal_id)}, indent=2))
    elif args.command == "rollback":
        print(json.dumps({"active": registry.rollback(args.target)}, indent=2))
    else:
        print(json.dumps(registry.state(), indent=2))


if __name__ == "__main__":
    main()

