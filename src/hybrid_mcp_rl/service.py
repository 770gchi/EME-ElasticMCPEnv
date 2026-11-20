"""Application service that owns routing, execution, audit, and metrics."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any
from uuid import uuid4

from hybrid_mcp_rl.calibration.logger import CalibrationLogger
from hybrid_mcp_rl.calibration.adapters import SandboxAdapter
from hybrid_mcp_rl.calibration.models import CalibrationVersions
from hybrid_mcp_rl.calibration.resilience import CircuitBreaker, RetryPolicy
from hybrid_mcp_rl.calibration.sandbox import ReferenceSandbox
from hybrid_mcp_rl.common.config import load_config
from hybrid_mcp_rl.common.models import RouteDecision, ToolCall, ToolResult
from hybrid_mcp_rl.envs.program import ProgramExecutor
from hybrid_mcp_rl.envs.store import EpisodeStore
from hybrid_mcp_rl.router.router import ExecutorResolver
from hybrid_mcp_rl.worldbook.simulator import WorldbookSimulator

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class HybridEnvironment:
    def __init__(
        self,
        *,
        database: str = ":memory:",
        router_config: str | Path | None = None,
        worldbook_path: str | Path | None = None,
        calibration_path: str | Path | None = None,
        sandbox_adapter: SandboxAdapter | None = None,
        sandbox_retry_policy: RetryPolicy | None = None,
        sandbox_circuit_breaker: CircuitBreaker | None = None,
        router_strategy: str | None = None,
        router_overrides: dict[str, Any] | None = None,
        seed_state: dict[str, Any] | None = None,
    ) -> None:
        self.store = EpisodeStore(database, seed_state=seed_state)
        config = load_config(router_config or PROJECT_ROOT / "configs/router/default.yaml")
        config.update(router_overrides or {})
        self.calibration = CalibrationLogger(calibration_path)
        self.program = ProgramExecutor(self.store)
        self.simulator = WorldbookSimulator(self.store, worldbook_path or PROJECT_ROOT / "examples/ecommerce_support/worldbook/refund_rules.json", float(config["simulator_min_confidence"]))
        self.executor_resolver = ExecutorResolver(
            self.store,
            self.program,
            self.simulator,
            config,
            strategy=router_strategy,
            calibration_records=lambda: self.calibration.records,
        )
        self.router = self.executor_resolver  # compatibility alias
        self.sandbox = ReferenceSandbox(
            self.store,
            adapter=sandbox_adapter,
            retry_policy=sandbox_retry_policy,
            circuit_breaker=sandbox_circuit_breaker,
        )
        self.executors = {executor.executor_type: executor for executor in (self.program, self.simulator, self.sandbox)}
        self.route_log: list[dict[str, Any]] = []
        self.idempotent_hits = 0

    def reset(self, episode_id: str) -> dict[str, Any]:
        return self.store.reset(episode_id)

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> "HybridEnvironment":
        return self

    def __exit__(self, exc_type: Any, exc: BaseException | None, traceback: Any) -> None:
        self.close()

    def step(self, call: ToolCall) -> ToolResult:
        call.call_id = call.call_id or str(uuid4())
        self.store.ensure_episode(call.episode_id)
        previous = self.store.event_by_call_id(call.episode_id, call.call_id)
        if previous is not None:
            if previous["call"] != call.to_dict():
                return ToolResult(
                    False,
                    call.tool_name,
                    call.episode_id,
                    previous["result"].get("executor_type", "program"),
                    error={"code": "idempotency_conflict", "message": "call_id was already used with a different call"},
                    call_id=call.call_id,
                )
            result = ToolResult.from_dict(previous["result"])
            result.idempotent_replay = True
            self.idempotent_hits += 1
            return result

        calibration_input: tuple[ToolResult | None, ToolResult] | None = None
        with self.store.atomic():
            before = self.store.snapshot(call.episode_id)
            version_before = self.store.get_state_version(call.episode_id)
            if call.expected_state_version is not None and call.expected_state_version != version_before:
                decision = RouteDecision(
                    ["concurrency_guard"],
                    "program",
                    f"Expected episode version {call.expected_state_version}, current version is {version_before}",
                    1.0,
                    0.0,
                )
                result = ToolResult(
                    False,
                    call.tool_name,
                    call.episode_id,
                    "program",
                    error={
                        "code": "version_conflict",
                        "message": "Episode state changed after the caller's observation",
                        "expected": call.expected_state_version,
                        "actual": version_before,
                    },
                    call_id=call.call_id,
                )
            else:
                decision, candidate = self.executor_resolver.decide(call)
                if decision.selected == "program":
                    result = self.program.execute(call)
                elif decision.selected == "simulator":
                    result = self.simulator.execute(call)
                else:
                    result = self.sandbox.execute(call)
                    sandbox_after = self.store.snapshot(call.episode_id)
                    result.state_before, result.state_after = before, sandbox_after
                    trusted_candidate = candidate if candidate and (candidate.ok or candidate.provenance) else None
                    calibration_input = (trusted_candidate, result)
            after = self.store.snapshot(call.episode_id)
            version_after = self.store.increment_state_version(call.episode_id, version_before) if result.transitions else version_before
            result.state_before, result.state_after = before, after
            result.call_id = call.call_id
            result.state_version_before = version_before
            result.state_version_after = version_after
            route_entry = {"call": call.to_dict(), "decision": decision.to_dict()}
            self.store.record_event(
                episode_id=call.episode_id,
                call_id=call.call_id,
                tool_name=call.tool_name,
                call=call.to_dict(),
                arguments=call.arguments,
                result=result.to_dict(),
                transitions=result.transitions,
                route=decision.to_dict(),
                before=before,
                after=after,
            )
        self.route_log.append(route_entry)
        if calibration_input:
            self.calibration.compare(
                call,
                *calibration_input,
                route_decision=route_entry["decision"],
                versions=CalibrationVersions(
                    environment_schema=1,
                    state_schema=self.store.schema_version,
                    router=f"{self.executor_resolver.version}:{self.executor_resolver.strategy.name}",
                    worldbook=f"{self.simulator.worldbook_version}:{self.simulator.worldbook_hash[:12]}",
                    sandbox_adapter=self.sandbox.adapter.name,
                    sandbox_adapter_version=self.sandbox.adapter.version,
                ),
            )
        return result

    def call(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        episode_id: str = "default",
        call_id: str | None = None,
        expected_state_version: int | None = None,
    ) -> ToolResult:
        return self.step(ToolCall(tool_name, arguments, episode_id, call_id, expected_state_version))

    def metrics(self) -> dict[str, Any]:
        counts = Counter(entry["decision"]["selected"] for entry in self.route_log)
        total = len(self.route_log)
        return {
            "total_calls": total,
            "executor_counts": dict(counts),
            "executor_share": {name: count / total for name, count in counts.items()} if total else {},
            "sandbox_calls": counts["sandbox"],
            "simulator_sandbox_mismatches": sum(record["is_mismatch"] for record in self.calibration.records),
            "estimated_cost": sum(entry["decision"]["estimated_cost"] for entry in self.route_log),
            "idempotent_hits": self.idempotent_hits,
        }

    def capabilities(self) -> dict[str, Any]:
        return {
            "environment_schema_version": 1,
            "state_schema_version": self.store.schema_version,
            "executors": {name: executor.capabilities().to_dict() for name, executor in self.executors.items()},
            "health": {name: executor.health().to_dict() for name, executor in self.executors.items()},
            "executor_resolver": {"version": self.executor_resolver.version, "strategy": self.executor_resolver.strategy.name},
            "router": {"version": self.executor_resolver.version, "strategy": self.executor_resolver.strategy.name},
        }

