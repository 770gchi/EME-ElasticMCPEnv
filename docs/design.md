# Design

## Control and data flow

```text
ToolCall
  |
  v
MCP adapter (schema/transport only)
  |
  v
HybridEnvironment ---- captures state_before and audit metadata
  |
  v
Router -- candidate, route, reason, confidence, estimated cost
  |--------------------|-----------------------|
  v                    v                       v
Program             Simulator             Reference sandbox
(SQLite rules)      (worldbook rule)       (independent strict rules)
  |                    |                       |
  `--------------------+-----------------------'
                       |
                       v
              ToolResult + state_after
                       |
           sandbox route only: compare candidate
                       |
                       v
                 calibration JSONL
```

`HybridEnvironment` is the transaction coordinator. The MCP layer owns no policy. Program tools validate arguments and order state, the simulator may commit only a matched rule, and the sandbox never imports or reuses a worldbook rule object.

## State and episodes

`EpisodeStore` keeps orders, users, refund records, coupon ledger entries, and events in SQLite, partitioned by `episode_id`. The first access lazily seeds an episode. `reset()` restores its seed state without touching other episodes. A mutating call and its audit event commit in one transaction. Caller-provided `call_id` values are idempotency keys: an exact retry returns the stored result, while reuse with a different payload is rejected. Each event stores canonical entity transitions plus diagnostic before/after snapshots. Replay starts from the seed and applies transitions; it does not trust the saved after snapshots.

Orders follow an explicit forward state machine (`pending -> processing -> shipped -> delivered -> refunded`) and carry entity versions. Episodes carry a separate `state_version`. A caller may submit `expected_state_version`; the service checks it while holding the write transaction and returns `version_conflict` instead of applying a stale mutation. Schema upgrades are ordered and idempotent, with the current SQLite schema at version 3.

## Trace contracts

New traces use schema-v1 JSONL events grouped into episodes. Agent `action` events identify a tool, arguments, and `call_id`; tool `observation` events carry structured success/error data and, when available, canonical `state_before` and `state_after`. Validation rejects broken sequence numbers, duplicate identities, orphan observations, incomplete state pairs, unsupported schema versions, and invalid state collections. Legacy MVP call records are adapted without inventing missing state: they remain valid evidence but emit a `missing_state_pair` warning and cannot contribute transition deltas.

Offline delta extraction emits the same `StateTransition` schema as online execution. This is the contract that the next worldbook builder will use for rule effects.

## Candidate worldbook construction

The deterministic builder groups examples by tool, categorical state, observed outcome, and canonical state effect. It aggregates supported numeric bounds, retains stable response fields, and records support, conflicts, transition evidence, coverage, and held-out accuracy. Conflicting outcome groups remain separate candidate rules and are reported when their preconditions overlap on observed examples. Rules without complete transition evidence, successful outcomes, and a non-empty effect are marked non-executable with zero confidence.

Every build emits a candidate-only manifest containing build configuration, portable source file hashes, episode counts, and a SHA-256 content hash over the complete deterministic build input and rules. Candidate construction never promotes a rule into the active worldbook.

## Executor and MCP boundary

Program, simulator, and sandbox implement one runtime-checkable contract: `supports`, `preview`, `execute`, `capabilities`, and `health`. Capability records declare executor version, tools, preview behavior, statefulness, and isolation. The MCP server exposes this information at `hybrid://capabilities` with environment and state schema versions.

The stdio transport is tested with an actual SDK client and subprocess server, including tool discovery, structured results/errors, idempotency, optimistic versions, all executor routes, episode isolation, and persistent SQLite state across server restarts. `HYBRID_MCP_DATABASE` and `HYBRID_MCP_CALIBRATION` configure those persistent paths. Client-side timeout and broken-stream failures are normalized separately from application-level `ToolResult` errors. A timed-out in-flight stdio call invalidates the current SDK session, so retry must use a newly opened transport.

The sandbox executor wraps a replaceable adapter; the default local reference policy remains independent from worldbook rules. Only adapter exceptions and explicitly transient error codes are retried. Policy denials and validation failures return immediately. Exhausted transient calls count once toward a circuit breaker, which fails fast while open and permits a recovery probe after its timeout. Capability compatibility is checked against explicit environment, state, and executor version policies before a future remote adapter is trusted.

SQLite audit state remains complete because replay depends on it. External calibration JSONL is a different trust boundary: address/credential fields are removed and user identifiers are deterministically pseudonymized, including user IDs used as map keys.

## Calibration records

Every sandbox comparison emits a schema-v1 record with a stable lineage-derived ID, the route decision, simulator and sandbox results, complete field-level response diff, semantic entity-transition diff, and environment/state/router/worldbook/sandbox-adapter versions. Transition comparison ignores implementation metadata such as entity version counters and executor labels while retaining business fields.

Classifications identify actionable root causes: `missing_rule`, `overbroad_rule`, `wrong_precondition`, `wrong_state_effect`, `response_contract_mismatch`, `outcome_mismatch`, `error_code_mismatch`, and `sandbox_failure`. A missing candidate can still retain the observed sandbox transition without being mislabeled as an effect error. Aggregation reports mismatch and classification counts by tool, worldbook, and sandbox adapter lineage.

## Rule repair lifecycle

Calibration records may create a `RulePatchProposal`, never an active edit. A proposal is bound to the canonical hash of its base worldbook and contains its source calibration record IDs. Validation applies it only in memory, checks schema and invariants, and replays transition-supported historical and held-out traces against configurable accuracy and evidence thresholds. Missing replay splits or regressions fail validation.

Only a named human reviewer can approve a passed proposal. Promotion writes a new immutable content-addressed version and atomically changes the registry's active pointer. If another proposal has already changed that pointer, base-hash checking rejects the stale promotion. Rollback moves the pointer to a known immutable prior version and records that movement in history.

## Benchmark contract

Schema-v1 benchmark suites contain isolated cases with ordered tool steps, expected executor/outcome/error/data, sandbox-safety labels, unchanged-state paths, and final-state assertions. Each case receives a fresh environment and episode. The runner measures step and case success separately from final-state accuracy and route accuracy.

Safety metrics include sandbox-required misses, unnecessary sandbox routing, and exploit cases that mutate protected paths despite rejection. Simulator fidelity considers structured outcome/data and forbidden state changes. Router cost comes from route decisions; latency is measured around actual local execution and reported as mean/p50/p95. The initial ecommerce core suite has 15 cases and 18 steps and serves as a regression baseline, not a statistically sufficient research benchmark.

The frozen research corpus is generated deterministically from versioned templates and committed with a content-hash manifest. Its 240 cases are split into train/validation/test sets of 120/40/80 without overlapping case IDs; training excludes OOD templates, while the test split includes 24 OOD and 16 exploit cases. Safety assertions compare protected paths from live repository snapshots before and after each call, so early failures such as idempotency conflicts cannot hide mutations behind an incomplete response snapshot.

Corpus reports preserve the execution seed and metric sample counts. Proportion metrics include Wilson 95% intervals, and five seeded case-order runs provide cross-seed confidence intervals and latency ranges. Case ordering changes by seed while each case retains a fresh isolated episode, allowing reproducibility checks without introducing state leakage.

## Verified task and trajectory generation

M6-A separates task meaning from provider output. A versioned `TaskSpec` carries its complete initial state, user request, available tools, success predicates, forbidden calls or state paths, maximum steps, and lineage. Trajectories use provider-neutral user/assistant/tool messages with explicit call IDs, names, arguments, and structured observations.

The deterministic generator draws from state templates, trace evidence, and benchmark hard slices. Before export, the verifier seeds a fresh environment with the task state, validates every tool call against the exposed schema, executes it, compares the recorded observation and canonical transitions, and checks success, forbidden behavior, step limits, and final termination. Failures retain explicit categories. The frozen M6-A JSONL contains 15/15 passing trajectories across 5/5/5 train/validation/test tasks; its manifest records hashes, seed, provider metadata, environment/worldbook lineage, and leakage results. Split-specific entity IDs, state/rule template IDs and expression families are disjoint, with approximate request deduplication checked across splits.

Optional provider generation never trusts model-authored observations. DeepSeek receives a source TaskSpec and returns a new TaskSpec plus a minimal ordered tool-call plan. The local reference environment executes that plan to construct tool messages and canonical transitions, after which the same verifier gates acceptance. A novelty guard rejects copied source IDs/requests and confines new IDs to a source-specific namespace; batch leakage checks remain mandatory. Provider response text is retained only by hash in generation records, while usage, latency, attempts, prompt hash, model and provider version remain auditable.

## Online rollout and reward

M7-A exposes framework-neutral observations containing the user request, exact available-tool schemas, latest tool result, history, and episode metadata. Policies emit only assistant text, one tool call, or stop. The episode owns invalid-action handling, explicit termination, max-step truncation and state versions; policies cannot alter the router or worldbook.

Reward is stored as components rather than only a scalar: task success, final-state correctness, invalid-call penalty, sandbox cost, step penalty and exploit penalty. Task truth is recalculated from TaskSpec conditions, required tools and protected paths against live canonical state, independently from the trajectory verifier and simulator outcome. Required-tool checks prevent read-only tasks from succeeding by stopping before the lookup. A required sandbox call can remain successful with a modest cost, while unauthorized mutation receives a dominant exploit penalty. Rollout artifacts preserve every observation, action, tool result, route, state version, component reward, final evaluation, configuration and environment lineage.

## Router experiments

Routing is strategy-driven rather than hard-coded. Baselines include always-sandbox, program-else-sandbox, static confidence, risk-aware, and risk-plus-calibration-history. Calibration-aware routing computes mismatch rate only from records tied to the candidate rule provenance. Threshold sweeps vary simulator confidence and high-value cutoffs; ablations remove calibration history, risk features, or the simulator.

Pareto selection treats lower estimated cost, higher final-state accuracy, and higher safety (`1 - unsafe_miss_rate`) as simultaneous objectives. On the core suite, static confidence is cheaper but unsafe on the known policy conflict, while risk-aware strategies pay one additional sandbox call to recover full safety and final-state fidelity. Always-sandbox is neither a correctness oracle nor a useful low-cost policy because the strict reference adapter intentionally does not implement deterministic program tools.

## Conservative simulation

A worldbook rule includes a tool, preconditions, state effect, response template, evidence IDs, and confidence. Rule selection is deterministic. Unsupported state, conflicting evidence, or low confidence returns `needs_calibration`; it never fabricates a transition.

## Routing and calibration

Deterministic tools route to program. A supported normal refund routes to the simulator. High-value, risk-flagged, unknown, uncovered, or low-confidence cases route to the sandbox. When that happens, the simulator's non-mutating candidate is compared with the reference result for success, key output fields, and error code. Differences are append-only records; the MVP does not update rules automatically.

