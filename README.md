# Hybrid MCP Environment for Agentic RL

This repository is a minimal, reproducible ecommerce environment for studying trust-aware routing of agent tool calls. An agent sees one MCP interface while the environment selects one of three execution paths:

- **program** for deterministic SQLite-backed behavior;
- **simulator** for explicit, evidence-linked worldbook rules;
- **sandbox** for rare, risky, conflicting, or uncovered behavior.

The MVP uses no LLM API and no production data. Its reference sandbox is a stricter local policy implementation kept separate from the worldbook.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
pytest -q
python -m examples.ecommerce_support.demo
```

Start the stdio MCP server with:

```bash
hybrid-mcp-server
```

For persistent server state:

```bash
HYBRID_MCP_DATABASE=work/environment.sqlite3 \
HYBRID_MCP_CALIBRATION=work/calibration.jsonl \
hybrid-mcp-server
```

MCP clients can read `hybrid://capabilities` to negotiate executor and schema versions and inspect local health.

The default sandbox is local, but `HybridEnvironment` accepts a `SandboxAdapter` implementation. Only explicitly typed transient failures on calls that the adapter declares retry-safe use bounded retry; unknown exceptions, unsafe mutations, and business-policy denials are never retried. The circuit breaker admits a single half-open probe. External calibration JSONL redacts addresses, credentials, and user identifiers by default.

Summarize a calibration run with:

```bash
python scripts/summarize_calibration.py work/demo_calibration.jsonl
```

Worldbook repair is an explicit lifecycle:

```bash
python scripts/manage_worldbook.py --registry work/worldbook_registry \
  init --worldbook examples/ecommerce_support/worldbook/refund_rules.json

python scripts/manage_worldbook.py --registry work/worldbook_registry \
  propose --calibration work/demo_calibration.jsonl

# Then validate with canonical historical/held-out traces, review, and promote.
python scripts/manage_worldbook.py --registry work/worldbook_registry status
```

Promotion is impossible until replay validation passes and a named reviewer approves the proposal. Every promoted version remains available for rollback.

Run the versioned core benchmark with:

```bash
python scripts/run_benchmark.py \
  --suite examples/ecommerce_support/tasks/benchmark_v1.json \
  --output work/benchmark_v1_report.json
```

The report separates task/final-state correctness from route accuracy, simulator fidelity, unsafe sandbox misses, unnecessary sandbox use, exploit mutations, estimated cost, and latency.

Run environment-reconstruction baselines on separate canonical build and hidden-label test traces with:

```bash
python scripts/run_reconstruction_baselines.py \
  --build work/tau2-retail/build.jsonl \
  --test work/tau2-retail/test.jsonl \
  --output work/tau2-retail/baselines.json
```

This report is independent of the runtime's expected route labels. It compares exact replay, nearest-trace retrieval, and a conservatively induced deterministic worldbook. It includes exact-input split leakage auditing, seen/unseen and per-tool slices, coverage, observation fidelity, generic state-effect F1, false success, no-op accuracy, and unsafe mutation. The pinned tau2 Retail exporter and isolated setup instructions are in `integrations/tau2/`.

Compare offline Reference-query selection policies with an episode-grouped calibration pool:

```bash
python scripts/run_calibration_selection.py \
  --build work/tau2-retail/build.jsonl \
  --test work/tau2-retail/test.jsonl \
  --output work/tau2-retail/calibration-selection.json \
  --budgets 0,10,25,50
```

This is a one-shot label-selection experiment: selectors never receive Reference observations, and selected labels are joined only after ranking. It is separate from the live `ExecutorResolver` compatibility path. On the current deterministic worldbook, the tested selectors do not yet produce a meaningful advantage over random selection; this negative result is retained as a gate before making Router claims.

Compare router baselines and run sweeps/ablations with:

```bash
python scripts/run_router_experiments.py \
  --suite examples/ecommerce_support/tasks/benchmark_v1.json \
  --output work/router_experiments.json
```

The report includes always-sandbox, program-else-sandbox, static-confidence, risk-aware, and calibration-aware strategies plus a fidelity–safety–cost Pareto frontier.

Rebuild and run the frozen 240-case research corpus with:

```bash
python scripts/build_benchmark_corpus.py
python scripts/run_benchmark_corpus.py \
  --output work/benchmark_corpus_report.json
```

The checked-in manifest freezes 120 train, 40 validation, and 80 test cases. The test split includes OOD and exploit cases, and the corpus report includes per-split metrics, five deterministic shuffle seeds, Wilson proportion intervals, and cross-seed confidence intervals.

Generate the verified M6-A task/trajectory dataset without an API key:

```bash
python scripts/generate_sft_data.py \
  --output examples/ecommerce_support/tasks/sft_m6a
```

The generator creates versioned `TaskSpec` and provider-neutral trajectory JSONL, replays every trajectory in an isolated seeded environment, classifies verification failures, and rejects cross-split entity/template/expression leakage or near-duplicate requests before writing the dataset.

Run the complete provider pipeline locally without an API key:

```bash
python scripts/run_mock_provider_pipeline.py \
  --output work/m6b_mock \
  --limit 15
```

The offline M6-B path exercises structured provider requests, bounded repair, retries, rate-limit boundaries, executable verification, accepted/rejected audit files, atomic file replacement, and both generic-messages and OpenAI-compatible SFT exports.

Configure DeepSeek locally with hidden input (the ignored `.env.local` is written with mode `600`):

```bash
python scripts/configure_deepseek.py
```

Then run a minimal connection check followed by a balanced three-task provider experiment:

```bash
python scripts/run_deepseek_smoke.py
python scripts/run_deepseek_pipeline.py \
  --output work/m6b_deepseek \
  --limit 3
```

The DeepSeek adapter sends only prompts to `https://api.deepseek.com/chat/completions`. The model proposes a `TaskSpec` and ordered tool-call plan; it never supplies trusted observations. Local reference execution creates all tool results and the existing verifier decides whether the candidate enters accepted SFT output. Secret values are never serialized or printed.

The initial real-provider gate uses one source from each split. Candidates must adopt a source-specific `-deepseek-` task namespace, materially rewrite the request, use new template lineage IDs, pass cross-split leakage checks, and pass full reference replay. Audited artifacts are written under `work/m6b_deepseek/`.

Run the M7-A rollout baselines on all frozen M6-A tasks:

```bash
python scripts/run_rollout_baselines.py \
  --output work/m7a_baselines.json
```

The report compares scripted, seeded-random, and rule-based policies using the same observation/action/termination contract and decomposed rewards. Every artifact preserves the route decision, state versions, tool result, final task evaluation, environment/worldbook lineage, and individual reward components.

Run the API-free closed-loop world-model benchmark:

```bash
python scripts/run_closed_loop_world_model_benchmark.py \
  --output work/closed_loop_world_model_benchmark.json
```

This builds 24 Reference-only Construction cases: every tool has three successful and three denied examples, with disjoint entities and a frozen content hash. The same fixed action sequences then run on 20 validation/test tasks covering seen primitives, unseen composition, covered policy boundaries, and unseen high-value-refund/non-positive-coupon boundaries. Exact Replay, Trace Retrieval, success-only Worldbook, and policy-aware Worldbook share the same harness and independent router-free W2R replay.

The current regression result is deliberately mixed: Exact/Retrieval abstain on all held-out actions; success-only Worldbook reaches 100% WM task success but has 50% false success; policy-aware Worldbook reduces false success to 28.57% and raises exact `ok/data/state_after` agreement from 54.55% to 81.82%, but still falsely approves all four unseen high-value-refund/non-positive-coupon cases. Raw W2R success is 50% because 10/20 requests are supposed to fail; W2R label accuracy is 100%. These 20 deterministic tasks validate the protocol and expose missing evidence families, but are not an external benchmark claim.

Upgrade an existing persistent SQLite environment before use with:

```bash
hybrid-mcp-migrate path/to/environment.sqlite3
```

The exposed tools are `get_order`, `create_refund`, `change_address`, and `send_coupon`. Every tool accepts an optional `episode_id`, `call_id`, and `expected_state_version`, providing episode isolation, idempotent retries, and optimistic concurrency.

## Data flow

```text
Agent -> FastMCP adapter -> HybridEnvironment -> Router
                                            |-> Program (SQLite)
                                            |-> Worldbook simulator
                                            `-> Reference sandbox -> calibration JSONL
```

The service records the route reason, candidates, confidence, cost estimate, canonical transitions, state before/after, and provenance for every call. Mutations are atomic and can be retried safely with a caller-provided `call_id`. See [design.md](docs/design.md) for details.

## Repository map

- `configs/`: dependency-free JSON-compatible YAML settings.
- `src/hybrid_mcp_rl/`: environment, simulation, routing, MCP, calibration, verified data generation, rollout, and evaluation code.
- `src/hybrid_mcp_rl/traces/`: versioned trace contracts, JSONL loading, validation, legacy adaptation, and state-delta extraction.
- `examples/ecommerce_support/`: authored traces, worldbook, tasks, and runnable demo.
- `scripts/`: validation and smoke-test entry points.
- `tests/`: program, simulator, router, sandbox, audit, and MCP adapter tests.
- `docs/`: architecture, experiment plan, and the [complete project roadmap](docs/roadmap.md).

Each directory contains its own `README.md` describing the files located there.

Validate a trace file with:

```bash
python scripts/validate_traces.py examples/ecommerce_support/traces/refund_traces.jsonl
```

## Research assumptions and limits

Worldbook rules are executable only when their preconditions and confidence threshold are satisfied; missing evidence causes calibration rather than generation. The legacy runtime config assigns normalized executor weights, but these are not measured monetary or infrastructure costs. The local closed-loop suite now has explicit task-family/OOD and policy-boundary slices; the external reconstruction path separately uses executable tau2 Retail traces. Offline Direct/Trace-RAG/Worldbook predictors, a persistent world-model harness, fixed-policy closed-loop rollout, and local/τ² W2R replay now exist, but a production Reference service, adaptive LLM task agent, external task-family/OOD split, Gymnasium wrappers, and PPO/GRPO remain deferred.

## Method references

The architecture is informed by the official [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk), [EnvFactory](https://github.com/LARK-AI-Lab/EnvFactory), [Agent World Model](https://github.com/Snowflake-Labs/agent-world-model), [Trace2Env](https://github.com/ruyue0001/Trace2Env), and [Gymnasium environment API](https://gymnasium.farama.org/api/env/). No source code was copied or vendored from those projects.

