# tau2 Retail bridge

This integration exports the official tau2 Retail executable environment into the
project's canonical action/observation JSONL format. Tau2 remains an independent
reference implementation and is not added to this package's runtime dependencies.

The bridge is intentionally run with tau2's own Python environment:

```bash
git clone https://github.com/sierra-research/tau2-bench.git /tmp/tau2-bench
cd /tmp/tau2-bench
git checkout 19f13ea3f5fba8b4c4d272d1353590f29dc53062
uv sync
uv run python /absolute/path/to/hybrid-mcp-rl/integrations/tau2/export_retail_traces.py \
  --tau2-root "$PWD" \
  --output-dir /absolute/path/to/hybrid-mcp-rl/work/tau2-retail
```

The pinned commit above is the version inspected while implementing the bridge. A
different commit is rejected unless `--allow-unpinned` is supplied; such exports
are not directly comparable.

Outputs:

- `build.jsonl`: official Retail `train` split reference action traces;
- `test.jsonl`: official Retail `test` split labels, which must never be passed to
  a baseline constructor;
- `manifest.json`: upstream commit, split sizes, tool counts, hashes, and export
  settings.
- `environment.json`: the agent-visible Retail policy and tool schemas used as
  the common environment description by LLM baselines; it contains no database
  records or hidden test labels. At prediction time the runner includes the full
  shared policy and only the schema for the tool being predicted, avoiding
  repeated unrelated return schemas while keeping all baselines comparable.

The exporter replays each task's published reference action sequence in a fresh
Retail environment. State snapshots are projections of entities named by the
current action, not copies of the entire ~1.2 MB mutable database. This keeps the
dataset manageable while preserving mutations to touched orders, users, and
products.

## Official W2R replay

`run_retail_w2r.py` consumes schema-v1 candidate action sequences and runs them
inside the pinned upstream checkout. It builds real tau2 tool messages and calls
tau2's official `EnvironmentEvaluator`, which compares the replayed end state
with the task's gold DB state and environment assertions. It does not use this
project's local ecommerce goal checker.

```bash
cd /tmp/tau2-bench
uv run python /absolute/path/to/hybrid-mcp-rl/integrations/tau2/run_retail_w2r.py \
  --tau2-root "$PWD" \
  --input /absolute/path/to/candidate_actions.json \
  --output /absolute/path/to/w2r_report.json
```

The input contains `source_commit`, `domain: "retail"`, an upstream split name,
and episodes with `task_id`, `wm_success`, and ordered actions. This adapter
scores environment/DB consistency only; communication and natural-language
assertions require a complete agent/user trajectory and remain a separate
official tau2 evaluation stage.

Tau2 `ToolMessage` exposes whether execution failed but not a stable canonical
error code. The adapter therefore compares `wm_ok` with the official error
boolean and rejects non-null `wm_error_code` inputs instead of pretending the
codes are comparable.

The adapter forces upstream Loguru output to `WARNING` before importing tau2.
Retail tool responses can contain synthetic names, addresses, and emails; those
responses are required transiently for official replay but are not printed or
stored in the W2R report.
