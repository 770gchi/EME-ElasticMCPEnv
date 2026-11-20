# Scripts

`run_reconstruction_baselines.py` evaluates exact-replay, nearest-trace, and
deterministically induced worldbook baselines on separate canonical build and
hidden-label test traces.

`run_calibration_selection.py` holds out an episode-grouped calibration pool from
Build traces and compares random, uncertainty, support, risk, diversity, and
combined query policies at fixed Reference-label budgets.

`prepare_reconstruction_splits.py` creates a deterministic episode-level
Construction/Validation split from external Build traces. It uses action tool
names for coverage stratification, never observation labels, and writes hashes,
episode assignments, and tool counts to `split_manifest.json`.

`run_llm_world_model_baselines.py` compares Direct, Trace-RAG, and induced-
Worldbook LLM environment models using the same provider, environment contract,
hidden test labels, decoding settings, and content-addressed response cache. A
`--limit 1 --top-k 1` run is the recommended credential/connectivity smoke test before a
full paid evaluation. The default output allowance is 8192 tokens because
reasoning-capable providers may consume part of that allowance before emitting
the required JSON object; provider/schema failures remain explicit abstentions.
Every run requires `--evaluation-role`. `smoke` is the only role that accepts
`--limit`; `validation` evaluates the complete held-out split; `test` requires a
hash-verified config produced by `freeze_llm_benchmark_protocol.py` and rejects
different Construction/environment inputs. Freezing also requires the pinned
upstream source manifest; the resulting config binds the one-time Test run to
the official Test file hash.

`run_w2r.py` reads schema-v1 world-model action sequences and replays them in
the router-free local ecommerce reference (Program + strict Sandbox only). It
reports Real/WM/W2R success, matched-subset consistency ratio, false success,
and first observation divergence. The adapter is deliberately named
`local_ecommerce`; τ² W2R requires a separate upstream adapter.

`run_closed_loop_world_model_benchmark.py` constructs Exact Replay, Trace
Retrieval, success-only Worldbook, and policy-aware Worldbook from 24
Reference-only cases with balanced success/denial evidence. It runs fixed action
sequences over seen primitives, composition OOD, covered policy boundaries, and
an unseen high-value boundary, then independently replays those actions in local
Reference. The report keeps real/WM/W2R labels, false success, abstentions,
observation divergence, family slices, and leakage audits separate. It requires
no API key.

Contains trace/worldbook validation, calibration/lifecycle management, frozen corpus generation, benchmark/router experiments, scripted rollout, M7-A multi-policy baseline reporting, simulator/reference gap evaluation, SQLite migration, deterministic M6-A generation, the API-free Mock provider pipeline, secure DeepSeek configuration, a minimal DeepSeek smoke check, and a small verified DeepSeek generation run.

