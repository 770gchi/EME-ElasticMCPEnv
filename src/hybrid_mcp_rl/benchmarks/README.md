# Reconstruction benchmarks

This package evaluates an environment model against action/observation traces whose
reference observations are hidden from the predictor. It is intentionally separate
from `evaluation/`, whose legacy benchmark also scores the project's own runtime
route choices.

- `models.py` separates predictor inputs from reference labels.
- `dataset.py` converts validated canonical traces or verified task trajectories
  into reconstruction cases and fails fast on malformed reference labels.
- `baselines.py` provides dependency-free exact-replay and nearest-trace baselines.
- `worldbook.py` adapts the generic deterministic inducer to the same benchmark.
- `llm.py` implements strict Direct, Trace-RAG, and induced-Worldbook prompting
  baselines over one shared provider contract and request budget. Models emit a
  bounded state patch which is validated and deterministically applied locally;
  they never need to copy the complete input state into their response.
- `harness.py` turns any reconstruction baseline into a persistent episode with
  version checks, call-id idempotency, abstention handling, history propagation,
  and a compact action sequence ready for W2R replay. It is this project's
  harness contract, not a claim of official Trace2Env Harness equivalence.
- `reference_corpus.py` generates content-hashed, router-free ecommerce
  Construction evidence plus disjoint policy-boundary evaluation cases.
- `closed_loop.py` compares exact replay, trace retrieval, success-only
  worldbook, and policy-aware worldbook under one fixed-action WM→W2R protocol,
  including task-family/OOD slices and false-success reporting.
- `runner.py` reports coverage, result fidelity, generic state-effect precision/
  recall/F1, false success, no-op accuracy, and unsafe mutation.
- `splits.py` assigns complete episodes to Construction/Validation without using
  reference outcomes. `protocol.py` hashes all non-secret LLM/provider settings
  required for a frozen Test run. `statistics.py` produces paired win/tie/loss
  and 95% bootstrap intervals by resampling whole episodes.

External environments such as tau2 Retail should export the existing canonical
`TraceEvent` JSONL contract. Test labels must remain in a separate path and must
never be passed to a baseline constructor.
