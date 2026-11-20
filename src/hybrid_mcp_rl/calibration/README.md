# Calibration

`selection.py` defines offline, budgeted Reference-query strategies. Candidates
contain only action/state, simulator confidence/support, and declared risk; no
Reference observation is available to a selector. This is separate from live
executor resolution under `router/`.

`adapters.py` defines replaceable sandbox backends, their per-call retry-safety contract, and the independent local reference policy. `sandbox.py` retries only typed transient failures on adapter-declared retry-safe calls. `resilience.py` provides the typed failures, bounded retry policy, and a circuit breaker with one half-open probe. `models.py` defines schema-v1 calibration records and version lineage; `diff.py` compares complete responses and semantic entity transitions; `aggregate.py` produces discrepancy slices. `logger.py` classifies and writes recursively redacted JSONL. Business-state audit data remains in SQLite for replay.

