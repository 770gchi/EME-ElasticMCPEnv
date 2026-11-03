# Calibration

`adapters.py` defines replaceable sandbox backends and the independent local reference policy. `sandbox.py` wraps a backend with transient-only retry and a circuit breaker. `models.py` defines schema-v1 calibration records and version lineage; `diff.py` compares complete responses and semantic entity transitions; `aggregate.py` produces discrepancy slices. `logger.py` classifies and writes recursively redacted JSONL. Business-state audit data remains in SQLite for replay.

