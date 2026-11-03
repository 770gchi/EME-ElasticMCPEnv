# Traces

`models.py` defines versioned action, observation, and episode contracts. `loader.py` reads canonical JSONL and adapts the original MVP call-record format. `validation.py` reports structural or state-schema errors without silently dropping records. `delta.py` converts canonical before/after snapshots into the same `StateTransition` representation used by the executable environment.

