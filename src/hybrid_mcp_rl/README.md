# Core package

`service.py` coordinates execution. Subpackages isolate state, rules, routing, transport, calibration, data generation, training, evaluation, reconstruction benchmarks, and shared contracts.

The live executor compatibility path is named `ExecutorResolver`. Offline
Reference-label selection lives under `calibration/`; these are intentionally
different APIs.

