# Router

`router.py` now exposes `ExecutorResolver`, the live compatibility path that chooses
program, simulator, or reference execution. `HybridRouter` remains an alias for
existing clients. Selection of scarce reference labels is a separate offline
responsibility under `calibration/selection.py`.

The router emits an inspectable decision with reason, confidence, and estimated cost. `strategies.py` provides always-sandbox, program-else-sandbox, static-confidence, risk-aware, and risk-plus-calibration-history baselines for controlled comparisons and ablations.

