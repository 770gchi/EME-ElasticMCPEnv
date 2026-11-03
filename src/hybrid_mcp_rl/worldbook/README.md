# Worldbook

`builder.py` deterministically constructs content-addressed candidates. `lifecycle.py` turns calibration records into patch proposals, validates them by historical/held-out replay and invariants, requires explicit human review, and manages immutable promotion/rollback versions. `models.py` and `simulator.py` provide the conservative runtime.

