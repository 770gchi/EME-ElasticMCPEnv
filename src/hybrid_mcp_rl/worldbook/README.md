# Worldbook

`induction.py` contains domain-independent deterministic rule induction for
structured traces. It learns low-cardinality and target-entity conditions,
conservative numeric upper/lower partitions, call-id-bound dynamic entity
creation, auditable response templates, and safely applicable state patches.
Evidence gaps, ambiguous rules, unrenderable responses, or unsafe mutations
produce abstention. Disjoint numeric regions are not yet induced automatically
and remain an explicit OOD limitation.

`builder.py` deterministically constructs content-addressed candidates. `lifecycle.py` turns calibration records into patch proposals, validates them by historical/held-out replay and invariants, requires explicit human review, and manages immutable promotion/rollback versions. `models.py` and `simulator.py` provide the conservative runtime.

