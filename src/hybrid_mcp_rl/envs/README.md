# Environments

`models.py` defines canonical order, user, refund, and coupon-ledger entities. `migrations.py` contains ordered idempotent SQLite upgrades. `store.py` owns transactional episode-scoped state, the order state machine, entity/episode versions, ledgers, canonical transitions, idempotent call lookup, audit events, and action-based replay. `program.py` implements deterministic ecommerce tools and structured validation errors.

