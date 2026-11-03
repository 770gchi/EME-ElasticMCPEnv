# Experiment Plan

The first experiments measure task success, executor share, sandbox count, estimated execution cost, simulator/reference mismatch rate, and state consistency over multi-call episodes.

1. Establish deterministic unit-test and demo baselines.
2. Vary simulator confidence and high-value thresholds.
3. Add held-out traces containing refund-window and state conflicts.
4. Measure the trade-off between sandbox cost and incorrect simulated transitions.
5. Add an offline proposal/review loop for rule repair.
6. Only after environment fidelity is stable, connect an SFT generator and an online RL rollout backend.

The current demo is deliberately small and should not be interpreted as an empirical result.

