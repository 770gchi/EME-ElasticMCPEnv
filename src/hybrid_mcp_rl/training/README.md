# Training

`models.py` defines framework-neutral observations, `text | tool_call | stop` actions, episode metadata, decomposed reward and rollout artifacts. `episode.py` owns explicit termination/truncation and environment interaction. `reward.py` evaluates TaskSpec truth independently from the trajectory verifier and never treats simulator success alone as reward truth. `policies.py` provides scripted, seeded-random and rule-based baselines. `runner.py` runs isolated episodes/batches, contains policy failures, and preserves route, state-version, environment and reward lineage. `rollout.py` retains the original simple tool-call helper for compatibility.

M7-A does not depend on Gymnasium or a particular RL trainer. The single-machine training adapter and checkpoint lifecycle belong to M7-B.

