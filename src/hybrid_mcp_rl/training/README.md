# Training

`models.py` defines framework-neutral observations, `text | tool_call | stop` actions, episode metadata, decomposed reward and rollout artifacts. `episode.py` owns explicit termination/truncation and environment interaction. `world_model_episode.py` runs the same Policy contract against a persistent reconstruction harness without calling Reference. `reward.py` evaluates TaskSpec truth independently from the trajectory verifier, distinguishes required successful tools from required valid attempts, and never treats simulator success alone as reward truth. `policies.py` provides scripted, seeded-random and rule-based baselines. `runner.py` runs isolated real or world-model episodes/batches, contains policy failures, and preserves route, state-version, environment and reward lineage. `rollout.py` retains the original simple tool-call helper for compatibility.

M7-A does not depend on Gymnasium or a particular RL trainer. The single-machine training adapter and checkpoint lifecycle belong to M7-B.

