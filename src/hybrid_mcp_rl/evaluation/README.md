# Evaluation

`models.py` defines versioned benchmark suites, cases, and expected steps. `runner.py` executes isolated episodes and reports correctness, fidelity, safety, cost, and latency. `corpus.py` deterministically builds the frozen 240-case train/validation/test corpus and its hash manifest. `statistics.py` adds Wilson intervals and multi-seed aggregation. `experiments.py` compares five router baselines, runs threshold sweeps and ablations, and computes a fidelity–safety–cost Pareto frontier. `metrics.py` retains the lightweight environment summary helper.

