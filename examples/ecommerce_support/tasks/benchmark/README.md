# Frozen benchmark corpus

`train.json`, `validation.json`, and `test.json` are deterministically generated, non-overlapping schema-v1 suites containing 120, 40, and 80 cases. `manifest.json` freezes their generator version, seed, SHA-256 hashes, category counts, and tags. Test-only templates add Unicode/OOD inputs, unknown tools, repeated refunds, stale versions, negative-value exploits, and call-ID collisions. Regenerate exactly with `python scripts/build_benchmark_corpus.py`.
