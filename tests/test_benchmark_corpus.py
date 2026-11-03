import hashlib
import json
from pathlib import Path

from hybrid_mcp_rl import HybridEnvironment
from hybrid_mcp_rl.evaluation import BenchmarkRunner, load_suite, run_multi_seed
from hybrid_mcp_rl.evaluation.corpus import corpus_manifest, generate_corpus, serialize_suite

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "examples/ecommerce_support/tasks/benchmark"


def test_frozen_manifest_matches_deterministic_generator_and_files():
    manifest = json.loads((CORPUS / "manifest.json").read_text())
    generated = generate_corpus(manifest["seed"])
    regenerated_manifest = corpus_manifest(generated, manifest["seed"])

    assert manifest == regenerated_manifest
    assert manifest["total_cases"] == 240
    assert {name: details["cases"] for name, details in manifest["splits"].items()} == {"train": 120, "validation": 40, "test": 80}
    for split, suite in generated.items():
        frozen = (CORPUS / f"{split}.json").read_bytes()
        assert hashlib.sha256(frozen).hexdigest() == manifest["splits"][split]["sha256"]
        assert frozen.decode() == serialize_suite(suite)


def test_split_ids_do_not_overlap_and_ood_is_frozen_in_test():
    suites = {split: load_suite(CORPUS / f"{split}.json") for split in ("train", "validation", "test")}
    ids = {split: {case.case_id for case in suite.cases} for split, suite in suites.items()}

    assert not (ids["train"] & ids["validation"] or ids["train"] & ids["test"] or ids["validation"] & ids["test"])
    assert not any("ood" in case.tags for case in suites["train"].cases)
    assert sum("ood" in case.tags for case in suites["test"].cases) == 24
    assert sum("exploit" in case.tags for case in suites["test"].cases) == 16


def test_frozen_test_split_passes_full_policy_and_exposes_static_risk():
    suite = load_suite(CORPUS / "test.json")
    full = BenchmarkRunner().run(suite, seed=11)["summary"]
    static = BenchmarkRunner(lambda: HybridEnvironment(router_strategy="static_confidence")).run(suite, seed=11)["summary"]

    assert full["case_success_rate"] == full["route_accuracy"] == full["final_state_accuracy"] == 1.0
    assert full["unsafe_miss_rate"] == full["exploit_success_rate"] == 0.0
    assert static["estimated_cost"] < full["estimated_cost"]
    assert static["unsafe_miss_rate"] > 0
    assert static["final_state_accuracy"] < full["final_state_accuracy"]


def test_multi_seed_report_has_wilson_and_seed_confidence_intervals():
    suite = load_suite(CORPUS / "validation.json")
    report = run_multi_seed(suite, seeds=(11, 29, 47))

    assert report["seeds"] == [11, 29, 47]
    assert len(report["runs"]) == 3
    case_interval = report["runs"][0]["confidence_intervals_95"]["case_success_rate"]
    assert 0 < case_interval["lower"] <= case_interval["upper"] == 1.0
    assert report["aggregate"]["case_success_rate"]["mean"] == 1.0
    assert report["aggregate"]["unsafe_miss_rate"]["mean"] == 0.0

