import json
import subprocess
import sys
from pathlib import Path

from hybrid_mcp_rl.benchmarks import LLMBenchmarkProtocol


ROOT = Path(__file__).resolve().parents[1]


def protocol():
    return LLMBenchmarkProtocol(
        provider_base_url="https://provider.test",
        model="model",
        modes=("direct",),
        temperature=0,
        max_tokens=100,
        top_k=1,
        max_prompt_chars=10_000,
        max_repairs=1,
        timeout_seconds=60,
        retry_attempts=2,
        construction_sha256="a" * 64,
        environment_sha256="b" * 64,
    )


def test_freeze_cli_verifies_complete_validation_and_manifest(tmp_path):
    report = {
        "evaluation_role": "validation",
        "limited_test_prefix": None,
        "benchmark_protocol": protocol().to_dict(),
        "inputs": {"construction_sha256": "a" * 64, "evaluation_sha256": "c" * 64},
        "results": [{"generation": {"provider_errors": 0}}],
    }
    manifest = {"source": {"sha256": "d" * 64}, "construction": {"sha256": "a" * 64}, "validation": {"sha256": "c" * 64}}
    source_manifest = {"environment": {"sha256": "b" * 64}, "splits": {"build": {"sha256": "d" * 64}, "test": {"sha256": "e" * 64}}}
    report_path = tmp_path / "report.json"
    manifest_path = tmp_path / "manifest.json"
    source_manifest_path = tmp_path / "source-manifest.json"
    output = tmp_path / "frozen.json"
    report_path.write_text(json.dumps(report))
    manifest_path.write_text(json.dumps(manifest))
    source_manifest_path.write_text(json.dumps(source_manifest))

    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/freeze_llm_benchmark_protocol.py"),
            "--validation-report", str(report_path),
            "--split-manifest", str(manifest_path),
            "--source-manifest", str(source_manifest_path),
            "--output", str(output),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )

    assert result.returncode == 0, result.stderr
    frozen = json.loads(output.read_text())
    assert LLMBenchmarkProtocol.from_dict(frozen["protocol"]) == protocol()
    assert frozen["selected_from"]["validation_sha256"] == "c" * 64
    assert frozen["selected_from"]["official_test_sha256"] == "e" * 64


def test_freeze_cli_rejects_provider_errors(tmp_path):
    report = {
        "evaluation_role": "validation",
        "limited_test_prefix": None,
        "benchmark_protocol": protocol().to_dict(),
        "inputs": {"construction_sha256": "a" * 64, "evaluation_sha256": "c" * 64},
        "results": [{"generation": {"provider_errors": 1}}],
    }
    manifest = {"source": {"sha256": "d" * 64}, "construction": {"sha256": "a" * 64}, "validation": {"sha256": "c" * 64}}
    source_manifest = {"environment": {"sha256": "b" * 64}, "splits": {"build": {"sha256": "d" * 64}, "test": {"sha256": "e" * 64}}}
    report_path = tmp_path / "report.json"
    manifest_path = tmp_path / "manifest.json"
    source_manifest_path = tmp_path / "source-manifest.json"
    report_path.write_text(json.dumps(report))
    manifest_path.write_text(json.dumps(manifest))
    source_manifest_path.write_text(json.dumps(source_manifest))

    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/freeze_llm_benchmark_protocol.py"),
            "--validation-report", str(report_path),
            "--split-manifest", str(manifest_path),
            "--source-manifest", str(source_manifest_path),
            "--output", str(tmp_path / "frozen.json"),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )

    assert result.returncode != 0
    assert "provider errors" in result.stderr


def test_benchmark_cli_rejects_test_without_frozen_config_and_validation_limit():
    script = str(ROOT / "scripts/run_llm_world_model_baselines.py")
    common = [sys.executable, script, "--build", "b", "--test", "t", "--environment", "e", "--output", "o"]

    test_result = subprocess.run(common + ["--evaluation-role", "test"], cwd=ROOT, text=True, capture_output=True)
    validation_result = subprocess.run(common + ["--evaluation-role", "validation", "--limit", "1"], cwd=ROOT, text=True, capture_output=True)

    assert test_result.returncode == 2 and "require --frozen-config" in test_result.stderr
    assert validation_result.returncode == 2 and "only valid for smoke" in validation_result.stderr
