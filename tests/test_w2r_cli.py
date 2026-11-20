import hashlib
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_w2r_cli_writes_hashed_atomic_report(tmp_path):
    source = ROOT / "examples/ecommerce_support/tasks/w2r_smoke.json"
    output = tmp_path / "report.json"
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/run_w2r.py"), "--episodes", str(source), "--output", str(output)],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )

    assert result.returncode == 0, result.stderr
    report = json.loads(output.read_text())
    assert report["reference"] == "local_ecommerce"
    assert report["input_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert report["summary"]["w2r_success_rate"] == 0.5
    assert report["summary"]["false_success_rate"] == 0.5
    assert not list(tmp_path.glob(".report.json.*"))
