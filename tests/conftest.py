"""Point the code at a throwaway artifacts directory before anything imports backend.config."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TEST_ARTIFACTS = Path(tempfile.mkdtemp(prefix="nexus_test_"))
os.environ["NEXUS_ARTIFACTS"] = str(TEST_ARTIFACTS)
os.environ["NEO4J_PASSWORD"] = ""  # tests never touch a real Neo4j


def pytest_sessionfinish(session, exitstatus):
    """Delete the throwaway artifacts after a green run; keep them for debugging after a failure."""
    if exitstatus == 0:
        shutil.rmtree(TEST_ARTIFACTS, ignore_errors=True)
    else:
        print(f"\ntest artifacts kept for debugging: {TEST_ARTIFACTS}")


@pytest.fixture(scope="session")
def pipeline_artifacts() -> Path:
    """Run the full pipeline (generate → GNN → Flink → churn → ClickHouse) at tiny scale once."""
    if not (TEST_ARTIFACTS / "metrics.json").exists():
        result = subprocess.run(
            [sys.executable, "-m", "backend.pipeline", "--scale", "tiny", "--skip-neo4j"],
            cwd=ROOT, env=os.environ.copy(), capture_output=True, text=True, timeout=900)
        assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    return TEST_ARTIFACTS
