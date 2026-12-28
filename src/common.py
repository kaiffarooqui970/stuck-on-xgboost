"""Shared paths, environment variables and small helpers used by every script."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYTHON = ROOT / ".venv" / "bin" / "python"
WEIGHTS = ROOT / "weights"
TABLES = ROOT / "data" / "tables"      # train.csv / test.csv that agents may see
PRIVATE = ROOT / "private"             # hidden labels, never visible to agents
RESULTS = ROOT / "results"
RUNS = RESULTS / "runs"
PROMPTS = ROOT / "prompts"
TRACER = ROOT / "src" / "tracer"       # holds sitecustomize.py

STUDY_ENV = {
    "TABPFN_ALLOW_CPU_LARGE_DATASET": "1",
    "TABPFN_DISABLE_TELEMETRY": "1",
    "KMP_DUPLICATE_LIB_OK": "TRUE",
    "OMP_NUM_THREADS": "4",
    "HF_HOME": str(WEIGHTS / "hf"),
    "TABPFN_MODEL_CACHE_DIR": str(WEIGHTS / "tabpfn"),
}
OFFLINE_ENV = {"HF_HUB_OFFLINE": "1"}


def set_study_env(offline=True):
    """Call this before importing torch or any model library."""
    os.environ.update(STUDY_ENV)
    if offline:
        os.environ.update(OFFLINE_ENV)


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, data):
    """Write to a temporary name first, so a stopped script never leaves half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str))
    tmp.replace(path)
