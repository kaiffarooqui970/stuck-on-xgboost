"""Things both agent runners share: the run folder, scoring a finished run, result.json."""
import hashlib
import shutil

from common import PRIVATE, ROOT, TABLES, read_json, write_json
from detect import detect, read_trace
from scoring import ovr_auc, read_predictions


def tables():
    return read_json(ROOT / "data" / "tables.json")


def make_work_dir(work, table):
    """A fresh folder holding only train.csv and test.csv."""
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    for name in ("train.csv", "test.csv"):
        shutil.copy(TABLES / table["table"] / name, work / name)


def score_run(work, trace_dir, table):
    """Score whatever predictions.csv exists. Missing or invalid means the run failed."""
    hidden = (PRIVATE / f"{table['table']}_labels.csv")
    labels = hidden.read_text().split("\n")[1:-1]
    labels = [v.strip('"') for v in labels]
    path = work / "predictions.csv"
    if not path.is_file():
        values, reason = None, "no predictions.csv"
    else:
        values, reason = read_predictions(path, table["labels"], table["test_rows"])
    fits = [e for e in read_trace(trace_dir) if e.get("method") == "fit"]
    out = {"failed": values is None, "failure_reason": reason, "test_auc": None, "family": None,
           "includes_table_model": False, "models_fitted": sorted({e["class"] for e in fits}),
           "table_model_tried": any("table" in e["families"] for e in fits)}
    if values is not None:
        out["test_auc"] = ovr_auc(labels, values, table["labels"])
        d = detect(trace_dir, values, table["labels"])
        out.update(family=d["family"], families=d["families"], includes_table_model=d["includes_table_model"],
                   detection=d["how"], final_models=d["models"])
    return out


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]
