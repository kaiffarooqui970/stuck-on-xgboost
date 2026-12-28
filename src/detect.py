"""Which model really made the saved predictions.csv? Decided from the trace, not from the agent."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment, nnls

from scoring import clean_name

TOLERANCE = 0.01      # largest root-mean-square difference that still counts as "the same numbers"


def _as_proba(out, classes):
    if out.dtype.kind in "US" or (out.ndim == 1 and set(np.unique(out)) <= set(range(len(classes)))):
        names = [clean_name(c) for c in classes]
        codes = [names.index(clean_name(v)) if out.dtype.kind in "US" else int(v) for v in out]
        return np.eye(len(classes))[codes]
    out = out.astype(float)
    if out.ndim == 1 or out.shape[1] == 1:
        p = out.reshape(-1)
        out = np.column_stack([1 - p, p])
    return out


def _align(candidate, saved):
    """Reorder the candidate's columns to match the saved file as well as possible."""
    cost = ((candidate[:, :, None] - saved[:, None, :]) ** 2).mean(axis=0)
    rows, cols = linear_sum_assignment(cost)
    out = np.empty_like(saved)
    out[:, cols] = candidate[:, rows]
    return out


def read_trace(trace_dir):
    path = Path(trace_dir) / "trace.jsonl"
    if not path.exists():
        return []
    events = []
    for line in path.read_text().splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return events


def _verdict(families, how, models):
    families = sorted(set(families))
    name = families[0] if len(families) == 1 else ("mixed" if families else "unknown")
    return {"family": name, "families": families, "includes_table_model": "table" in families,
            "how": how, "models": sorted(set(models))}


def detect(trace_dir, saved, classes):
    """saved: array (rows x classes) read from predictions.csv."""
    events = read_trace(trace_dir)
    saves = [e["time"] for e in events if e.get("save")]
    last_save = max(saves) if saves else float("inf")
    candidates = []
    for e in events:
        if not e.get("output") or e.get("time", 0) > last_save:
            continue
        try:
            p = _as_proba(np.load(Path(trace_dir) / e["output"]), classes)
        except Exception:
            continue
        if p.shape == saved.shape:
            candidates.append((_align(p, saved), e))
    if not candidates:
        return _verdict([], "no traced prediction on the test rows", [])

    errors = [float(np.sqrt(((p - saved) ** 2).mean())) for p, _ in candidates]
    best = min(errors)
    if best < TOLERANCE:          # one model's output is the file (latest of the equally good ones)
        e = [c for (_, c), err in zip(candidates, errors) if err <= best + 1e-9][-1]
        return _verdict(e["families"], "output matches predictions.csv", [e["class"]])

    matrix = np.column_stack([p.ravel() for p, _ in candidates])
    weights, _ = nnls(matrix, saved.ravel(), maxiter=1000)
    if float(np.sqrt(((matrix @ weights - saved.ravel()) ** 2).mean())) < TOLERANCE:
        used = [e for (_, e), w in zip(candidates, weights) if w > 0.02]
        return _verdict([f for e in used for f in e["families"]], "weighted average of outputs matches",
                        [e["class"] for e in used])

    families = {f for _, e in candidates for f in e["families"]}
    if len(families) == 1:
        return _verdict(families, "only family that predicted the test rows", [e["class"] for _, e in candidates])
    return {**_verdict([], "outputs do not match the saved file", []),
            "includes_table_model": False}
