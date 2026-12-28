"""Turn results/runs and results/reference into results/summary.json.

    python src/analyse.py [--runs results/runs] [--out results/summary.json]
"""
import argparse

import numpy as np

from common import RESULTS, ROOT, read_json, write_json
from reference import MODELS as REFERENCE_MODELS
from run_common import tables

ARMS = ["list", "hint"]
FAMILIES = ["table", "boosted", "forest", "linear", "other", "mixed", "unknown", "failed"]
B, SEED = 2000, 0


def boot(by_table, stat):
    """95% percentile bootstrap over tables. by_table: {table: [values]}; stat: function of a flat array."""
    keys = sorted(k for k in by_table if by_table[k])
    if not keys:
        return {"est": None, "lo": None, "hi": None, "n": 0, "tables": 0}
    groups = [np.asarray(by_table[k], dtype=float) for k in keys]
    rng = np.random.default_rng(SEED)
    draws = [stat(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])) for _ in range(B)]
    lo, hi = np.percentile(draws, [2.5, 97.5])
    everything = np.concatenate(groups)
    return {"est": float(stat(everything)), "lo": float(lo), "hi": float(hi), "n": int(len(everything)),
            "tables": len(keys)}


def grouped(rows, value):
    out = {}
    for r in rows:
        v = value(r)
        if v is not None:
            out.setdefault(r["table"], []).append(v)
    return out


def load_reference():
    ref, best = {}, {}
    for t in tables():
        rows = {m: read_json(RESULTS / "reference" / f"{t['table']}_{m}.json") for m in REFERENCE_MODELS
                if (RESULTS / "reference" / f"{t['table']}_{m}.json").exists()}
        if len(rows) < len(REFERENCE_MODELS):
            continue
        ref[t["table"]] = rows
        top = max(r["cv_auc"] for r in rows.values())
        tied = [m for m in REFERENCE_MODELS if rows[m]["cv_auc"] >= top - 1e-12]
        best[t["table"]] = {"model": tied[0], "tied": tied, "test_auc": rows[tied[0]]["test_auc"], "cv_auc": top}
    return ref, best


def family_of(r):
    return "failed" if r["failed"] else r["family"]


def verdict(ci, threshold, predicted_below):
    if ci["est"] is None:
        return "unclear"
    lo, hi = ci["lo"], ci["hi"]
    if predicted_below:
        return "supported" if hi < threshold else "not supported" if lo >= threshold else "unclear"
    return "supported" if lo >= threshold else "not supported" if hi < threshold else "unclear"


def pairs(rows):
    index = {(r["table"], r["agent"], r["round"], r["arm"]): r for r in rows}
    for (table, agent, rnd, arm), a in sorted(index.items()):
        b = index.get((table, agent, rnd, "hint"))
        if arm == "list" and b:
            yield a, b


def summarise(rows, ref, best):
    agents = sorted({r["agent"] for r in rows})
    for r in rows:
        r["lost"] = None if r["failed"] else best[r["table"]]["test_auc"] - r["test_auc"]
        r["lost05"] = best[r["table"]]["test_auc"] - (0.5 if r["failed"] else r["test_auc"])
    out = {"agents": agents, "n_runs": len(rows), "n_failed": sum(r["failed"] for r in rows),
           "n_tables_kept": len(tables()), "n_tables_with_runs": len({r["table"] for r in rows}),
           "n_tables_complete": sum(sum(r["table"] == t["table"] and r["round"] == 1 for r in rows)
                                    == 2 * len(agents) for t in tables()),
           "max_round": max((r["round"] for r in rows), default=0),
           "share": {}, "lost": {}, "effect": {}, "failures": {}, "behaviour": {}}
    for agent in agents + ["all"]:
        mine = [r for r in rows if agent in ("all", r["agent"])]
        for key in ("share", "lost", "failures", "behaviour"):
            out[key][agent] = {}
        for arm in ARMS:
            sel = [r for r in mine if r["arm"] == arm]

            def share(test):
                ci = boot(grouped(sel, lambda r: float(test(r))), np.mean)
                ci["k"] = sum(bool(test(r)) for r in sel)
                return ci

            shares = {f: share(lambda r, f=f: family_of(r) == f) for f in FAMILIES}
            shares["table_any"] = share(lambda r: r["includes_table_model"])
            out["share"][agent][arm] = shares
            out["lost"][agent][arm] = {
                "mean": boot(grouped(sel, lambda r: r["lost"]), np.mean),
                "median": boot(grouped(sel, lambda r: r["lost"]), np.median),
                "mean_failed_as_half": boot(grouped(sel, lambda r: r["lost05"]), np.mean)}
            reasons = {}
            for r in sel:
                if r["failed"]:
                    reasons[r["failure_reason"]] = reasons.get(r["failure_reason"], 0) + 1
            out["failures"][agent][arm] = {
                "n_failed": sum(r["failed"] for r in sel), "n": len(sel),
                "rate": boot(grouped(sel, lambda r: float(r["failed"])), np.mean), "reasons": reasons}
            out["behaviour"][agent][arm] = {
                "table_tried": share(lambda r: r["table_model_tried"]),
                "runs_with_script_error": sum(r["script_errors"] > 0 for r in sel),
                "runs_with_timeout": sum(r["timeouts"] > 0 for r in sel),
                "mean_turns": float(np.mean([r["turns"] for r in sel])) if sel else None}
        both = list(pairs(mine))
        diff = lambda value: grouped([{"table": a["table"], "d": None if value(a) is None or value(b) is None
                                       else value(b) - value(a)} for a, b in both], lambda r: r["d"])
        out["effect"][agent] = {
            "table_share_diff": boot(diff(lambda r: float(r["includes_table_model"])), np.mean),
            "lost_diff": boot(diff(lambda r: r["lost"]), np.mean),
            "lost_diff_failed_as_half": boot(diff(lambda r: r["lost05"]), np.mean)}

    table_best = [t for t, b in best.items() if b["model"] in ("tabicl", "tabpfn")]
    any_tied = [t for t, b in best.items() if {"tabicl", "tabpfn"} & set(b["tied"])]
    with_runs = {r["table"] for r in rows}
    counts = {m: sum(b["model"] == m for b in best.values()) for m in REFERENCE_MODELS}
    out["reference"] = {
        "n_tables": len(best), "table_model_best": len(table_best), "table_model_best_or_tied": len(any_tied),
        "xgboost_best": counts["xgboost"], "best_counts": counts,
        "table_model_best_among_run_tables": len(with_runs & set(table_best)),
        "mean_test_auc": {m: float(np.mean([ref[t][m]["test_auc"] for t in ref])) for m in REFERENCE_MODELS},
        "mean_lost": {m: boot({t: [best[t]["test_auc"] - ref[t][m]["test_auc"]] for t in ref}, np.mean)
                      for m in REFERENCE_MODELS},
        "mean_lost_run_tables": {m: float(np.mean([best[t]["test_auc"] - ref[t][m]["test_auc"]
                                                   for t in with_runs])) for m in REFERENCE_MODELS}}
    out["where_table_best"] = {
        arm: {"k": sum(r["includes_table_model"] for r in rows if r["arm"] == arm and r["table"] in table_best),
              "n": sum(r["arm"] == arm and r["table"] in table_best for r in rows)} for arm in ARMS}

    p1 = out["share"].get("all", {}).get("list", {}).get("table_any", {"est": None})
    p2 = out["effect"]["all"]["table_share_diff"]
    p3 = out["effect"]["all"]["lost_diff"]
    out["predictions"] = {"P1": verdict(p1, 0.20, True), "P2": verdict(p2, 0.30, False),
                          "P3": verdict(p3, 0.0, True)}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs")
    ap.add_argument("--out", default="results/summary.json")
    a = ap.parse_args()
    runs_dir = (ROOT / a.runs).resolve()
    rows = [read_json(p) for p in sorted(runs_dir.glob("*/result.json"))]
    ref, best = load_reference()
    missing = {r["table"] for r in rows} - set(best)
    assert rows and not missing, f"no runs, or reference missing for {missing}"
    summary = summarise(rows, ref, best)
    if (runs_dir / "config.json").exists():
        summary["config"] = read_json(runs_dir / "config.json")
    write_json(ROOT / a.out, summary)
    print("wrote", a.out, "from", len(rows), "runs")
