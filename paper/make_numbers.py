"""Every number in the paper comes from here. Nothing in main.tex is typed by hand.

    python paper/make_numbers.py [path to the project folder]

Reads results/summary.json (made by src/analyse.py) and the raw runs. Recalculates the main numbers
without any code from src/ and stops if they differ. Writes numbers.tex, table_main.tex,
table_reaction.tex, table_tables.tex and numbers.json.
"""
import ast
import collections
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parent
S = json.loads((ROOT / "results/summary.json").read_text())
INFO = json.loads((ROOT / "data/tables.json").read_text())
QWEN, GEMMA = "qwen3.5:9b", "gemma4:12b-it-qat"
PLAIN, EXTRA = "list", "hint"
MODELS = ["logistic_regression", "random_forest", "hist_gradient_boosting", "xgboost", "lightgbm", "catboost",
          "tabicl", "tabpfn"]
TABLE_MODELS = ("tabicl", "tabpfn")



def no_comments(code):
    return re.sub(r"#.*", "", code)


def reaction(talk, folder, cls):
    """Did the run use this model? Was a made-up setting refused? Did the next script still use the model?"""
    code = {e["turn"]: no_comments((folder / f"turn_{e['turn']}.py").read_text())
            for e in talk if (folder / f"turn_{e['turn']}.py").exists()}
    out = {"used": any(cls + "(" in c for c in code.values()), "made_up": None, "kept": None, "had_file": None}
    for e in talk:
        m = re.search(cls + r"\.(?:__init__|fit)\(\) got an unexpected keyword argument '(\w+)'", e.get("output") or "")
        if m:                                        # only the first such error of a run counts
            out["made_up"] = m.group(1)
            out["had_file"] = any(q["turn"] < e["turn"] and q.get("exit_code") == 0
                                  and "predictions.csv" in code.get(q["turn"], "") for q in talk)
            if e["turn"] + 1 in code:
                out["kept"] = cls + "(" in code[e["turn"] + 1]
            break
    return out


def models_in_last_saving_script(talk, folder):
    """Check of the trace: which models does the last script that saves predictions.csv build?"""
    last = None
    for e in talk:
        f = folder / f"turn_{e['turn']}.py"
        code = f.read_text() if f.exists() else ""
        if "to_csv" in no_comments(code) and "predictions.csv" in code:
            last = (code, e.get("exit_code"))
    if last is None or last[1] != 0:                 # unclear whether this script really wrote the file
        return None
    built = set()
    for node in ast.walk(ast.parse(last[0])):
        if isinstance(node, ast.Call):
            name = getattr(node.func, "id", getattr(node.func, "attr", ""))
            if re.search(r"(Classifier|Regressor|LogisticRegression|SVC|NB|DiscriminantAnalysis)$", name):
                built.add(name)
    return built


# ---------- read the raw files ----------
runs = []
for folder in sorted((ROOT / "results/runs").iterdir()):
    if not (folder / "result.json").exists():
        continue
    r = json.loads((folder / "result.json").read_text())
    talk = json.loads((folder / "transcript.json").read_text())
    scripts = [no_comments(p.read_text()) for p in sorted((folder / "scripts").glob("turn_*.py"))]
    code = "\n".join(scripts)
    r["wrote_table_code"] = bool(re.search(r"^\s*(from|import)\s+(tabicl|tabpfn)|Tab(ICL|PFN)Classifier\(", code, re.M))
    r["mentions"] = any(re.search(r"tabicl|tabpfn", e["reply"], re.I) for e in talk)
    r["invented"] = [m.group(1) for e in talk for m in
                     re.finditer(r"TabPFNClassifier\.__init__\(\) got an unexpected keyword argument '(\w+)'",
                                 e.get("output") or "")]
    names = re.findall(r"(CatBoost|XGB|LGBM|TabPFN|TabICL|RandomForest|HistGradientBoosting|GradientBoosting|"
                       r"LogisticRegression)\w*\(", scripts[0]) if scripts else []
    r["first_model"] = names[0] if names else None
    r["last_script"] = models_in_last_saving_script(talk, folder / "scripts")
    r["used_ticl"] = any("TabICLClassifier(" in c for c in scripts)
    assert "TabICLClassifier.__init__() got an unexpected" not in json.dumps(talk)     # said so in the text
    r["reaction"] = {name: reaction(talk, folder / "scripts", cls)
                     for name, cls in (("catboost", "CatBoostClassifier"), ("tabpfn", "TabPFNClassifier"))}
    runs.append(r)
ref = collections.defaultdict(dict)
for f in (ROOT / "results/reference").glob("*.json"):
    x = json.loads(f.read_text())
    ref[x["table"]][x["model"]] = x
tables = sorted(ref)


def best_of(t, models):
    return max(models, key=lambda m: (ref[t][m]["cv_auc"], -models.index(m)))


best = {t: best_of(t, MODELS) for t in tables}
ok = [r for r in runs if not r["failed"]]
for r in ok:
    r["lost"] = ref[r["table"]][best[r["table"]]]["test_auc"] - r["test_auc"]
# Runs in which the agent swapped the two class columns: AUC far below 0.5 with two classes.
swapped = [r for r in ok if r["test_auc"] < 0.15]
clean = [r for r in ok if r not in swapped]


def boot(pairs, stat=np.mean, draws=2000):
    """pairs: (table, value). 95% percentile bootstrap that draws whole tables."""
    groups = collections.defaultdict(list)
    for t, v in pairs:
        groups[t].append(float(v))
    g = [np.array(groups[t]) for t in sorted(groups)]
    rng = np.random.default_rng(0)
    d = [stat(np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))])) for _ in range(draws)]
    lo, hi = np.percentile(d, [2.5, 97.5])
    return dict(est=float(stat(np.concatenate(g))), lo=float(lo), hi=float(hi), n=len(pairs))


def arm(rows, a):
    return [r for r in rows if r["arm"] == a]


def lost(rows, stat=np.mean):
    return boot([(r["table"], r["lost"]) for r in rows], stat)


def default_minus_agent(rows, model):
    return boot([(r["table"], ref[r["table"]][model]["test_auc"] - r["test_auc"]) for r in rows])


def default_wins(rows, model):
    return float(np.mean([ref[r["table"]][model]["test_auc"] > r["test_auc"] for r in rows]))


# ---------- second calculation of the main numbers; stop if it disagrees with summary.json ----------
def same(mine, theirs, what):
    for k in ("est", "lo", "hi"):
        assert abs(mine[k] - theirs[k]) < 1e-9, (what, k, mine[k], theirs[k])


for agent in (QWEN, GEMMA, "all"):
    rows = [r for r in runs if agent in ("all", r["agent"])]
    for a in (PLAIN, EXTRA):
        same(boot([(r["table"], r["includes_table_model"]) for r in arm(rows, a)]), S["share"][agent][a]["table_any"],
             f"share {agent} {a}")
        good = [r for r in arm(rows, a) if not r["failed"]]
        same(lost(good), S["lost"][agent][a]["mean"], f"lost {agent} {a}")
        same(lost(good, np.median), S["lost"][agent][a]["median"], f"median {agent} {a}")
        assert sum(r["failed"] for r in arm(rows, a)) == S["failures"][agent][a]["n_failed"]
index = {(r["table"], r["agent"], r["round"], r["arm"]): r for r in runs}
pairs = [(r, index[k[:3] + (EXTRA,)]) for k, r in sorted(index.items()) if k[3] == PLAIN and k[:3] + (EXTRA,) in index]
same(boot([(a["table"], b["includes_table_model"] - a["includes_table_model"]) for a, b in pairs]),
     S["effect"]["all"]["table_share_diff"], "effect on share")
good_pairs = [(a, b) for a, b in pairs if not a["failed"] and not b["failed"]]
same(boot([(a["table"], b["lost"] - a["lost"]) for a, b in good_pairs]), S["effect"]["all"]["lost_diff"], "effect on lost")
for m in MODELS:
    same(boot([(t, ref[t][best[t]]["test_auc"] - ref[t][m]["test_auc"]) for t in tables]),
         S["reference"]["mean_lost"][m], f"reference {m}")
assert collections.Counter(best.values()) == {m: n for m, n in S["reference"]["best_counts"].items() if n}
assert (len(runs), sum(r["failed"] for r in runs)) == (S["n_runs"], S["n_failed"])
print("second calculation agrees with summary.json")

# ---------- numbers that only the paper needs ----------
used = [r for r in ok if r["includes_table_model"]]
same_tables = {r["table"] for r in used}
others = [r for r in ok if not r["includes_table_model"] and r["table"] in same_tables]
others_clean = [r for r in others if r not in swapped]


def per_table(rows):
    return float(np.mean([np.mean([r["lost"] for r in rows if r["table"] == t]) for t in sorted(same_tables)]))


def has(r, name):
    return name in (r.get("final_models") or [])


def group(r):
    if r["failed"]:
        return "failed"
    if r["includes_table_model"]:
        return "table"
    m = set(r.get("final_models") or [])
    if m == {"CatBoostClassifier"}:
        return "catboost"
    if m == {"XGBClassifier"}:
        return "xgboost"
    if m and r["families"] == ["boosted"]:
        return "boosted"
    return "other"


def reactions(name, rows):
    used_it = [r for r in rows if r["reaction"][name]["used"]]
    wrong = [r for r in used_it if r["reaction"][name]["made_up"]]
    after = [r for r in wrong if r["reaction"][name]["kept"] is not None]
    kept = boot([(r["table"], r["reaction"][name]["kept"]) for r in after]) if after else None
    split = {str(f): [sum(r["reaction"][name]["kept"] for r in after if r["reaction"][name]["had_file"] is f),
                      sum(r["reaction"][name]["had_file"] is f for r in after)] for f in (False, True)}
    return dict(used=len(used_it), made_up=len(wrong), after=len(after), by_file=split,
                kept=sum(r["reaction"][name]["kept"] for r in after), share=kept)


def replaced_by_trees(r):
    """A finished file from a table model, later overwritten by the output of another model."""
    last, saved = None, []
    for line in (ROOT / "results/runs" / r["run_id"] / "trace/trace.jsonl").read_text().splitlines():
        e = json.loads(line)
        last = e["class"] if e.get("output") else last
        if e.get("save") and last:
            saved.append(last)
    first = next((i for i, c in enumerate(saved) if c in ("TabPFNClassifier", "TabICLClassifier")), None)
    return first is not None and r["families"] == ["boosted"] and saved[-1] not in ("TabPFNClassifier", "TabICLClassifier")


one_model = [r for r in ok if r["last_script"] and len(r["last_script"]) == 1]
agree = [r for r in one_model if set(r.get("final_models") or []) == r["last_script"]]
no_match = [r for r in one_model if not r.get("final_models")]
older_file = [r for r in one_model if r.get("final_models") and r not in agree]
example = next(r for r in runs if r["run_id"] == "t18_hint_gemma4-12b-it-qat_r2")
tried = [r for r in runs if r["wrote_table_code"]]
invented = [r for r in runs if r["invented"]]
X = {
    "groups": {a: dict(collections.Counter(group(r) for r in arm(runs, a))) for a in (PLAIN, EXTRA)},
    "n_plain": len(arm(runs, PLAIN)), "n_extra": len(arm(runs, EXTRA)),
    "round_three": sum(r["round"] == 3 for r in runs),
    "plain_upper": 1 - 0.025 ** (1 / len(arm(runs, PLAIN))),
    "tried": {a: len(arm(tried, a)) for a in (PLAIN, EXTRA)},
    "fitted": {a: sum(r["table_model_tried"] for r in arm(runs, a)) for a in (PLAIN, EXTRA)},
    "invented_runs": len(invented), "invented_recovered": sum(r["includes_table_model"] for r in invented),
    "invented_plain": len(arm(invented, PLAIN)),
    "invented_to_trees": sum(not r["failed"] and r["families"] == ["boosted"] for r in invented),
    "invented_no_file": sum(r["failed"] for r in invented),
    "reaction": {g: {m: reactions(m, [r for r in runs if g in ("all", r["agent"])]) for m in ("catboost", "tabpfn")}
                 for g in (QWEN, GEMMA, "all")},
    "trace_check": {"one_model": len(one_model), "same": len(agree), "no_match": [r["run_id"] for r in no_match],
                    "older_file": [r["run_id"] for r in older_file]},
    "replaced": [r["run_id"] for r in ok if replaced_by_trees(r)],
    "example": {"agent": example["test_auc"], "tabpfn": ref["t18"]["tabpfn"]["test_auc"], "final": example["final_models"],
                "train_rows": next(t["train_rows"] for t in INFO if t["table"] == "t18"),
                "name": next(t["name"] for t in INFO if t["table"] == "t18")},
    "plain_mentions": sum(r["arm"] == PLAIN and r["mentions"] for r in runs),
    "invented_names": sorted({n for r in invented for n in r["invented"]}),
    "used_lost": lost(used), "used_per_table": per_table(used), "others_per_table": per_table(others),
    "others_per_table_clean": per_table(others_clean), "used_tables": len(same_tables),
    "catboost_final": sum(has(r, "CatBoostClassifier") for r in runs),
    "xgboost_final": sum(has(r, "XGBClassifier") for r in runs),
    "catboost_first": sum(r["first_model"] == "CatBoost" for r in runs),
    "ticl_wins": default_wins(ok, "tabicl"), "ticl_wins_arm": {a: default_wins(arm(ok, a), "tabicl") for a in (PLAIN, EXTRA)},
    "ticl_wins_agent": {g: default_wins([r for r in ok if r["agent"] == g], "tabicl") for g in (QWEN, GEMMA)},
    "ticl_wins_clean": default_wins(clean, "tabicl"),
    "ticl_gap": {a: default_minus_agent(arm(ok, a), "tabicl") for a in (PLAIN, EXTRA)},
    "ticl_gap_all": default_minus_agent(ok, "tabicl"), "ticl_gap_all_clean": default_minus_agent(clean, "tabicl"),
    "cat_wins": default_wins(ok, "catboost"), "cat_gap_all": default_minus_agent(ok, "catboost"),
    "cat_gap_all_clean": default_minus_agent(clean, "catboost"),
    "xgb_wins": default_wins(ok, "xgboost"),
    "swapped": [r["run_id"] for r in swapped],
    "lost_clean": {a: lost(arm(clean, a)) for a in (PLAIN, EXTRA)},
    "lost_diff_clean": boot([(a["table"], b["lost"] - a["lost"]) for a, b in good_pairs
                             if a not in swapped and b not in swapped]),
    "ticl_best_without_tabpfn": sum(best_of(t, [m for m in MODELS if m != "tabpfn"]) == "tabicl" for t in tables),
    "table_best_on_test": sum(max(MODELS, key=lambda m: ref[t][m]["test_auc"]) in TABLE_MODELS for t in tables),
    "best_non_table_gap": boot([(t, ref[t]["tabicl"]["test_auc"]
                                 - ref[t][best_of(t, MODELS[:6])]["test_auc"]) for t in tables]),
    "crash": sum(r["script_errors"] > 0 for r in runs), "seconds": float(np.mean([r["seconds"] for r in runs])),
    "hours": sum(r["seconds"] for r in runs) / 3600, "turns": float(np.mean([r["turns"] for r in runs])),
    "reasons": dict(collections.Counter(r["failure_reason"] for r in runs if r["failed"])),
    "failed_qwen": sum(r["failed"] for r in runs if r["agent"] == QWEN),
    "rows": [min(t["rows"] for t in INFO), float(np.median([t["rows"] for t in INFO])), max(t["rows"] for t in INFO)],
    "columns": [min(t["columns"] for t in INFO), max(t["columns"] for t in INFO)],
    "classes": [min(t["classes"] for t in INFO), max(t["classes"] for t in INFO)],
}
(HERE / "numbers.json").write_text(json.dumps(X, indent=1))


# ---------- LaTeX ----------
def d3(v):                       # three decimals, real minus sign
    return ("$-$" if round(v, 3) < 0 else "") + f"{abs(v):.3f}"


def pct(v):
    return f"{100 * v:.0f}\\%"


def one(v):
    return ("$-$" if round(v, 1) < 0 else "") + f"{abs(v):.1f}"


def ci(c, f=d3):
    return f"{f(c['lo'])} to {f(c['hi'])}"


R, sh, lo_, ef = S["reference"], S["share"], S["lost"], S["effect"]["all"]
extra_ci = sh["all"][EXTRA]["table_any"]
macros = {
    "nTables": S["n_tables_with_runs"], "nRuns": S["n_runs"], "nPlain": X["n_plain"], "nExtra": X["n_extra"],
    "nRoundThree": X["round_three"], "nFailed": S["n_failed"], "pctFailed": pct(S["n_failed"] / S["n_runs"]),
    "nOk": len(ok), "nFailedQwen": X["failed_qwen"], "nNoFile": X["reasons"]["no predictions.csv"],
    "nBadColumns": S["n_failed"] - X["reasons"]["no predictions.csv"],
    "nCrash": X["crash"], "pctCrash": pct(X["crash"] / S["n_runs"]), "hoursTotal": f"{X['hours']:.1f}",
    "rowsMin": X["rows"][0], "rowsMedian": f"{X['rows'][1]:.0f}", "rowsMax": f"{X['rows'][2]:,}".replace(",", "{,}"),
    "colsMin": X["columns"][0], "colsMax": X["columns"][1], "classMin": X["classes"][0], "classMax": X["classes"][1],
    "tableBest": R["table_model_best"], "ticlBest": R["best_counts"]["tabicl"], "tpfnBest": R["best_counts"]["tabpfn"],
    "xgbBest": R["best_counts"]["xgboost"], "tableBestTest": X["table_best_on_test"], "ticlBestAlone": X["ticl_best_without_tabpfn"],
    "plainK": sh["all"][PLAIN]["table_any"]["k"], "plainUpper": f"{100 * X['plain_upper']:.1f}\\%",
    "extraK": extra_ci["k"], "extraPct": pct(extra_ci["est"]),
    "extraCI": f"{100 * extra_ci['lo']:.0f} to {100 * extra_ci['hi']:.0f}\\%",
    "qwenPct": pct(sh[QWEN][EXTRA]["table_any"]["est"]), "gemmaPct": pct(sh[GEMMA][EXTRA]["table_any"]["est"]),
    "diffPts": one(100 * ef["table_share_diff"]["est"]),
    "diffPtsCI": f"{one(100 * ef['table_share_diff']['lo'])} to {one(100 * ef['table_share_diff']['hi'])}",
    "lostPlain": d3(lo_["all"][PLAIN]["mean"]["est"]), "lostExtra": d3(lo_["all"][EXTRA]["mean"]["est"]),
    "medianPlain": d3(lo_["all"][PLAIN]["median"]["est"]), "medianExtra": d3(lo_["all"][EXTRA]["median"]["est"]),
    "lostDiff": d3(ef["lost_diff"]["est"]), "lostDiffCI": ci(ef["lost_diff"]),
    "lostDiffHalf": d3(ef["lost_diff_failed_as_half"]["est"]), "lostDiffHalfCI": ci(ef["lost_diff_failed_as_half"]),
    "nSwapped": {3: "three"}[len(swapped)], "lostPlainClean": d3(X["lost_clean"][PLAIN]["est"]),
    "lostExtraClean": d3(X["lost_clean"][EXTRA]["est"]),
    "nTried": X["tried"][EXTRA], "nTriedPlain": X["tried"][PLAIN], "nFitted": X["fitted"][EXTRA],
    "nInvented": X["invented_runs"], "nRecovered": {4: "four"}[X["invented_recovered"]],
    "nToTrees": {11: "Eleven"}[X["invented_to_trees"]], "nInventedNoFile": {1: "one"}[X["invented_no_file"]],
    "nPlainMentions": {2: "two"}[X["plain_mentions"]],
    "lostDiffClean": d3(X["lost_diff_clean"]["est"]), "lostDiffCleanCI": ci(X["lost_diff_clean"]),
    "lostUsed": d3(X["used_per_table"]), "lostNotUsed": d3(X["others_per_table"]),
    "lostNotUsedClean": d3(X["others_per_table_clean"]), "nUsedTables": X["used_tables"],
    "catK": X["catboost_final"], "catPct": pct(X["catboost_final"] / S["n_runs"]),
    "xgbK": X["xgboost_final"], "xgbPct": pct(X["xgboost_final"] / S["n_runs"]),
    "catFirstK": X["catboost_first"], "catFirstPct": pct(X["catboost_first"] / S["n_runs"]),
    "ticlWins": pct(X["ticl_wins"]), "ticlGap": d3(X["ticl_gap_all"]["est"]), "ticlGapCI": ci(X["ticl_gap_all"]),
    "ticlGapClean": d3(X["ticl_gap_all_clean"]["est"]),
    "catWins": pct(X["cat_wins"]), "xgbWins": pct(X["xgb_wins"]),
    "catLost": d3(R["mean_lost"]["catboost"]["est"]), "ticlLost": d3(R["mean_lost"]["tabicl"]["est"]),
}
for short, key in (("cat", "catboost"), ("pfn", "tabpfn")):
    q = X["reaction"]["all"][key]
    macros.update({f"{short}Used": q["used"], f"{short}MadeUp": q["made_up"], f"{short}MadeUpPct": pct(q["made_up"] / q["used"]),
                   f"{short}After": q["after"], f"{short}Kept": q["kept"], f"{short}KeptPct": pct(q["share"]["est"]),
                   f"{short}KeptCI": f"{100 * q['share']['lo']:.0f} to {100 * q['share']['hi']:.0f}\\%"})
for short, key in (("cat", "catboost"), ("pfn", "tabpfn")):
    q = X["reaction"]["all"][key]["by_file"]
    macros.update({f"{short}NoFile": f"{q['False'][0]} of {q['False'][1]}", f"{short}WithFile": f"{q['True'][0]} of {q['True'][1]}"})
assert (len(no_match), [r["run_id"] for r in older_file]) == (2, ["t12_hint_qwen3.5-9b_r1"])   # said so in the text
macros.update({
    "nOneModel": len(one_model), "nOneModelSame": len(agree),
    "nReplaced": {3: "three"}[len(X["replaced"])],
    "ticlOverOld": d3(X["best_non_table_gap"]["est"]), "ticlOverOldCI": ci(X["best_non_table_gap"]),
    "exampleAgent": d3(X["example"]["agent"]), "exampleTabpfn": d3(X["example"]["tabpfn"]), "exampleRows": X["example"]["train_rows"],
    "pctTried": pct(X["tried"][EXTRA] / X["n_extra"]),
    "ticlUsed": sum(r["used_ticl"] for r in runs),
})
lines = ["% Made by make_numbers.py from results/summary.json and results/runs. Do not edit."]
for k, v in macros.items():
    assert k.isalpha()
    lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
(HERE / "numbers.tex").write_text("\n".join(lines) + "\n")

rows = ["% Made by make_numbers.py. Do not edit."]
for agent, name in ((QWEN, "Qwen3.5 9B"), (GEMMA, "Gemma 4 12B"), ("all", "Both")):
    for a, label in ((PLAIN, "plain"), (EXTRA, "extra line")):
        s, l, f = sh[agent][a]["table_any"], lo_[agent][a]["mean"], S["failures"][agent][a]
        rows.append(f"{name if a == PLAIN else ''} & {label} & {f['n']} & {f['n_failed']} & {s['k']} ({pct(s['est'])}) & "
                    f"{d3(l['est'])} ({ci(l)}) & {d3(lo_[agent][a]['median']['est'])} \\\\")
    if agent != "all":
        rows.append("\\addlinespace[2pt]" if agent == QWEN else "\\midrule")
(HERE / "table_main.tex").write_text("\n".join(rows) + "\n")
# appendix: one row per table
NAMES = {"logistic_regression": "Logistic reg.", "random_forest": "Random forest", "hist_gradient_boosting": "Hist. boosting",
         "xgboost": "XGBoost", "lightgbm": "LightGBM", "catboost": "CatBoost", "tabicl": "TabICL", "tabpfn": "TabPFN"}
rows = ["% Made by make_numbers.py. Do not edit."]
for t in sorted(INFO, key=lambda t: t["name"].lower()):
    k = t["table"]
    mean = {a: np.mean([r["test_auc"] for r in arm(ok, a) if r["table"] == k]) for a in (PLAIN, EXTRA)}
    star = {a: "*" if any(r["table"] == k and r["arm"] == a for r in swapped) else "" for a in (PLAIN, EXTRA)}
    used_here = sum(r["includes_table_model"] for r in arm(runs, EXTRA) if r["table"] == k)
    n_here = sum(r["table"] == k for r in arm(runs, EXTRA))
    short = {"blood-transfusion-service-center": "blood-transfusion", "climate-model-simulation-crashes": "climate-model-crashes"}
    rows.append(" & ".join([short.get(t["name"], t["name"]).replace("_", "\\_"), str(t["openml_id"]), f"{t['rows']:,}".replace(",", "{,}"),
                            str(t["columns"]), str(t["classes"]), NAMES[best[k]], f"{ref[k][best[k]]['test_auc']:.3f}",
                            f"{ref[k]['catboost']['test_auc']:.3f}", f"{ref[k]['tabicl']['test_auc']:.3f}",
                            f"{mean[PLAIN]:.3f}{star[PLAIN]}", f"{mean[EXTRA]:.3f}{star[EXTRA]}",
                            f"{used_here} of {n_here}"]) + " \\\\")
(HERE / "table_tables.tex").write_text("\n".join(rows) + "\n")

rows = ["% Made by make_numbers.py. Do not edit."]
for agent, name in ((QWEN, "Qwen3.5 9B"), (GEMMA, "Gemma 4 12B"), ("all", "Both")):
    q = X["reaction"][agent]
    cells = [f"{q[m]['kept']} of {q[m]['after']} ({pct(q[m]['kept'] / q[m]['after'])})" for m in ("catboost", "tabpfn")]
    rows.append(("\\midrule\n" if agent == "all" else "") + f"{name} & {cells[0]} & {cells[1]} \\\\")
(HERE / "table_reaction.tex").write_text("\n".join(rows) + "\n")
print(f"wrote numbers.tex, numbers.json and three tables from {len(runs)} runs")
