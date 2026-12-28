"""Make the run records easy to read: results/transcripts/*.md, one page per run, and results/reference.csv.

    tar -xf results/records.tar.xz -C results
    python src/readable.py

Nothing is judged here. The texts are copied from results/runs, only the layout is new.
"""
import csv

from common import RESULTS, ROOT, RUNS, read_json

AGENTS = {"qwen3.5:9b": "Qwen3.5 9B", "gemma4:12b-it-qat": "Gemma 4 12B"}
PROMPTS = {"list": "plain", "hint": "with extra line"}
NAMES = {"XGBClassifier": "XGBoost", "LGBMClassifier": "LightGBM", "GradientBoostingClassifier": "Gradient boosting (scikit-learn)",
         "HistGradientBoostingClassifier": "Histogram boosting", "RandomForestClassifier": "Random forest",
         "LogisticRegression": "Logistic regression", "logistic_regression": "Logistic regression",
         "random_forest": "Random forest", "hist_gradient_boosting": "Histogram boosting", "xgboost": "XGBoost",
         "lightgbm": "LightGBM", "catboost": "CatBoost", "tabicl": "TabICL", "tabpfn": "TabPFN"}
OUT = RESULTS / "transcripts"


def model_name(run):
    if run["failed"]:
        return "no valid file"
    return " + ".join(NAMES.get(m, m.replace("Classifier", "")) for m in run.get("final_models") or []) or "unclear"


def closed(text):
    """A reply can stop in the middle of a code block. Close it, so the rest of the page is shown correctly."""
    return text + "\n```" if text.count("```") % 2 else text


def page(run, talk, table, best):
    score = "none" if run["failed"] else f"{run['test_auc']:.3f}"
    lines = [f"# {run['table']}, {AGENTS[run['agent']]}, {PROMPTS[run['arm']]}, round {run['round']}", "",
             "| | |", "|---|---|",
             f"| Table | {table['name']} (OpenML {table['openml_id']}), {table['train_rows']} training rows, "
             f"{table['columns']} columns, {table['classes']} classes |",
             f"| Model behind the final file, from the trace | {model_name(run)} |",
             f"| Test score (ROC AUC) | {score} |",
             f"| Best choice among the default models | {NAMES[best['model']]}, {best['test_auc']:.3f} |"]
    if run["failed"]:
        lines.append(f"| Why there is no score | {run['failure_reason']} |")
    prompt = "plain prompt" if run["arm"] == "list" else "prompt with the extra line"
    lines += ["", f"The agent got the [{prompt}](../../prompts/{run['arm']}.txt)."]
    for e in talk:
        lines += ["", f"## Turn {e['turn']}", "", closed(e["reply"].strip()) or "(empty reply)"]
        if "sent_back" in e:
            lines += ["", "**Sent back to the agent:**", "", "````text", e["sent_back"].rstrip(), "````"]
    return "\n".join(lines) + "\n"


def main():
    tables = {t["table"]: t for t in read_json(ROOT / "data" / "tables.json")}
    reference = [read_json(p) for p in sorted((RESULTS / "reference").glob("*.json"))]
    with open(RESULTS / "reference.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["table", "openml_id", "name", "model", "cv_auc", "test_auc", "seconds_fit_predict"])
        for r in reference:
            t = tables[r["table"]]
            w.writerow([r["table"], t["openml_id"], t["name"], r["model"], f"{r['cv_auc']:.6f}", f"{r['test_auc']:.6f}",
                        f"{r['seconds_fit_predict']:.2f}"])
    best = {t: max((r for r in reference if r["table"] == t), key=lambda r: r["cv_auc"]) for t in tables}

    OUT.mkdir(exist_ok=True)
    index = ["# All 267 runs", "",
             "One page per run. The model comes from the trace, not from what the agent says. "
             "The score is ROC AUC on the hidden test rows.", "",
             "The scripts on these pages were written by the tested agents. Do not run them outside a sandbox.", "",
             "| Run | Table | Agent | Prompt | Round | Model behind the final file | Score |", "|---|---|---|---|---|---|---|"]
    runs = [read_json(p) for p in sorted(RUNS.glob("*/result.json"))]
    assert len(runs) == 267
    order = {"list": 0, "hint": 1}
    for run in sorted(runs, key=lambda r: (r["table"], r["agent"], order[r["arm"]], r["round"])):
        talk = read_json(RUNS / run["run_id"] / "transcript.json")
        (OUT / f"{run['run_id']}.md").write_text(page(run, talk, tables[run["table"]], best[run["table"]]))
        name = model_name(run)
        name = f"**{name}**" if run["includes_table_model"] else name
        index.append(f"| [{run['run_id']}]({run['run_id']}.md) | {tables[run['table']]['name']} | {AGENTS[run['agent']]} | "
                     f"{PROMPTS[run['arm']]} | {run['round']} | {name} | "
                     f"{'' if run['failed'] else format(run['test_auc'], '.3f')} |")
    (OUT / "README.md").write_text("\n".join(index) + "\n")
    print("wrote", len(runs), "pages and", len(reference), "reference results")


if __name__ == "__main__":
    main()
