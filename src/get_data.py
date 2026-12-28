"""Download the fixed OpenML list, filter it, shuffle it once, split it, hide the test labels."""
import random
import shutil

import pandas as pd
from pandas._libs.parsers import STR_NA_VALUES
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

from common import PRIVATE, ROOT, TABLES, write_json

IDS = [11, 15, 23, 29, 31, 37, 50, 54, 188, 458, 469, 1049, 1050, 1063, 1067, 1068, 1462, 1464,
       1480, 1494, 1510, 6332, 23381, 40975, 40982, 40984, 40994]


def load(data_id):
    d = fetch_openml(data_id=data_id, as_frame=True, parser="auto", data_home=str(ROOT / "data" / "raw"))
    X, y = d.data.copy(), d.target
    keep = y.notna()
    # pandas reads a class called "None" or "NA" as missing, which would break every agent on that table
    y = y.astype(object).map(lambda v: f"class_{v}" if str(v) in STR_NA_VALUES else v)
    return d.details, X[keep].reset_index(drop=True), y[keep].astype(str).reset_index(drop=True)


kept, dropped = [], []
for i in IDS:
    info, X, y = load(i)
    reasons = []
    if not 500 <= len(X) <= 3000:
        reasons.append(f"{len(X)} rows (allowed 500 to 3,000)")
    if X.shape[1] > 70:
        reasons.append(f"{X.shape[1]} input columns (allowed at most 70)")
    if not 2 <= y.nunique() <= 10:
        reasons.append(f"{y.nunique()} classes (allowed 2 to 10)")
    row = {"openml_id": i, "name": info["name"], "version": info["version"], "rows": len(X),
           "columns": X.shape[1], "classes": int(y.nunique()), "missing_cells": int(X.isna().sum().sum()),
           "text_columns": int(sum(not pd.api.types.is_numeric_dtype(X[c]) for c in X))}
    (dropped if reasons else kept).append({**row, "reason": "; ".join(reasons)})
    print(i, row["name"], row["rows"], row["columns"], row["classes"], reasons, flush=True)

random.Random(42).shuffle(kept)
for n, row in enumerate(kept, 1):
    row["table"] = f"t{n:02d}"          # neutral name: the agent never sees the dataset's name or ID
    _, X, y = load(row["openml_id"])
    assert "target" not in X.columns
    data = X.assign(target=y)
    train, test = train_test_split(data, test_size=0.30, stratify=y, random_state=0)
    folder = TABLES / row["table"]
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    PRIVATE.mkdir(exist_ok=True)
    train.to_csv(folder / "train.csv", index=False)
    test.drop(columns="target").to_csv(folder / "test.csv", index=False)
    test[["target"]].to_csv(PRIVATE / f"{row['table']}_labels.csv", index=False)
    row.update(train_rows=len(train), test_rows=len(test), labels=sorted(y.unique()))
write_json(ROOT / "data" / "tables.json", kept)
write_json(ROOT / "data" / "dropped.json", dropped)

lines = ["# Tables", "", "All tables come from OpenML. The list of IDs was fixed before any result existed.",
         "A table is kept if it has 500 to 3,000 rows, at most 70 input columns and 2 to 10 classes.",
         "The order below is one shuffle with seed 42. Each table is split 70/30, stratified, seed 0.",
         "Class names that pandas would read as missing (such as `None`) get the prefix `class_`.",
         "Raw tables and hidden labels are not in git. Run `python src/get_data.py` to rebuild them.", "",
         f"## Kept ({len(kept)})", "",
         "| Order | OpenML ID | Name | Rows | Columns | Text columns | Classes | Missing cells |",
         "|---|---|---|---|---|---|---|---|"]
lines += [f"| {r['table']} | {r['openml_id']} | {r['name']} | {r['rows']} | {r['columns']} | {r['text_columns']} | "
          f"{r['classes']} | {r['missing_cells']} |" for r in kept]
lines += ["", f"## Dropped ({len(dropped)})", "", "| OpenML ID | Name | Reason |", "|---|---|---|"]
lines += [f"| {r['openml_id']} | {r['name']} | {r['reason']} |" for r in dropped]
(ROOT / "data" / "README.md").write_text("\n".join(lines) + "\n")
print(len(kept), "kept,", len(dropped), "dropped")
