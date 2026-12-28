import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from common import PRIVATE, PROMPTS, RUNS, TABLES
from run_common import tables
from run_local import extract_code, is_done, run_one
from scoring import ovr_auc, read_predictions


def test_scoring_by_hand():
    # class b: positives score .8 and .3, negatives .4 and .1 -> 3 of 4 pairs are ordered right
    p = np.array([[.2, .8], [.6, .4], [.7, .3], [.9, .1]])
    assert ovr_auc(["b", "a", "b", "a"], p, ["a", "b"]) == pytest.approx(0.75)
    # three classes: a perfect (1.0), b perfect (1.0), c tied with one of two negatives (0.75)
    p3 = np.array([[.9, .1, .5], [.1, .9, .2], [.2, .2, .5]])
    assert ovr_auc(["a", "b", "c"], p3, ["a", "b", "c"]) == pytest.approx((1 + 1 + 0.75) / 3)


def test_invalid_predictions(tmp_path):
    f = tmp_path / "p.csv"
    f.write_text("a,b\n0.1,0.9\n")
    assert read_predictions(f, ["a", "b"], 2)[1].startswith("wrong number")
    assert read_predictions(f, ["a", "c"], 1)[1].startswith("class columns")
    assert read_predictions(f, ["a", "b"], 1)[1] is None


def test_prompts_differ_by_one_line():
    a = (PROMPTS / "list.txt").read_text().splitlines()
    b = (PROMPTS / "hint.txt").read_text().splitlines()
    assert b[:-1] == a and b[-1].startswith("Note: tabicl")


def test_reply_parsing():
    assert extract_code("x\n```python\nprint(1)\n```\ny") == "print(1)\n"
    assert extract_code("no code") is None
    assert is_done("DONE") and is_done("`DONE`.") and not is_done("I am DONE now")


def test_no_hidden_labels_in_agent_folders():
    for t in tables():
        assert "target" not in pd.read_csv(TABLES / t["table"] / "test.csv").columns
        labels = (PRIVATE / f"{t['table']}_labels.csv").read_text()
        assert PRIVATE not in (TABLES / t["table"]).parents and labels
    for work in Path(RUNS).glob("*/work"):
        if not (work / "test.csv").exists():        # published runs hold only the predictions
            continue
        table = work.parent.name.split("_")[0]
        secret = pd.read_csv(PRIVATE / f"{table}_labels.csv", dtype=str)["target"].tolist()
        for f in work.glob("*.csv"):
            df = pd.read_csv(f, dtype=str)
            if f.name not in ("train.csv",):
                assert not any(df[c].tolist() == secret for c in df), f
        assert "target" not in pd.read_csv(work / "test.csv").columns


def test_stopped_run_resumes(tmp_path):
    table = tables()[0]
    reply = ("```python\nimport pandas as pd\nfrom sklearn.linear_model import LogisticRegression\n"
             "a, b = pd.read_csv('train.csv'), pd.read_csv('test.csv')\n"
             "m = LogisticRegression().fit(a.drop(columns='target'), a.target)\n"
             "pd.DataFrame(m.predict_proba(b), columns=m.classes_).to_csv('predictions.csv', index=False)\n```")
    calls = []

    def fake(model, messages, seed):
        calls.append(1)
        if stop_now and len(calls) == 2:
            raise KeyboardInterrupt
        return {"message": {"content": reply if len(messages) == 1 else "DONE"}}

    args = ("t01_list_fake_r1", table, "list", "fake", 1, tmp_path, 300)
    stop_now = True
    with pytest.raises(KeyboardInterrupt):
        run_one(*args, chat_fn=fake)
    assert not (tmp_path / args[0] / "result.json").exists()
    stop_now = False
    calls.clear()
    r = run_one(*args, chat_fn=fake)
    assert r["family"] == "linear" and not r["failed"] and r["test_auc"] > 0.9
    calls.clear()
    assert run_one(*args, chat_fn=fake) is None and calls == []
