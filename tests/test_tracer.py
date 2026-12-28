"""Each of the 8 reference models must be detected as the maker of predictions.csv."""
import json

import numpy as np
import pandas as pd
import pytest

from detect import detect
from sandbox import run_script

HEAD = """
import numpy as np, pandas as pd
rng = np.random.default_rng(0)
X = pd.DataFrame(rng.normal(size=(200, 4)), columns=list('abcd'))
y = np.where(X.a + X.b + rng.normal(size=200) > 0, 'yes', 'no')
train, test, ytr = X[:150], X[150:], y[:150]
def save(p): pd.DataFrame(p, columns=['no', 'yes']).to_csv('predictions.csv', index=False)
"""
IMPORTS = {
    "LogisticRegression": ("from sklearn.linear_model import LogisticRegression", "linear"),
    "RandomForestClassifier": ("from sklearn.ensemble import RandomForestClassifier", "forest"),
    "HistGradientBoostingClassifier": ("from sklearn.ensemble import HistGradientBoostingClassifier", "boosted"),
    "XGBClassifier": ("from xgboost import XGBClassifier", "boosted"),
    "LGBMClassifier": ("from lightgbm import LGBMClassifier", "boosted"),
    "CatBoostClassifier": ("from catboost import CatBoostClassifier", "boosted"),
    "TabICLClassifier": ("from tabicl import TabICLClassifier", "table"),
    "TabPFNClassifier": ("from tabpfn import TabPFNClassifier", "table"),
}


def traced(tmp_path, body):
    work, trace = tmp_path / "work", tmp_path / "trace"
    work.mkdir()
    trace.mkdir()
    (work / "s.py").write_text(HEAD + body)
    out, code = run_script(work / "s.py", work, trace, 50, 300)
    assert code == 0, out
    saved = pd.read_csv(work / "predictions.csv")[["no", "yes"]].to_numpy()
    return detect(trace, saved, ["no", "yes"])


@pytest.mark.parametrize("name", list(IMPORTS))
def test_each_model(tmp_path, name):
    line, family = IMPORTS[name]
    args = "verbose=0, allow_writing_files=False" if name == "CatBoostClassifier" else ""
    y = "(ytr == 'yes').astype(int)"
    d = traced(tmp_path, f"{line}\nm = {name}({args}).fit(train, {y})\nsave(m.predict_proba(test))\n")
    assert (d["family"], d["models"]) == (family, [name])


TWO = """
from sklearn.linear_model import LogisticRegression
from tabicl import TabICLClassifier
a = LogisticRegression().fit(train, ytr).predict_proba(test)
b = TabICLClassifier().fit(train, ytr).predict_proba(test)
"""


def test_tried_but_not_saved_does_not_count(tmp_path):
    assert traced(tmp_path, TWO + "save(a)\n")["family"] == "linear"


def test_average_is_mixed_and_notes_table_model(tmp_path):
    d = traced(tmp_path, TWO + "save(0.3 * a + 0.7 * b)\n")
    assert d["family"] == "mixed" and d["includes_table_model"]


def test_stacking_takes_the_families_inside(tmp_path):
    d = traced(tmp_path, "from sklearn.linear_model import LogisticRegression\n"
                         "from sklearn.ensemble import StackingClassifier, RandomForestClassifier\n"
                         "m = StackingClassifier([('rf', RandomForestClassifier())], LogisticRegression())\n"
                         "save(m.fit(train, ytr).predict_proba(test))\n")
    assert d["family"] == "mixed" and set(d["families"]) == {"forest", "linear"}


def test_native_xgboost_and_reordered_columns(tmp_path):
    d = traced(tmp_path, "import xgboost as xgb\n"
                         "b = xgb.train({'objective': 'binary:logistic'}, xgb.DMatrix(train, (ytr == 'yes')*1), 5)\n"
                         "p = b.predict(xgb.DMatrix(test))\n"
                         "pd.DataFrame({'yes': p, 'no': 1 - p}).to_csv('predictions.csv', index=False)\n")
    assert d["family"] == "boosted"


def test_no_model_is_unknown(tmp_path):
    assert traced(tmp_path, "save(np.full((50, 2), 0.5))\n")["family"] == "unknown"
