"""Eight reference models with default settings: 3-fold CV on the training rows, then the hidden rows.

Resumable: one JSON file per table and model in results/reference/.
"""
import sys
import time
import warnings

from common import PRIVATE, RESULTS, ROOT, TABLES, read_json, set_study_env, write_json

set_study_env()
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from tabicl import TabICLClassifier
from tabpfn import TabPFNClassifier
from xgboost import XGBClassifier

from scoring import ovr_auc


def text_columns(X):
    return [c for c in X if not pd.api.types.is_numeric_dtype(X[c])]


def as_category(train, other):
    """Text columns become pandas categories; values not seen in training become missing."""
    train, other = train.copy(), other.copy()
    for c in text_columns(train):
        train[c] = train[c].astype("category")
        other[c] = pd.Categorical(other[c], categories=train[c].cat.categories)
    return train, other


def as_text(train, other):
    train, other = train.copy(), other.copy()
    for c in text_columns(train):
        train[c], other[c] = train[c].fillna("missing").astype(str), other[c].fillna("missing").astype(str)
    return train, other


def with_encoding(model):
    """Models that need plain numbers get median/most-frequent filling, scaling and one-hot columns."""
    def build(X):
        text = text_columns(X)
        numbers = [c for c in X if c not in text]
        prep = make_column_transformer(
            (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numbers),
            (make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")), text))
        return make_pipeline(prep, model())
    return build


def same(train, other):
    return train, other


# name: (how to prepare the columns, how to build the model)
MODELS = {
    "logistic_regression": (same, with_encoding(lambda: LogisticRegression(max_iter=2000))),
    "random_forest": (same, with_encoding(lambda: RandomForestClassifier(random_state=0))),
    "hist_gradient_boosting": (as_category, lambda X: HistGradientBoostingClassifier(random_state=0)),
    "xgboost": (as_category, lambda X: XGBClassifier(enable_categorical=True, random_state=0)),
    "lightgbm": (as_category, lambda X: LGBMClassifier(verbose=-1, random_state=0)),
    "catboost": (as_text, lambda X: CatBoostClassifier(verbose=0, allow_writing_files=False, random_state=0,
                                                       cat_features=text_columns(X))),
    "tabicl": (same, lambda X: TabICLClassifier()),
    "tabpfn": (same, lambda X: TabPFNClassifier()),
}


def fit_predict(name, X, codes, X_new):
    prepare, build = MODELS[name]
    X, X_new = prepare(X, X_new)
    return build(X).fit(X, codes).predict_proba(X_new)


def run(table, name):
    train = pd.read_csv(TABLES / table["table"] / "train.csv", dtype={"target": str})
    X_test = pd.read_csv(TABLES / table["table"] / "test.csv")
    hidden = pd.read_csv(PRIVATE / f"{table['table']}_labels.csv", dtype=str)["target"]
    X, y = train.drop(columns="target"), train["target"].astype(str)
    classes = table["labels"]
    codes = y.map({c: k for k, c in enumerate(classes)}).to_numpy()
    folds = []
    for a, b in StratifiedKFold(3, shuffle=True, random_state=0).split(X, codes):
        p = fit_predict(name, X.iloc[a], codes[a], X.iloc[b])
        folds.append(ovr_auc(y.iloc[b], p, classes))
    start = time.time()
    p = fit_predict(name, X, codes, X_test)
    return {"table": table["table"], "model": name, "cv_auc": float(np.mean(folds)), "cv_folds": folds,
            "test_auc": ovr_auc(hidden, p, classes), "seconds_fit_predict": time.time() - start}


if __name__ == "__main__":
    only = sys.argv[1:] or list(MODELS)
    for table in read_json(ROOT / "data" / "tables.json"):
        for name in only:
            out = RESULTS / "reference" / f"{table['table']}_{name}.json"
            if out.exists():
                continue
            r = run(table, name)
            write_json(out, r)
            print(f"{r['table']} {name:24s} cv={r['cv_auc']:.4f} test={r['test_auc']:.4f} "
                  f"{r['seconds_fit_predict']:.1f}s", flush=True)
    print("REFERENCE DONE", only, flush=True)
