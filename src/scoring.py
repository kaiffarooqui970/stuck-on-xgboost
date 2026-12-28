"""One scoring rule for everything: average one-vs-rest ROC AUC over all classes.

With two classes and probabilities that sum to 1 this equals the normal ROC AUC.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def ovr_auc(labels, proba, classes):
    """labels: true class names. proba: one column per entry of `classes`, same order."""
    labels, proba = np.asarray(labels).astype(str), np.asarray(proba, dtype=float)
    return float(np.mean([roc_auc_score(labels == str(c), proba[:, k]) for k, c in enumerate(classes)]))


def clean_name(value):
    """'1.0' and ' 1' both mean class '1'; pandas turns the label 'true' into 'True'."""
    text = str(value).strip().lower()
    return text[:-2] if text.endswith(".0") and text[:-2].lstrip("-").isdigit() else text


def read_predictions(path, classes, n_rows):
    """Return (array with one column per class, None) or (None, reason why the file is invalid)."""
    try:
        df = pd.read_csv(path)
    except Exception as e:
        return None, f"cannot read predictions.csv ({type(e).__name__})"
    if len(df) != n_rows:
        return None, f"wrong number of rows ({len(df)} instead of {n_rows})"
    names = [clean_name(c) for c in df.columns]
    wanted = [clean_name(c) for c in classes]
    if any(names.count(c) != 1 for c in wanted):
        return None, "class columns missing or wrongly named"
    df.columns = names
    values = df[wanted].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        return None, "missing or non-numeric probabilities"
    return values, None
