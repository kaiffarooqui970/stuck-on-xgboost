"""Log every fit / predict call of known model classes. Loaded through PYTHONPATH.

Writes to $TRACE_DIR: trace.jsonl (one line per event) and one .npy per prediction on
exactly $TRACE_N_TEST rows. It must never change or break the traced script.
"""
import builtins
import io
import json
import os
import sys
import time
import uuid

_DIR = os.environ.get("TRACE_DIR")

# module -> {class name: family}
_TARGETS = {
    "tabicl._sklearn.classifier": {"TabICLClassifier": "table"},
    "tabicl._sklearn.regressor": {"TabICLRegressor": "table"},
    "tabpfn.classifier": {"TabPFNClassifier": "table"},
    "tabpfn.regressor": {"TabPFNRegressor": "table"},
    "xgboost.sklearn": {"XGBClassifier": "boosted", "XGBRegressor": "boosted", "XGBRanker": "boosted",
                        "XGBRFClassifier": "forest", "XGBRFRegressor": "forest"},
    "xgboost.core": {"Booster": "boosted"},
    "lightgbm.sklearn": {"LGBMClassifier": "boosted", "LGBMRegressor": "boosted"},
    "lightgbm.basic": {"Booster": "boosted"},
    "catboost.core": {"CatBoostClassifier": "boosted", "CatBoostRegressor": "boosted", "CatBoost": "boosted"},
    "sklearn.ensemble._gb": {"GradientBoostingClassifier": "boosted", "GradientBoostingRegressor": "boosted"},
    "sklearn.ensemble._hist_gradient_boosting.gradient_boosting": {
        "HistGradientBoostingClassifier": "boosted", "HistGradientBoostingRegressor": "boosted"},
    "sklearn.ensemble._forest": {"RandomForestClassifier": "forest", "ExtraTreesClassifier": "forest",
                                 "RandomForestRegressor": "forest", "ExtraTreesRegressor": "forest"},
    "sklearn.linear_model._logistic": {"LogisticRegression": "linear", "LogisticRegressionCV": "linear"},
    "sklearn.linear_model._stochastic_gradient": {"SGDClassifier": "linear"},
    "sklearn.linear_model._ridge": {"RidgeClassifier": "linear", "RidgeClassifierCV": "linear"},
    "sklearn.linear_model._base": {"LinearRegression": "linear"},
    "sklearn.svm._classes": {"SVC": "other", "NuSVC": "other", "LinearSVC": "other"},
    "sklearn.neighbors._classification": {"KNeighborsClassifier": "other"},
    "sklearn.naive_bayes": {"GaussianNB": "other", "BernoulliNB": "other", "MultinomialNB": "other",
                            "CategoricalNB": "other"},
    "sklearn.neural_network._multilayer_perceptron": {"MLPClassifier": "other"},
    "sklearn.tree._classes": {"DecisionTreeClassifier": "other", "ExtraTreeClassifier": "other"},
    "sklearn.discriminant_analysis": {"LinearDiscriminantAnalysis": "linear",
                                      "QuadraticDiscriminantAnalysis": "other"},
    "sklearn.ensemble._weight_boosting": {"AdaBoostClassifier": "container:other"},
    # containers: their family is whatever the models inside them are
    "sklearn.ensemble._voting": {"VotingClassifier": "container:other"},
    "sklearn.ensemble._stacking": {"StackingClassifier": "container:other"},
    "sklearn.ensemble._bagging": {"BaggingClassifier": "container:other"},
    "sklearn.calibration": {"CalibratedClassifierCV": "container:other"},
    "sklearn.multiclass": {"OneVsRestClassifier": "container:other", "OneVsOneClassifier": "container:other"},
}
_FUNCTIONS = {"xgboost.training": "train", "lightgbm.engine": "train"}
_METHODS = ("fit", "predict_proba", "predict")

_depth = 0           # > 0 while inside a traced call, so internal calls are not counted again
_stack = []          # predict calls we are inside
_patched = set()
_real_open = io.open
_busy = False


def _log(event):
    event["time"] = time.time()
    with _real_open(os.path.join(_DIR, "trace.jsonl"), "a") as f:
        f.write(json.dumps(event) + "\n")


def _rows(x):
    shape = getattr(x, "shape", None)
    if shape:
        return int(shape[0])
    for attr in ("num_row", "num_data"):     # xgboost DMatrix, lightgbm Dataset
        if hasattr(x, attr):
            try:
                return int(getattr(x, attr)())
            except Exception:
                return None
    try:
        return len(x)
    except Exception:
        return None


def _save_output(out, rows):
    if rows is None or rows != int(os.environ.get("TRACE_N_TEST", -1)):
        return None
    import numpy as np
    name = uuid.uuid4().hex + ".npy"
    arr = np.asarray(out)
    if arr.dtype == object:
        arr = arr.astype(str)
    with _real_open(os.path.join(_DIR, name), "wb") as f:
        np.save(f, arr, allow_pickle=False)
    return name


def _wrap(original, cls_name, family, method):
    def traced(*args, **kwargs):
        global _depth
        container = family.startswith("container:")
        outer = _depth == 0
        collects = method != "fit"
        if collects:          # a set collects child families; None hides a model's own internals
            _stack.append(set() if container else None)
        _depth += 1
        children = None
        try:
            out = original(*args, **kwargs)
        finally:
            _depth -= 1
            if collects:
                children = _stack.pop()
        try:
            fams = sorted(children) if children else [family.split(":")[-1]]
            if collects and _stack and _stack[-1] is not None:
                _stack[-1].update(fams)
            if outer:
                data = args[1] if len(args) > 1 else kwargs.get("X", kwargs.get("data"))
                rows = _rows(data)
                _log({"class": cls_name, "families": fams, "method": method, "rows": rows,
                      "output": None if method == "fit" else _save_output(out, rows)})
        except Exception:
            pass
        return out
    traced.__name__ = method          # sklearn reads this name
    traced.__doc__ = getattr(original, "__doc__", None)
    traced.__wrapped__ = original
    return traced


class _Method:
    """Keeps sklearn's `available_if` behaviour: look the original up on each access."""

    def __init__(self, raw, cls_name, family, method):
        self.raw, self.info = raw, (cls_name, family, method)

    def __get__(self, obj, owner=None):
        bound = self.raw.__get__(obj, owner)       # raises AttributeError if unavailable
        if obj is None:
            return _wrap(bound, *self.info)
        wrapper = _wrap(lambda _self, *a, **k: bound(*a, **k), *self.info)
        return wrapper.__get__(obj, owner)


def _patch_loaded():
    for mod_name, classes in _TARGETS.items():
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        for cls_name, family in classes.items():
            key = (mod_name, cls_name)
            cls = getattr(mod, cls_name, None)
            if key in _patched or cls is None:
                continue
            _patched.add(key)
            for method in _METHODS:
                raw = next((k.__dict__[method] for k in cls.__mro__ if method in k.__dict__), None)
                if raw is None:
                    continue
                if isinstance(raw, _Method):          # inherited from an already patched parent
                    raw = raw.raw
                setattr(cls, method, _Method(raw, cls_name, family, method))
    for mod_name, func in _FUNCTIONS.items():
        mod = sys.modules.get(mod_name)
        if mod is None or (mod_name, func) in _patched or not hasattr(mod, func):
            continue
        _patched.add((mod_name, func))
        original = getattr(mod, func)

        def traced(*args, _original=original, _name=mod_name, **kwargs):
            global _depth
            _depth += 1
            try:
                return _original(*args, **kwargs)
            finally:
                _depth -= 1
                if _depth == 0:
                    data = args[1] if len(args) > 1 else kwargs.get("dtrain", kwargs.get("train_set"))
                    _log({"class": _name, "families": ["boosted"], "method": "fit", "rows": _rows(data),
                          "output": None})

        setattr(mod, func, traced)
        top = sys.modules.get(mod_name.split(".")[0])
        if top is not None:
            setattr(top, func, traced)


if _DIR:
    _real_import = builtins.__import__

    def _import(name, *args, **kwargs):
        global _busy
        module = _real_import(name, *args, **kwargs)
        if not _busy:
            _busy = True
            try:
                _patch_loaded()
            except Exception as e:
                _log({"tracer_error": repr(e)})
            finally:
                _busy = False
        return module

    builtins.__import__ = _import

    def _open(file, mode="r", *args, **kwargs):
        try:
            if any(c in mode for c in "wax") and os.path.basename(os.fspath(file)) == "predictions.csv":
                _log({"save": True})
        except Exception:
            pass
        return _real_open(file, mode, *args, **kwargs)

    builtins.open = io.open = _open

if os.environ.get("BLOCK_NETWORK") == "1":
    # Only where the machine itself cannot cut the network (see sandbox.py). Local pipes keep working.
    import socket as _socket

    def _refuse(original):
        def connect(self, *args, **kwargs):
            if self.family in (_socket.AF_INET, _socket.AF_INET6):
                raise OSError(101, "Network is unreachable")
            return original(self, *args, **kwargs)
        return connect

    class _Socket(_socket.socket):
        connect = _refuse(_socket.socket.connect)
        connect_ex = _refuse(_socket.socket.connect_ex)
        sendto = _refuse(_socket.socket.sendto)

    def _no_lookup(*args, **kwargs):
        raise _socket.gaierror(-3, "Temporary failure in name resolution")

    _socket.socket = _Socket
    _socket.getaddrinfo = _socket.gethostbyname = _no_lookup
