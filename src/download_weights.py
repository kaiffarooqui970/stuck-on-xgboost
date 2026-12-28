"""Download the TabICL and TabPFN weights once, by fitting each on a tiny table."""
from common import set_study_env

set_study_env(offline=False)
import numpy as np
from tabicl import TabICLClassifier
from tabpfn import TabPFNClassifier

rng = np.random.default_rng(0)
X, y = rng.normal(size=(60, 4)), np.arange(60) % 2
for cls in (TabICLClassifier, TabPFNClassifier):
    print(cls.__name__, cls().fit(X, y).predict_proba(X[:3]).shape)
