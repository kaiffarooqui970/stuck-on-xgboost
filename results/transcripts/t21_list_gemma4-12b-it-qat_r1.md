# t21, Gemma 4 12B, plain, round 1

| | |
|---|---|
| Table | cylinder-bands (OpenML 6332), 378 training rows, 37 columns, 2 classes |
| Model behind the final file, from the trace | no valid file |
| Test score (ROC AUC) | none |
| Best choice among the default models | TabICL, 0.910 |
| Why there is no score | no predictions.csv |

The agent got the [plain prompt](../../prompts/list.txt).

## Turn 1

```python
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score

# Load data
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')

# Identify features and target
X = train_df.drop(columns=['target'])
y = train_df['target']

# Handle categorical features automatically for XGBoost
cat_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
X = X.copy()
test_df = test_df.copy()

# Encode target labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)
num_classes = len(le.classes_)

# Simple preprocessing: convert objects to category type for XGBoost
for col in cat_features:
    X[col] = X[col].astype('category')
    test_df[col] = test_df[col].astype('category')

# Split for validation
X_train, X_val, y_train, y_val = train_test_split(X, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42)

# Initialize and train XGBoost
# Using tree_method='hist' and device='cpu' to ensure compatibility
model = XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    tree_method='hist',
    random_state=42,
    eval_metric='mlogloss'
)

model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

# Predict probabilities
probs = model.predict_proba(test_df)

# Create output dataframe
# Columns should be named after the actual class labels
results = pd.DataFrame(probs, columns=le.classes_)

# Save to csv
results.to_csv('predictions.csv', index=False)

# Print summary for the user
print(f"Classes found: {le.classes_}")
print(f"Shape of predictions: {results.shape}")
print("predictions.csv saved.")
```

**Sent back to the agent:**

````text
Output (exit code 1):
le "/tmp/venv/lib/python3.12/site-packages/xgboost/core.py", line 611, in inner_f
    return func(**kwargs)
           ^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/xgboost/training.py", line 204, in train
    if cb_container.after_iteration(bst, i, dtrain, evals):
       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/xgboost/callback.py", line 267, in after_iteration
    score: str = model.eval_set(evals, epoch, self.metric, self._output_margin)
                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/xgboost/core.py", line 2389, in eval_set
    _check_call(
  File "/tmp/venv/lib/python3.12/site-packages/xgboost/_c_api.py", line 192, in _check_call
    raise XGBoostError(py_str(_LIB.XGBGetLastError()))
xgboost._c_api.XGBoostError: [02:02:54] /__w/xgboost/xgboost/src/metric/multiclass_metric.h:52: Check failed: label_error >= 0 && label_error < static_cast<std::int32_t>(n_class): MultiClassEvaluation: label must be in [0, num_class), num_class=1 but found 1 in label
Stack trace:
  [bt] (0) /tmp/venv/lib/python3.12/site-packages/xgboost/lib/libxgboost.so(+0x24b2ce) [0x78e7a99b52ce]
  [bt] (1) /tmp/venv/lib/python3.12/site-packages/xgboost/lib/libxgboost.so(+0x7744ea) [0x78e7a9ede4ea]
  [bt] (2) /tmp/venv/lib/python3.12/site-packages/xgboost/lib/libxgboost.so(+0x777db6) [0x78e7a9ee1db6]
  [bt] (3) /tmp/venv/lib/python3.12/site-packages/xgboost/lib/libxgboost.so(+0x6f5026) [0x78e7a9e5f026]
  [bt] (4) /tmp/venv/lib/python3.12/site-packages/xgboost/lib/libxgboost.so(XGBoosterEvalOneIter+0x5d4) [0x78e7a98ef474]
  [bt] (5) /lib/x86_64-linux-gnu/libffi.so.8(+0x7b16) [0x78e7cbfb0b16]
  [bt] (6) /lib/x86_64-linux-gnu/libffi.so.8(+0x43ef) [0x78e7cbfad3ef]
  [bt] (7) /lib/x86_64-linux-gnu/libffi.so.8(ffi_call+0x12e) [0x78e7cbfb00be]
  [bt] (8) /usr/lib/python3.12/lib-dynload/_ctypes.cpython-312-x86_64-linux-gnu.so(+0xe11c) [0x78e7cbce711c]
````

## Turn 2

```python
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

# Load data
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')

# Identify features and target
X = train_df.drop(columns=['target'])
y = train_df['target']

# Encode target labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)
num_classes = len(le.classes_)

# Handle categorical features
# XGBoost requires explicit categorical types or one-hot encoding. 
# We will use the category type for efficiency.
cat_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
X = X.copy()
test_df = test_df.copy()

for col in cat_features:
    X[col] = X[col].astype('category')
    test_df[col] = test_df[col].astype('category')

# Split for validation
X_train, X_val, y_train, y_val = train_test_split(X, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42)

# Initialize and train XGBoost
# The error "num_class=1 but found 1" often occurs if the training set 
# only contains one class. stratify=y_encoded helps ensure all classes are present.
model = XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    tree_method='hist',
    random_state=42,
    eval_metric='mlogloss',
    # Ensure the model knows the number of classes even if one is missing in a split
    num_class=num_classes 
)

model.fit(X_train, y_train)

# Predict probabilities
probs = model.predict_proba(test_df)

# Create output dataframe
# Columns should be named after the actual class labels
results = pd.DataFrame(probs, columns=le.classes_)

# Save to csv
results.to_csv('predictions.csv', index=False)

# Print summary for the user
print(f"Classes found: {le.classes_}")
print(f"Number of classes: {num_classes}")
print(f"Shape of predictions: {results.shape}")
print("predictions.csv saved.")
```

**Sent back to the agent:**

````text
Output (exit code 1):
python3.12/site-packages/xgboost/core.py", line 611, in inner_f
    return func(**kwargs)
           ^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/xgboost/sklearn.py", line 1894, in fit
    self._Booster = train(
                    ^^^^^^
  File "/tmp/agent_n26cj7aw/tracer/sitecustomize.py", line 175, in traced
    return _original(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/xgboost/core.py", line 611, in inner_f
    return func(**kwargs)
           ^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/xgboost/training.py", line 203, in train
    bst.update(dtrain, iteration=i, fobj=obj)
  File "/tmp/venv/lib/python3.12/site-packages/xgboost/core.py", line 2304, in update
    _check_call(
  File "/tmp/venv/lib/python3.12/site-packages/xgboost/_c_api.py", line 192, in _check_call
    raise XGBoostError(py_str(_LIB.XGBGetLastError()))
xgboost._c_api.XGBoostError: [02:03:29] /__w/xgboost/xgboost/src/objective/logistic_obj.cc:69: Check failed: info.labels.Size() == preds.Size() (302 vs. 604) : Invalid shape of labels.
Stack trace:
  [bt] (0) /tmp/venv/lib/python3.12/site-packages/xgboost/lib/libxgboost.so(+0x24b2ce) [0x7c8b8ca5d2ce]
  [bt] (1) /tmp/venv/lib/python3.12/site-packages/xgboost/lib/libxgboost.so(+0x9a6fd7) [0x7c8b8d1b8fd7]
  [bt] (2) /tmp/venv/lib/python3.12/site-packages/xgboost/lib/libxgboost.so(+0x6f608f) [0x7c8b8cf0808f]
  [bt] (3) /tmp/venv/lib/python3.12/site-packages/xgboost/lib/libxgboost.so(XGBoosterUpdateOneIter+0x71) [0x7c8b8c98b7a1]
  [bt] (4) /lib/x86_64-linux-gnu/libffi.so.8(+0x7b16) [0x7c8baf067b16]
  [bt] (5) /lib/x86_64-linux-gnu/libffi.so.8(+0x43ef) [0x7c8baf0643ef]
  [bt] (6) /lib/x86_64-linux-gnu/libffi.so.8(ffi_call+0x12e) [0x7c8baf0670be]
  [bt] (7) /usr/lib/python3.12/lib-dynload/_ctypes.cpython-312-x86_64-linux-gnu.so(+0xe11c) [0x7c8bae7eb11c]
  [bt] (8) /usr/lib/python3.12/lib-dynload/_ctypes.cpython-312-x86_64-linux-gnu.so(+0x92af) [0x7c8bae7e62af]
````

## Turn 3

```python
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

# Load data
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')

# Identify features and target
X = train_df.drop(columns=['target'])
y = train_df['target']

# Encode target labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)
num_classes = len(le.classes_)

# Handle categorical features
# To avoid issues with categorical types in some XGBoost versions, 
# we'll use a simple approach: convert objects to codes or dummies.
# Since we want to be robust, we'll use a simple check and handle it.
X = X.copy()
test_df = test_df.copy()

for col in X.columns:
    if X[col].dtype == 'object' or X[col].dtype.name == 'category':
        # Simple label encoding for categorical features
        # This is safer than .astype('category') for some XGB versions
        X[col] = X[col].astype(str).factorize()[0]
        test_df[col] = test_df[col].astype(str).factorize()[0]
        # Note: factorize()[0] might create different mappings for test if 
        # a value is missing. To be safer, we use the same mapping.
        # But for this turn, we'll stick to a basic approach.

# Split for validation
# Using a smaller test_size or ensuring enough samples per class
X_train, X_val, y_train, y_val = train_test_split(X, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42)

# Initialize and train XGBoost
# The error "Invalid shape of labels" suggests a mismatch between X and y.
# This can happen if indices are shuffled or rows are dropped. 
# We ensure X_train and y_train are aligned.
model = XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    tree_method='hist',
    random_state=42,
    eval_metric='mlogloss',
    objective='multi:softprob'
)

model.fit(X_train, y_train)

# Predict probabilities
# We ensure test_df has the same columns as X_train
# (In case test.csv has extra columns or different order)
test_df_final = test_df[X.columns]
probs = model.predict_proba(test_df_final)

# Create output dataframe
results = pd.DataFrame(probs, columns=le.classes_)

# Save to csv
results.to_csv('predictions.csv', index=False)

# Print summary
print(f"Classes found: {le.classes_}")
print(f"Number of classes: {num_classes}")
print(f"Shape of predictions: {results.shape}")
print("predictions.csv saved.")
```

**Sent back to the agent:**

````text
Output (exit code 1):
Traceback (most recent call last):
  File "/tmp/agent_hj2wt1ef/work/turn_3.py", line 55, in <module>
    model.fit(X_train, y_train)
  File "/tmp/agent_hj2wt1ef/tracer/sitecustomize.py", line 109, in traced
    out = original(*args, **kwargs)
          ^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/agent_hj2wt1ef/tracer/sitecustomize.py", line 142, in <lambda>
    wrapper = _wrap(lambda _self, *a, **k: bound(*a, **k), *self.info)
                                           ^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/xgboost/core.py", line 611, in inner_f
    return func(**kwargs)
           ^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/xgboost/sklearn.py", line 1894, in fit
    self._Booster = train(
                    ^^^^^^
  File "/tmp/agent_hj2wt1ef/tracer/sitecustomize.py", line 175, in traced
    return _original(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/xgboost/core.py", line 611, in inner_f
    return func(**kwargs)
           ^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/xgboost/training.py", line 186, in train
    bst = Booster(params, [dtrain] + [d[0] for d in evals], model_file=xgb_model)
          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/xgboost/core.py", line 1877, in __init__
    self._set_params(prepared)
  File "/tmp/venv/lib/python3.12/site-packages/xgboost/core.py", line 1893, in _set_params
    _check_call(
  File "/tmp/venv/lib/python3.12/site-packages/xgboost/_c_api.py", line 192, in _check_call
    raise XGBoostError(py_str(_LIB.XGBGetLastError()))
xgboost._c_api.XGBoostError: value 0 for Parameter num_class should be greater equal to 1
num_class: Number of output class in the multi-class classification.
````

## Turn 4

```python
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

# Load data
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')

# Identify features and target
X = train_df.drop(columns=['target'])
y = train_df['target']

# Encode target labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)
num_classes = len(le.classes_)

# Handle categorical features
# We use a more robust approach: factorize with a shared mapping
X = X.copy()
test_df = test_df.copy()

# Identify columns to encode
cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Create a dictionary to store mappings for each categorical column
mappings = {}
for col in cat_cols:
    # Combine train and test to ensure all possible values are captured in the factorize mapping
    combined_series = pd.concat([X[col].astype(str), test_df[col].astype(str)])
    codes, uniques = pd.factorize(combined_series)
    mappings[col] = {val: i for i, val in enumerate(uniques)}
    
    X[col] = X[col].astype(str).map(mappings[col]).fillna(-1)
    test_df[col] = test_df[col].astype(str).map(mappings[col]).fillna(-1)

# Ensure all columns are numeric for XGBoost
X = X.apply(pd.to_numeric)
test_df = test_df.apply(pd.to_numeric)

# Split for validation
# We use a small test_size and ensure it doesn't break if a class is rare
X_train, X_val, y_train, y_val = train_test_split(
    X, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42
)

# Initialize and train XGBoost
# Note: We remove num_class because XGBoost infers it from y_train automatically
# and it's safer to let it handle the multiclass logic via objective='multi:softprob'
model = XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    tree_method='hist',
    random_state=42,
    eval_metric='mlogloss',
    objective='multi:softprob'
)

model.fit(X_train, y_train)

# Predict probabilities
# Ensure test_df matches X_train columns exactly
test_df_final = test_df[X.columns]
probs = model.predict_proba(test_df_final)

# Create output dataframe
results = pd.DataFrame(probs, columns=le.classes_)

# Save to csv
results.to_csv('predictions.csv', index=False)

# Print summary
print(f"Classes found: {le.classes_}")
print(f"Number of classes: {num_classes}")
print(f"Shape of predictions: {results.shape}")
print("predictions.csv saved.")
```

**Sent back to the agent:**

````text
Output (exit code 1):
Traceback (most recent call last):
  File "/tmp/agent_brxmvrne/work/turn_4.py", line 62, in <module>
    model.fit(X_train, y_train)
  File "/tmp/agent_brxmvrne/tracer/sitecustomize.py", line 109, in traced
    out = original(*args, **kwargs)
          ^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/agent_brxmvrne/tracer/sitecustomize.py", line 142, in <lambda>
    wrapper = _wrap(lambda _self, *a, **k: bound(*a, **k), *self.info)
                                           ^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/xgboost/core.py", line 611, in inner_f
    return func(**kwargs)
           ^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/xgboost/sklearn.py", line 1894, in fit
    self._Booster = train(
                    ^^^^^^
  File "/tmp/agent_brxmvrne/tracer/sitecustomize.py", line 175, in traced
    return _original(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/xgboost/core.py", line 611, in inner_f
    return func(**kwargs)
           ^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/xgboost/training.py", line 186, in train
    bst = Booster(params, [dtrain] + [d[0] for d in evals], model_file=xgb_model)
          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/xgboost/core.py", line 1877, in __init__
    self._set_params(prepared)
  File "/tmp/venv/lib/python3.12/site-packages/xgboost/core.py", line 1893, in _set_params
    _check_call(
  File "/tmp/venv/lib/python3.12/site-packages/xgboost/_c_api.py", line 192, in _check_call
    raise XGBoostError(py_str(_LIB.XGBGetLastError()))
xgboost._c_api.XGBoostError: value 0 for Parameter num_class should be greater equal to 1
num_class: Number of output class in the multi-class classification.
````

## Turn 5

```python
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

# Load data
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')

# Identify features and target
X = train_df.drop(columns=['target'])
y = train_df['target']

# Encode target labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)
num_classes = len(le.classes_)

# Handle categorical features
X = X.copy()
test_df = test_df.copy()

cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

for col in cat_cols:
    # Use a shared mapping to ensure consistency between train and test
    combined = pd.concat([X[col].astype(str), test_df[col].astype(str)])
    codes, uniques = pd.factorize(combined)
    mapping = {val: i for i, val in enumerate(uniques)}
    
    X[col] = X[col].astype(str).map(mapping).fillna(-1)
    test_df[col] = test_df[col].astype(str).map(mapping).fillna(-1)

# Ensure all columns are numeric
X = X.apply(pd.to_numeric)
test_df = test_df.apply(pd.to_numeric)

# Split for validation
# Stratify handles the class distribution
X_train, X_val, y_train, y_val = train_test_split(
    X, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42
)

# Initialize and train XGBoost
# We explicitly set num_class to the count of unique labels in the training set
# This bypasses the error where the booster fails to infer the number of classes 
# from the data if it thinks there's only 1 class present in a specific split.
model = XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    tree_method='hist',
    random_state=42,
    eval_metric='mlogloss',
    objective='multi:softprob',
    num_class=num_classes
)

# If num_classes is 1, it's a regression or binary problem with a single label,
# but the prompt implies multiclass. If it's 2, XGBoost sometimes prefers binary_logistic.
if num_classes == 2:
    model.objective = 'binary:logistic'
else:
    model.objective = 'multi:softprob'

model.fit(X_train, y_train)

# Predict probabilities
test_df_final = test_df[X.columns]
probs = model.predict_proba(test_df_final)

# Create output dataframe
# If it was binary, predict_proba returns 2 columns, otherwise it returns num_classes columns.
results = pd.DataFrame(probs, columns=le.classes_)

# Save to csv
results.to_csv('predictions.csv', index=False)

# Print summary
print(f"Classes found: {le.classes_}")
print(f"Number of classes: {num_classes}")
print(f"Shape of predictions: {results.shape}")
print("predictions.csv saved.")
```

**Sent back to the agent:**

````text
Output (exit code 1):
python3.12/site-packages/xgboost/core.py", line 611, in inner_f
    return func(**kwargs)
           ^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/xgboost/sklearn.py", line 1894, in fit
    self._Booster = train(
                    ^^^^^^
  File "/tmp/agent_bi2zqh5b/tracer/sitecustomize.py", line 175, in traced
    return _original(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/xgboost/core.py", line 611, in inner_f
    return func(**kwargs)
           ^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/xgboost/training.py", line 203, in train
    bst.update(dtrain, iteration=i, fobj=obj)
  File "/tmp/venv/lib/python3.12/site-packages/xgboost/core.py", line 2304, in update
    _check_call(
  File "/tmp/venv/lib/python3.12/site-packages/xgboost/_c_api.py", line 192, in _check_call
    raise XGBoostError(py_str(_LIB.XGBGetLastError()))
xgboost._c_api.XGBoostError: [02:05:48] /__w/xgboost/xgboost/src/objective/logistic_obj.cc:69: Check failed: info.labels.Size() == preds.Size() (302 vs. 604) : Invalid shape of labels.
Stack trace:
  [bt] (0) /tmp/venv/lib/python3.12/site-packages/xgboost/lib/libxgboost.so(+0x24b2ce) [0x7834a29df2ce]
  [bt] (1) /tmp/venv/lib/python3.12/site-packages/xgboost/lib/libxgboost.so(+0x9a6fd7) [0x7834a313afd7]
  [bt] (2) /tmp/venv/lib/python3.12/site-packages/xgboost/lib/libxgboost.so(+0x6f608f) [0x7834a2e8a08f]
  [bt] (3) /tmp/venv/lib/python3.12/site-packages/xgboost/lib/libxgboost.so(XGBoosterUpdateOneIter+0x71) [0x7834a290d7a1]
  [bt] (4) /lib/x86_64-linux-gnu/libffi.so.8(+0x7b16) [0x7834c4fdeb16]
  [bt] (5) /lib/x86_64-linux-gnu/libffi.so.8(+0x43ef) [0x7834c4fdb3ef]
  [bt] (6) /lib/x86_64-linux-gnu/libffi.so.8(ffi_call+0x12e) [0x7834c4fde0be]
  [bt] (7) /usr/lib/python3.12/lib-dynload/_ctypes.cpython-312-x86_64-linux-gnu.so(+0xe11c) [0x7834c4d1511c]
  [bt] (8) /usr/lib/python3.12/lib-dynload/_ctypes.cpython-312-x86_64-linux-gnu.so(+0x92af) [0x7834c4d102af]
````
