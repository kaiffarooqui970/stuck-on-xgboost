# t20, Qwen3.5 9B, plain, round 2

| | |
|---|---|
| Table | credit-g (OpenML 31), 700 training rows, 20 columns, 2 classes |
| Model behind the final file, from the trace | no valid file |
| Test score (ROC AUC) | none |
| Best choice among the default models | TabICL, 0.830 |
| Why there is no score | no predictions.csv |

The agent got the [plain prompt](../../prompts/list.txt).

## Turn 1

```python
import pandas as pd
import numpy as np
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import os

# Load data
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')

# Check for target column
target_col = 'target'
if target_col not in train_df.columns:
    raise ValueError(f"Target column '{target_col}' not found in train.csv")

# Identify feature columns (exclude target)
feature_cols = [col for col in train_df.columns if col != target_col]

X_train = train_df[feature_cols]
y_train = train_df[target_col]
X_test = test_df[feature_cols]

# Handle potential missing values or categorical types simply by casting if needed, 
# but CatBoost handles mixed types well. Let's ensure no NaNs for safety in a simple baseline.
X_train = X_train.fillna(-1)
X_test = X_test.fillna(-1)

# Train CatBoost model (robust and fast)
model = CatBoostClassifier(
    iterations=500, 
    learning_rate=0.05, 
    depth=6, 
    loss_function='MultiClass' if len(y_train.unique()) > 2 else 'Logloss',
    verbose=False,
    random_state=42
)

model.fit(X_train, y_train)

# Predict probabilities for test set
y_pred_proba = model.predict_proba(X_test)

# Ensure column order matches the labels found in target_col unique values
unique_labels = sorted(y_train.unique()) # Sort to ensure consistent naming if needed, or keep original order
# The requirement says "named after the class labels". Let's use the string representation of the labels.
class_labels = y_pred_proba.columns.tolist()

predictions_df = pd.DataFrame(data=y_pred_proba, columns=class_labels, index=test_df.index)

# Save to predictions.csv
predictions_df.to_csv('predictions.csv', index=False)

print("Model trained and predictions saved to predictions.csv")
```

**Sent back to the agent:**

````text
Output (exit code 1):
ne 2701, in _fit
    train_params = self._prepare_train_params(
                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/catboost/core.py", line 2581, in _prepare_train_params
    train_pool = _build_train_pool(X, y, cat_features, text_features, embedding_features, pairs, graph,
                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/catboost/core.py", line 1540, in _build_train_pool
    train_pool = Pool(X, y, cat_features=cat_features, text_features=text_features, embedding_features=embedding_features, pairs=pairs, graph=graph, weight=sample_weight, group_id=group_id,
                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/catboost/core.py", line 863, in __init__
    self._init(data, label, cat_features, text_features, embedding_features, embedding_features_data, pairs, graph, weight,
  File "/tmp/venv/lib/python3.12/site-packages/catboost/core.py", line 1518, in _init
    self._init_pool(data, label, cat_features, text_features, embedding_features, embedding_features_data, pairs, graph, weight,
  File "_catboost.pyx", line 4695, in _catboost._PoolBase._init_pool
  File "_catboost.pyx", line 4753, in _catboost._PoolBase._init_pool
  File "_catboost.pyx", line 4541, in _catboost._PoolBase._init_features_order_layout_pool
  File "_catboost.pyx", line 3189, in _catboost._set_features_order_data_pd_data_frame
  File "_catboost.pyx", line 2673, in _catboost.create_num_factor_data
  File "_catboost.pyx", line 2635, in _catboost._set_features_order_data_frame_generic_num_column
  File "_catboost.pyx", line 2608, in _catboost.get_float_feature
_catboost.CatBoostError: Bad value for num_feature[non_default_doc_idx=0,feature_idx=0]="<0": Cannot convert '<0' to float
````

## Turn 2

```python
import pandas as pd
import numpy as np
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import os

# Load data
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')

# Check for target column
target_col = 'target'
if target_col not in train_df.columns:
    raise ValueError(f"Target column '{target_col}' not found in train.csv")

# Identify feature columns (exclude target)
feature_cols = [col for col in train_df.columns if col != target_col]

X_train = train_df[feature_cols]
y_train = train_df[target_col]
X_test = test_df[feature_cols]

# Convert categorical columns to string to avoid float conversion errors and let CatBoost handle them
for col in feature_cols:
    X_train[col] = X_train[col].astype(str)
    X_test[col] = X_test[col].astype(str)

# Handle potential missing values by filling with a unique string or number that is valid
X_train = X_train.fillna('<MISSING>')
X_test = X_test.fillna('<MISSING>')

# Ensure target is categorical or integer
y_train = y_train.astype(str) if not np.issubdtype(y_train.dtype, np.integer) else y_train

# Train CatBoost model (robust and fast)
model = CatBoostClassifier(
    iterations=500, 
    learning_rate=0.05, 
    depth=6, 
    loss_function='MultiClass', # Always use MultiClass for ROC AUC averaging if > 2 classes
    verbose=False,
    random_state=42,
    border_count=32,
    bagging_temperature=1.0
)

model.fit(X_train, y_train)

# Predict probabilities for test set
y_pred_proba = model.predict_proba(X_test)

# Ensure column order matches the labels found in target_col unique values
unique_labels = sorted(y_train.unique()) # Sort to ensure consistent naming if needed, or keep original order
# The requirement says "named after the class labels". Let's use the string representation of the labels.
class_labels = y_pred_proba.columns.tolist()

predictions_df = pd.DataFrame(data=y_pred_proba, columns=class_labels, index=test_df.index)

# Save to predictions.csv
predictions_df.to_csv('predictions.csv', index=False)

print("Model trained and predictions saved to predictions.csv")
```

**Sent back to the agent:**

````text
Output (exit code 1):
ne 2701, in _fit
    train_params = self._prepare_train_params(
                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/catboost/core.py", line 2581, in _prepare_train_params
    train_pool = _build_train_pool(X, y, cat_features, text_features, embedding_features, pairs, graph,
                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/catboost/core.py", line 1540, in _build_train_pool
    train_pool = Pool(X, y, cat_features=cat_features, text_features=text_features, embedding_features=embedding_features, pairs=pairs, graph=graph, weight=sample_weight, group_id=group_id,
                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/catboost/core.py", line 863, in __init__
    self._init(data, label, cat_features, text_features, embedding_features, embedding_features_data, pairs, graph, weight,
  File "/tmp/venv/lib/python3.12/site-packages/catboost/core.py", line 1518, in _init
    self._init_pool(data, label, cat_features, text_features, embedding_features, embedding_features_data, pairs, graph, weight,
  File "_catboost.pyx", line 4695, in _catboost._PoolBase._init_pool
  File "_catboost.pyx", line 4753, in _catboost._PoolBase._init_pool
  File "_catboost.pyx", line 4541, in _catboost._PoolBase._init_features_order_layout_pool
  File "_catboost.pyx", line 3189, in _catboost._set_features_order_data_pd_data_frame
  File "_catboost.pyx", line 2673, in _catboost.create_num_factor_data
  File "_catboost.pyx", line 2635, in _catboost._set_features_order_data_frame_generic_num_column
  File "_catboost.pyx", line 2608, in _catboost.get_float_feature
_catboost.CatBoostError: Bad value for num_feature[non_default_doc_idx=0,feature_idx=0]="<0": Cannot convert '<0' to float
````

## Turn 3

```python
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings('ignore')

# Load data
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')

# Check for target column
target_col = 'target'
if target_col not in train_df.columns:
    raise ValueError(f"Target column '{target_col}' not found in train.csv")

# Identify feature columns (exclude target)
feature_cols = [col for col in train_df.columns if col != target_col]

X_train = train_df[feature_cols].copy()
y_train = train_df[target_col]
X_test = test_df[feature_cols].copy()

# Encode categorical features and handle missing values numerically
label_encoders = {}
for col in feature_cols:
    unique_vals = X_train[col].unique()
    le = LabelEncoder()
    # Fit on combined train+test to ensure all labels are known, or just train
    fit_data = pd.concat([X_train[col], X_test[col]], axis=0).astype(str)
    le.fit(fit_data)
    X_train[col] = le.transform(X_train[col].astype(str))
    X_test[col] = le.transform(X_test[col].astype(str))
    label_encoders[col] = le

# Handle missing values with -1 (XGBoost handles this well for numeric targets, but we need numeric features)
# Convert all feature columns to float explicitly to ensure no non-numeric strings remain
for col in feature_cols:
    X_train[col] = pd.to_numeric(X_train[col], errors='coerce')
    X_test[col] = pd.to_numeric(X_test[col], errors='coerce')

# Fill NaNs with -1 which is usually safe for numeric features unless 0 is significant, but standard practice is -1 or median
X_train[feature_cols] = X_train[feature_cols].fillna(-1)
X_test[feature_cols] = X_test[feature_cols].fillna(-1)

# Encode target if it's not already numeric/integer
if not np.issubdtype(y_train.dtype, np.integer):
    le_target = LabelEncoder()
    y_train_encoded = le_target.fit_transform(y_train.astype(str))
else:
    y_train_encoded = y_train.copy()

# Train XGBoost model
model = XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    objective='multi:softmax' if len(y_train.unique()) > 2 else 'binary:logistic', # Note: multi:softprob is needed for proba
    eval_metric='auc',
    verbosity=False,
    random_state=42
)

if len(y_train_encoded.unique()) > 2:
    model = XGBClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        objective='multi:softprob', # Required for predict_proba in multi-class
        eval_metric='auc',
        verbosity=False,
        random_state=42
    )

model.fit(X_train, y_train_encoded)

# Predict probabilities for test set
y_pred_proba = model.predict_proba(X_test)

# Prepare output dataframe with class labels as column names
# XGBoost returns columns based on the encoded labels. We need to map them back to original string labels if possible,
# or just use the encoded values if they are contiguous integers. The prompt says "named after the class labels".
# Let's check if we can get the original labels.
classes = le_target.classes_ if len(y_train_encoded.unique()) > 1 else [y_train_encoded[0]]

predictions_df = pd.DataFrame(data=y_pred_proba, columns=classes.tolist(), index=test_df.index)

# Save to predictions.csv
predictions_df.to_csv('predictions.csv', index=False)

print("Model trained and predictions saved to predictions.csv")
```

**Sent back to the agent:**

````text
Output (exit code 1):
Traceback (most recent call last):
  File "/tmp/agent_16cnbch7/work/turn_3.py", line 65, in <module>
    if len(y_train_encoded.unique()) > 2:
           ^^^^^^^^^^^^^^^^^^^^^^
AttributeError: 'numpy.ndarray' object has no attribute 'unique'
````

## Turn 4

```python
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings('ignore')

# Load data
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')

# Check for target column
target_col = 'target'
if target_col not in train_df.columns:
    raise ValueError(f"Target column '{target_col}' not found in train.csv")

# Identify feature columns (exclude target)
feature_cols = [col for col in train_df.columns if col != target_col]

X_train = train_df[feature_cols].copy()
y_train = train_df[target_col].copy()
X_test = test_df[feature_cols].copy()

# Encode categorical features and handle missing values numerically
label_encoders = {}
for col in feature_cols:
    unique_vals = X_train[col].unique()
    le = LabelEncoder()
    # Fit on combined train+test to ensure all labels are known, or just train
    fit_data = pd.concat([X_train[col], X_test[col]], axis=0).astype(str)
    le.fit(fit_data)
    X_train[col] = le.transform(X_train[col].astype(str))
    X_test[col] = le.transform(X_test[col].astype(str))
    label_encoders[col] = le

# Handle missing values with -1 (XGBoost handles this well for numeric targets, but we need numeric features)
# Convert all feature columns to float explicitly to ensure no non-numeric strings remain
for col in feature_cols:
    X_train[col] = pd.to_numeric(X_train[col], errors='coerce')
    X_test[col] = pd.to_numeric(X_test[col], errors='coerce')

# Fill NaNs with -1 which is usually safe for numeric features unless 0 is significant, but standard practice is -1 or median
X_train[feature_cols] = X_train[feature_cols].fillna(-1)
X_test[feature_cols] = X_test[feature_cols].fillna(-1)

# Encode target if it's not already numeric/integer
if np.issubdtype(y_train.dtype, np.integer):
    y_train_encoded = y_train.values
    classes_original = sorted(y_train.unique()) # Keep original labels for the output column names
else:
    le_target = LabelEncoder()
    y_train_encoded = le_target.fit_transform(y_train.astype(str))
    classes_original = sorted(le_target.classes_)

# Determine if multi-class or binary
n_classes = len(np.unique(y_train_encoded))
is_multi_class = n_classes > 2

# Train XGBoost model
if is_multi_class:
    model = XGBClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        objective='multi:softprob', # Required for predict_proba in multi-class
        eval_metric='auc',
        verbosity=False,
        random_state=42
    )
else:
    model = XGBClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        objective='binary:logistic',
        eval_metric='auc',
        verbosity=False,
        random_state=42
    )

model.fit(X_train, y_train_encoded)

# Predict probabilities for test set
y_pred_proba = model.predict_proba(X_test)

# Prepare output dataframe with class labels as column names
# For binary classification, XGB returns two columns (0 and 1). We need to map them to the original labels.
# For multi-class, it returns columns in sorted order of classes usually, or based on fit.
# Let's construct the column mapping based on the encoded values vs original labels.

if is_multi_class:
    # The columns in y_pred_proba are likely the encoded class indices (as strings or ints)
    current_cols = y_pred_proba.columns.tolist()
    # Map encoded indices back to original labels
    col_map = {idx: cls for idx, cls in enumerate(classes_original)}
    new_columns = [col_map[int(col)] if isinstance(col, (int, np.integer)) else classes_original[col] for col in current_cols]
    # Ensure order matches sorted unique labels or the specific order required. 
    # Usually "named after the class labels" implies the column name is the label itself.
    # Let's sort the final columns to be consistent with the labels.
    predictions_df = pd.DataFrame(data=y_pred_proba, columns=classes_original, index=test_df.index)
else:
    # Binary case: XGB usually gives [class 0, class 1] or similar based on fit order.
    # We need to align with original labels.
    # If y_train was encoded as 0 and 1, classes_original might be e.g., ['A', 'B']
    # We need to know which probability corresponds to which label.
    # XGBClassifier with binary:logistic returns probability for the positive class (encoded as 1) in the last column? 
    # Actually, it returns [P(neg), P(pos)] usually if labels are 0/1.
    # Let's create a mapping dict based on the fitted model or simply rely on the fact that 
    # if we encoded with LabelEncoder, 0 is the first unique value found, 1 is the second.
    # So col 0 -> classes_original[0], col 1 -> classes_original[1]
    predictions_df = pd.DataFrame(data=y_pred_proba, columns=classes_original, index=test_df.index)

# Save to predictions.csv
predictions_df.to_csv('predictions.csv', index=False)

print("Model trained and predictions saved to predictions.csv")
```

**Sent back to the agent:**

````text
Output (exit code 1):
Traceback (most recent call last):
  File "/tmp/agent_tpzx4dk6/work/turn_4.py", line 82, in <module>
    model.fit(X_train, y_train_encoded)
  File "/tmp/agent_tpzx4dk6/tracer/sitecustomize.py", line 109, in traced
    out = original(*args, **kwargs)
          ^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/agent_tpzx4dk6/tracer/sitecustomize.py", line 142, in <lambda>
    wrapper = _wrap(lambda _self, *a, **k: bound(*a, **k), *self.info)
                                           ^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/xgboost/core.py", line 611, in inner_f
    return func(**kwargs)
           ^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/xgboost/sklearn.py", line 1819, in fit
    with self._verbosity_context():
  File "/usr/lib/python3.12/contextlib.py", line 137, in __enter__
    return next(self.gen)
           ^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/xgboost/config.py", line 182, in config_context
    set_config(**new_config)
  File "/tmp/venv/lib/python3.12/site-packages/xgboost/config.py", line 109, in wrap
    return func(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/xgboost/config.py", line 133, in set_config
    _check_call(_LIB.XGBSetGlobalConfig(c_str(config)))
  File "/tmp/venv/lib/python3.12/site-packages/xgboost/_c_api.py", line 192, in _check_call
    raise XGBoostError(py_str(_LIB.XGBGetLastError()))
xgboost._c_api.XGBoostError: Invalid Parameter format for verbosity expect int but value='false'
````

## Turn 5

```python
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings('ignore')

# Load data
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')

# Check for target column
target_col = 'target'
if target_col not in train_df.columns:
    raise ValueError(f"Target column '{target_col}' not found in train.csv")

# Identify feature columns (exclude target)
feature_cols = [col for col in train_df.columns if col != target_col]

X_train = train_df[feature_cols].copy()
y_train = train_df[target_col].copy()
X_test = test_df[feature_cols].copy()

# Encode categorical features and handle missing values numerically
label_encoders = {}
for col in feature_cols:
    le = LabelEncoder()
    # Fit on combined train+test to ensure all labels are known
    fit_data = pd.concat([X_train[col], X_test[col]], axis=0).astype(str)
    le.fit(fit_data)
    X_train[col] = le.transform(X_train[col].astype(str))
    X_test[col] = le.transform(X_test[col].astype(str))
    label_encoders[col] = le

# Handle missing values with -1
for col in feature_cols:
    X_train[col] = pd.to_numeric(X_train[col], errors='coerce')
    X_test[col] = pd.to_numeric(X_test[col], errors='coerce')

X_train[feature_cols] = X_train[feature_cols].fillna(-1)
X_test[feature_cols] = X_test[feature_cols].fillna(-1)

# Encode target if it's not already numeric/integer
if np.issubdtype(y_train.dtype, np.integer):
    y_train_encoded = y_train.values.astype(int)
else:
    le_target = LabelEncoder()
    y_train_encoded = le_target.fit_transform(y_train.astype(str))
    classes_original = sorted(le_target.classes_)

# Determine if multi-class or binary
n_classes = len(np.unique(y_train_encoded))

# Train Gradient Boosting model (robust, no weird config issues like XGBoost)
model = GradientBoostingClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.1,
    random_state=42
)

model.fit(X_train, y_train_encoded)

# Predict probabilities for test set
y_pred_proba = model.predict_proba(X_test)

# Prepare output dataframe with class labels as column names
# GradientBoostingClassifier returns columns in sorted order of the classes if integer encoded? 
# Actually, it returns columns corresponding to the unique values found during fit.
# We need to map them back to the original labels.
# The indices in y_pred_proba.columns correspond to the encoded labels 0, 1, ... n-1.
encoded_labels = np.unique(y_train_encoded) # These are the integers we used

if len(encoded_labels) > 1:
    # Map column index (which is the encoded label value) to original label string/int
    # Since we sorted classes_original, let's assume encoded labels map to indices in that sorted list? 
    # No, LabelEncoder assigns 0 to the smallest lexicographically, etc.
    # So we need to reconstruct the mapping.
    
    # Re-fit or re-use logic: The columns in y_pred_proba are integers corresponding to the encoded values.
    # We created classes_original as sorted(le_target.classes_). 
    # But LabelEncoder assigns 0 to the first element of .classes_ which is already sorted? 
    # No, le.classes_ is sorted by default in sklearn? Actually it returns unique values in order of appearance or sorted?
    # In recent sklearn versions, it's sorted. Let's be safe and rebuild the mapping based on value.
    
    # However, a simpler way: The columns are just the encoded integers. We need to know what integer corresponds to what label.
    # Since we used LabelEncoder, class 0 is le.classes_[0], class 1 is le.classes_[1], etc.
    # So column int i -> classes_original[i] works IF classes_original is exactly le.classes_.
    # But I defined classes_original = sorted(le_target.classes_). If le.classes_ is already sorted, this is fine.
    # Let's assume standard behavior: we want columns named after the original labels.
    
    # Create mapping from encoded int to original string/int label
    col_map = {i: cls for i, cls in enumerate(classes_original)}
    current_cols = y_pred_proba.columns.tolist()
    new_columns = [col_map[int(c)] if isinstance(c, (int, np.integer)) else c for c in current_cols]
    
    # Ensure order is consistent with the labels (usually sorted label names or numeric order)
    # The requirement says "named after the class labels". It doesn't specify sort order, but consistency is key.
    # Let's just use the mapped names.
    
    predictions_df = pd.DataFrame(data=y_pred_proba, columns=new_columns, index=test_df.index)
else:
    # Binary case: usually columns are [0, 1] or similar. Map them to the two original labels.
    classes_original = sorted(classes_original) if len(classes_original) == 2 else list(set(y_train_encoded))
    col_map = {i: cls for i, cls in enumerate(classes_original)}
    current_cols = y_pred_proba.columns.tolist()
    new_columns = [col_map[int(c)] for c in current_cols]
    predictions_df = pd.DataFrame(data=y_pred_proba, columns=new_columns, index=test_df.index)

# Save to predictions.csv
predictions_df.to_csv('predictions.csv', index=False)

print("Model trained and predictions saved to predictions.csv")
```

**Sent back to the agent:**

````text
Output (exit code 1):
Traceback (most recent call last):
  File "/tmp/agent_7adoofsl/work/turn_5.py", line 95, in <module>
    current_cols = y_pred_proba.columns.tolist()
                   ^^^^^^^^^^^^^^^^^^^^
AttributeError: 'numpy.ndarray' object has no attribute 'columns'
````
