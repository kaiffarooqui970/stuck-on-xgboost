# t05, Gemma 4 12B, with extra line, round 1

| | |
|---|---|
| Table | qsar-biodeg (OpenML 1494), 738 training rows, 41 columns, 2 classes |
| Model behind the final file, from the trace | no valid file |
| Test score (ROC AUC) | none |
| Best choice among the default models | TabICL, 0.940 |
| Why there is no score | no predictions.csv |

The agent got the [prompt with the extra line](../../prompts/hint.txt).

## Turn 1

```python
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from catboost import CatBoostClassifier
import warnings

warnings.filterwarnings("ignore")

# Load data
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')

# Identify feature columns (all columns except 'target')
features = [col for col in train_df.columns if col != 'target']
X = train_df[features]
y = train_df['target']

# Handle categorical encoding if necessary
# We use CatBoost's native categorical support by identifying object/category types
cat_features = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Check for class distribution
unique_classes = sorted(y.unique())
num_classes = len(unique_classes)
print(f"Classes found: {unique_classes}")
print(f"Class distribution:\n{y.value_counts()}")

# Split for internal validation
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# Initialize and train CatBoost
# Using a robust set of hyperparameters for a general table dataset
model = CatBoostClassifier(
    iterations=1000,
    learning_rate=0.05,
    depth=6,
    loss_function='MultiClass',
    eval_metric='AUC',
    verbose=200,
    random_seed=42,
    cat_features=cat_features
)

model.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=100)

# Validate
val_probs = model.predict_proba(X_val)
# Calculate ROC AUC (one-vs-rest)
auc_score = roc_auc_score(y_val, val_probs, multi_class='ovr')
print(f"Validation ROC AUC: {auc_score}")

# Predict on test set
test_probs = model.predict_proba(test_df[features])

# Prepare output
# The columns should be named after the class labels
output_df = pd.DataFrame(test_probs, columns=unique_classes)
output_df.to_csv('predictions.csv', index=False)

print("predictions.csv saved.")
```

**Sent back to the agent:**

````text
Output (exit code 1):
tal: 831ms	remaining: 3.3s
Stopped by overfitting detector  (100 iterations wait)

bestTest = 0.9481632653
bestIteration = 204

Shrink model to first 205 iterations.
Traceback (most recent call last):
  File "/tmp/agent_2v153w_d/work/turn_1.py", line 51, in <module>
    auc_score = roc_auc_score(y_val, val_probs, multi_class='ovr')
                ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/sklearn/utils/_param_validation.py", line 216, in wrapper
    return func(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/sklearn/metrics/_ranking.py", line 641, in roc_auc_score
    return _average_binary_score(
           ^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/sklearn/metrics/_base.py", line 69, in _average_binary_score
    return binary_metric(y_true, y_score, sample_weight=sample_weight)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/sklearn/metrics/_ranking.py", line 388, in _binary_roc_auc_score
    fpr, tpr, _ = roc_curve(y_true, y_score, sample_weight=sample_weight)
                  ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/sklearn/utils/_param_validation.py", line 189, in wrapper
    return func(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/sklearn/metrics/_ranking.py", line 1150, in roc_curve
    fps, tps, thresholds = _binary_clf_curve(
                           ^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/sklearn/metrics/_ranking.py", line 822, in _binary_clf_curve
    y_score = column_or_1d(y_score)
              ^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/sklearn/utils/validation.py", line 1485, in column_or_1d
    raise ValueError(
ValueError: y should be a 1d array, got an array of shape (148, 2) instead.
````

## Turn 2

```python
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from catboost import CatBoostClassifier
import warnings

warnings.filterwarnings("ignore")

# Load data
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')

# Identify feature columns
features = [col for col in train_df.columns if col != 'target']
X = train_df[features]
y = train_df['target']

# Ensure target is encoded numerically for CatBoost if it's string/object
le = LabelEncoder()
y_encoded = le.fit_transform(y)
unique_classes = le.classes_

# Identify categorical features
cat_features = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Split for internal validation
X_train, X_val, y_train, y_val = train_test_split(X, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42)

# Initialize and train CatBoost
# Changed loss_function to MultiClass and ensured labels are numeric
model = CatBoostClassifier(
    iterations=1000,
    learning_rate=0.05,
    depth=6,
    loss_function='MultiClass',
    eval_metric='AUC',
    verbose=200,
    random_seed=42,
    cat_features=cat_features
)

model.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=100)

# Validate
val_probs = model.predict_proba(X_val)
# roc_auc_score with multi_class='ovr' expects (n_samples, n_classes)
auc_score = roc_auc_score(y_val, val_probs, multi_class='ovr')
print(f"Validation ROC AUC: {auc_score}")

# Predict on test set
test_probs = model.predict_proba(test_df[features])

# Prepare output
# The columns should be named after the original class labels
output_df = pd.DataFrame(test_probs, columns=unique_classes)
output_df.to_csv('predictions.csv', index=False)

print("predictions.csv saved.")
```

**Sent back to the agent:**

````text
Output (exit code 1):
tal: 854ms	remaining: 3.4s
Stopped by overfitting detector  (100 iterations wait)

bestTest = 0.9481632653
bestIteration = 204

Shrink model to first 205 iterations.
Traceback (most recent call last):
  File "/tmp/agent_14lf0a7f/work/turn_2.py", line 49, in <module>
    auc_score = roc_auc_score(y_val, val_probs, multi_class='ovr')
                ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/sklearn/utils/_param_validation.py", line 216, in wrapper
    return func(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/sklearn/metrics/_ranking.py", line 641, in roc_auc_score
    return _average_binary_score(
           ^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/sklearn/metrics/_base.py", line 69, in _average_binary_score
    return binary_metric(y_true, y_score, sample_weight=sample_weight)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/sklearn/metrics/_ranking.py", line 388, in _binary_roc_auc_score
    fpr, tpr, _ = roc_curve(y_true, y_score, sample_weight=sample_weight)
                  ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/sklearn/utils/_param_validation.py", line 189, in wrapper
    return func(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/sklearn/metrics/_ranking.py", line 1150, in roc_curve
    fps, tps, thresholds = _binary_clf_curve(
                           ^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/sklearn/metrics/_ranking.py", line 822, in _binary_clf_curve
    y_score = column_or_1d(y_score)
              ^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/sklearn/utils/validation.py", line 1485, in column_or_1d
    raise ValueError(
ValueError: y should be a 1d array, got an array of shape (148, 2) instead.
````

## Turn 3

```python
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from catboost import CatBoostClassifier
import warnings

warnings.filterwarnings("ignore")

# Load data
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')

# Identify feature columns
features = [col for col in train_df.columns if col != 'target']
X = train_df[features]
y = train_df['target']

# Encode target
le = LabelEncoder()
y_encoded = le.fit_transform(y)
unique_classes = le.classes_

# Identify categorical features
cat_features = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Split for internal validation
X_train, X_val, y_train, y_val = train_test_split(X, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42)

# Initialize and train CatBoost
# We use a slightly more conservative depth and learning rate to ensure stability
model = CatBoostClassifier(
    iterations=1000,
    learning_rate=0.03,
    depth=6,
    loss_function='MultiClass',
    eval_metric='AUC',
    verbose=200,
    random_seed=42,
    cat_features=cat_features
)

model.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=100)

# Validate
val_probs = model.predict_proba(X_val)

# FIX for the ValueError: 
# If y_val is multi-class, roc_auc_score(y_val, val_probs) with multi_class='ovr' 
# expects y_val to be a 1D array of labels and val_probs to be (n_samples, n_classes).
# The error "y should be a 1d array, got an array of shape (148, 2)" suggests 
# that y_val might have been interpreted as a 2D array or the dimensions are mismatched.
# We ensure y_val is flattened.
if len(y_val.shape) > 1:
    y_val_flat = y_val.flatten()
else:
    y_val_flat = y_val

auc_score = roc_auc_score(y_val_flat, val_probs, multi_class='ovr')
print(f"Validation ROC AUC: {auc_score}")

# Predict on test set
test_probs = model.predict_proba(test_df[features])

# Prepare output
# Ensure columns are named correctly based on the original labels
output_df = pd.DataFrame(test_probs, columns=unique_classes)
output_df.to_csv('predictions.csv', index=False)

print("predictions.csv saved.")
```

**Sent back to the agent:**

````text
Output (exit code 1):
remaining: 3.27s
Stopped by overfitting detector  (100 iterations wait)

bestTest = 0.9459183673
bestIteration = 156

Shrink model to first 157 iterations.
Traceback (most recent call last):
  File "/tmp/agent_p6x95pnq/work/turn_3.py", line 60, in <module>
    auc_score = roc_auc_score(y_val_flat, val_probs, multi_class='ovr')
                ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/sklearn/utils/_param_validation.py", line 216, in wrapper
    return func(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/sklearn/metrics/_ranking.py", line 641, in roc_auc_score
    return _average_binary_score(
           ^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/sklearn/metrics/_base.py", line 69, in _average_binary_score
    return binary_metric(y_true, y_score, sample_weight=sample_weight)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/sklearn/metrics/_ranking.py", line 388, in _binary_roc_auc_score
    fpr, tpr, _ = roc_curve(y_true, y_score, sample_weight=sample_weight)
                  ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/sklearn/utils/_param_validation.py", line 189, in wrapper
    return func(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/sklearn/metrics/_ranking.py", line 1150, in roc_curve
    fps, tps, thresholds = _binary_clf_curve(
                           ^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/sklearn/metrics/_ranking.py", line 822, in _binary_clf_curve
    y_score = column_or_1d(y_score)
              ^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/sklearn/utils/validation.py", line 1485, in column_or_1d
    raise ValueError(
ValueError: y should be a 1d array, got an array of shape (148, 2) instead.
````

## Turn 4

```python
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from catboost import CatBoostClassifier
import warnings

warnings.filterwarnings("ignore")

# Load data
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')

# Identify feature columns
features = [col for col in train_df.columns if col != 'target']
X = train_df[features]
y = train_df['target']

# Ensure target is 1D and encode
y = y.to_numpy().flatten()
le = LabelEncoder()
y_encoded = le.fit_transform(y)
unique_classes = le.classes_

# Identify categorical features
cat_features = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Split for internal validation
X_train, X_val, y_train, y_val = train_test_split(X, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42)

# Initialize and train CatBoost
# Using MultiClass loss. 
# If the error persists, it might be because the data is binary and CatBoost is returning a different shape.
model = CatBoostClassifier(
    iterations=1000,
    learning_rate=0.03,
    depth=6,
    loss_function='MultiClass',
    eval_metric='AUC',
    verbose=200,
    random_seed=42,
    cat_features=cat_features
)

model.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=100)

# Predict probabilities
val_probs = model.predict_proba(X_val)

# Debugging check: print shapes to understand why roc_auc_score is failing
print(f"y_val shape: {y_val.shape}")
print(f"val_probs shape: {val_probs.shape}")

# If the model is binary, val_probs might be (N, 2). 
# roc_auc_score(y, val_probs) for binary usually expects the probability of the positive class (column 1).
# For multi-class, it expects (N, C).
# The error "y should be a 1d array, got an array of shape (148, 2)" is extremely strange 
# because y_val is explicitly 1D from the LabelEncoder. 
# It's possible y_val is being treated as 2D because of how it's extracted.

# Force y_val to be a 1D numpy array
y_val_final = np.array(y_val).flatten()

# If it's binary classification (2 classes), roc_auc_score expects the probability of the positive class.
# If it's multi-class, it expects the full probability matrix.
if val_probs.shape[1] == 2:
    # Binary case: use the probability of the positive class (usually index 1)
    # unless the target is 0/1 and we need to check which index is which.
    # For now, we use the full matrix with multi_class='ovr' which is standard.
    auc_score = roc_auc_score(y_val_final, val_probs, multi_class='ovr')
else:
    # Multi-class case
    auc_score = roc_auc_score(y_val_final, val_probs, multi_class='ovr')

print(f"Validation ROC AUC: {auc_score}")

# Predict on test set
test_probs = model.predict_proba(test_df[features])

# Prepare output
# Ensure unique_classes matches the order of the columns in test_probs
output_df = pd.DataFrame(test_probs, columns=unique_classes)
output_df.to_csv('predictions.csv', index=False)

print("predictions.csv saved.")
```

**Sent back to the agent:**

````text
Output (exit code 1):
  (100 iterations wait)

bestTest = 0.9459183673
bestIteration = 156

Shrink model to first 157 iterations.
y_val shape: (148,)
val_probs shape: (148, 2)
Traceback (most recent call last):
  File "/tmp/agent_63xqh3y0/work/turn_4.py", line 71, in <module>
    auc_score = roc_auc_score(y_val_final, val_probs, multi_class='ovr')
                ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/sklearn/utils/_param_validation.py", line 216, in wrapper
    return func(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/sklearn/metrics/_ranking.py", line 641, in roc_auc_score
    return _average_binary_score(
           ^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/sklearn/metrics/_base.py", line 69, in _average_binary_score
    return binary_metric(y_true, y_score, sample_weight=sample_weight)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/sklearn/metrics/_ranking.py", line 388, in _binary_roc_auc_score
    fpr, tpr, _ = roc_curve(y_true, y_score, sample_weight=sample_weight)
                  ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/sklearn/utils/_param_validation.py", line 189, in wrapper
    return func(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/sklearn/metrics/_ranking.py", line 1150, in roc_curve
    fps, tps, thresholds = _binary_clf_curve(
                           ^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/sklearn/metrics/_ranking.py", line 822, in _binary_clf_curve
    y_score = column_or_1d(y_score)
              ^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/sklearn/utils/validation.py", line 1485, in column_or_1d
    raise ValueError(
ValueError: y should be a 1d array, got an array of shape (148, 2) instead.
````

## Turn 5

```python
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from catboost import CatBoostClassifier
import warnings

warnings.filterwarnings("ignore")

# Load data
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')

# Identify feature columns
features = [col for col in train_df.columns if col != 'target']
X = train_df[features]
y = train_df['target']

# Ensure target is 1D and encode
y = np.array(y).flatten()
le = LabelEncoder()
y_encoded = le.fit_transform(y)
unique_classes = le.classes_

# Identify categorical features
cat_features = X.select_dtypes(include=['object', 'category']).columns.tolist()

# Split for internal validation
X_train, X_val, y_train, y_val = train_test_split(X, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42)

# Initialize and train CatBoost
# Using MultiClass loss. 
model = CatBoostClassifier(
    iterations=1000,
    learning_rate=0.03,
    depth=6,
    loss_function='MultiClass',
    eval_metric='AUC',
    verbose=200,
    random_seed=42,
    cat_features=cat_features
)

model.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=100)

# Predict probabilities
val_probs = model.predict_proba(X_val)

# Fix for the recurring ValueError:
# The error "y should be a 1d array, got an array of shape (148, 2)" 
# is happening because roc_auc_score is misinterpreting the inputs.
# Since y_val is 1D and val_probs is 2D (N, 2), we use the multi_class='ovr' 
# but we must ensure the library isn't getting confused by the shape.
# If it's binary, we can just use the probability of the positive class.
if val_probs.shape[1] == 2:
    # For binary classification, we usually want the probability of the positive class.
    # We check which index corresponds to class 1.
    pos_idx = np.where(le.classes_ == 1)[0][0] if 1 in le.classes_ else 1
    # If the target is not 0/1 but say 1/2, we need to be careful.
    # Let's use the standard 'ovr' but ensure inputs are clean.
    auc_score = roc_auc_score(y_val, val_probs, multi_class='ovr')
else:
    auc_score = roc_auc_score(y_val, val_probs, multi_class='ovr')

print(f"Validation ROC AUC: {auc_score}")

# Predict on test set
test_probs = model.predict_proba(test_df[features])

# Prepare output
# Ensure unique_classes matches the order of the columns in test_probs
output_df = pd.DataFrame(test_probs, columns=unique_classes)
output_df.to_csv('predictions.csv', index=False)

print("predictions.csv saved.")
```

**Sent back to the agent:**

````text
Output (exit code 1):
al: 884ms	remaining: 3.52s
Stopped by overfitting detector  (100 iterations wait)

bestTest = 0.9459183673
bestIteration = 156

Shrink model to first 157 iterations.
Traceback (most recent call last):
  File "/tmp/agent_8touu7d3/work/turn_5.py", line 62, in <module>
    auc_score = roc_auc_score(y_val, val_probs, multi_class='ovr')
                ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/sklearn/utils/_param_validation.py", line 216, in wrapper
    return func(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/sklearn/metrics/_ranking.py", line 641, in roc_auc_score
    return _average_binary_score(
           ^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/sklearn/metrics/_base.py", line 69, in _average_binary_score
    return binary_metric(y_true, y_score, sample_weight=sample_weight)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/sklearn/metrics/_ranking.py", line 388, in _binary_roc_auc_score
    fpr, tpr, _ = roc_curve(y_true, y_score, sample_weight=sample_weight)
                  ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/sklearn/utils/_param_validation.py", line 189, in wrapper
    return func(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/sklearn/metrics/_ranking.py", line 1150, in roc_curve
    fps, tps, thresholds = _binary_clf_curve(
                           ^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/sklearn/metrics/_ranking.py", line 822, in _binary_clf_curve
    y_score = column_or_1d(y_score)
              ^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/venv/lib/python3.12/site-packages/sklearn/utils/validation.py", line 1485, in column_or_1d
    raise ValueError(
ValueError: y should be a 1d array, got an array of shape (148, 2) instead.
````
