# t04, Gemma 4 12B, plain, round 2

| | |
|---|---|
| Table | climate-model-simulation-crashes (OpenML 40994), 378 training rows, 18 columns, 2 classes |
| Model behind the final file, from the trace | XGBoost |
| Test score (ROC AUC) | 0.986 |
| Best choice among the default models | TabICL, 0.990 |

The agent got the [plain prompt](../../prompts/list.txt).

## Turn 1

```python
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# Load data
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')

# Identify target and features
target_col = 'target'
X = train_df.drop(columns=[target_col])
y = train_df[target_col]

# Handle categorical features (basic approach)
cat_features = X.select_dtypes(include=['object']).columns.tolist()
for col in cat_features:
    X[col] = X[col].astype('category').cat.codes
    test_df[col] = test_df[col].astype('category').cat.codes

# Encode target labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)
num_classes = len(le.classes_)

# Split for validation
X_train, X_val, y_train, y_val = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)

# Simple preprocessing: Scaling numeric features
numeric_cols = X.select_dtypes(include=[np.number]).columns
scaler = StandardScaler()
X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
X_val[numeric_cols] = scaler.transform(X_val[numeric_cols])

# Model training (XGBoost)
# Using a relatively robust set of hyperparameters for a first pass
model = XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    tree_method='hist',
    device='cpu',
    random_state=42
)

model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

# Validation Score
probs_val = model.predict_proba(X_val)
if num_classes == 2:
    score = roc_auc_score(y_val, probs_val[:, 1])
else:
    score = roc_auc_score(y_val, probs_val, multi_class='ovr')

print(f"Validation ROC AUC: {score}")

# Final Prediction
X_test_scaled = test_df.copy()
X_test_scaled[numeric_cols] = scaler.transform(X_test_scaled[numeric_cols])
test_probs = model.predict_proba(X_test_scaled)

# Save results
output = pd.DataFrame(test_probs, columns=le.classes_)
output.to_csv('predictions.csv', index=False)
print("predictions.csv saved.")
```

**Sent back to the agent:**

````text
Output (exit code 0):
Validation ROC AUC: 0.969047619047619
predictions.csv saved.
````

## Turn 2

```python
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

# Reload data
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')

target_col = 'target'
X = train_df.drop(columns=[target_col])
y = train_df[target_col]

# Handle categorical features
cat_features = X.select_dtypes(include=['object']).columns.tolist()
for col in cat_features:
    X[col] = X[col].astype('category').cat.codes
    test_df[col] = test_df[col].astype('category').cat.codes

# Encode target labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)
num_classes = len(le.classes_)

# Cross-validation to improve stability
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
test_probs = np.zeros((len(test_df), num_classes))

# Train on folds
for train_idx, val_idx in skf.split(X, y_encoded):
    X_train_fold, X_val_fold = X.iloc[train_idx], X.iloc[val_idx]
    y_train_fold, y_val_fold = y_encoded[train_idx], y_encoded[val_idx]
    
    model = XGBClassifier(
        n_estimators=1000,
        max_depth=8,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method='hist',
        random_state=42,
        # Use scale_pos_weight if classes are imbalanced, but for multi-class we'll stick to OVR
    )
    
    model.fit(X_train_fold, y_train_fold)
    test_probs += model.predict_proba(test_df) / skf.n_splits

# Save results
output = pd.DataFrame(test_probs, columns=le.classes_)
output.to_csv('predictions.csv', index=False)
print("Final predictions.csv saved with cross-validated probabilities.")
```

**Sent back to the agent:**

````text
Output (exit code 0):
Final predictions.csv saved with cross-validated probabilities.
````

## Turn 3

DONE
