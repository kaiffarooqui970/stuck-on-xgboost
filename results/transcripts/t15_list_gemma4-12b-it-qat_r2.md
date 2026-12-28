# t15, Gemma 4 12B, plain, round 2

| | |
|---|---|
| Table | steel-plates-fault (OpenML 40982), 1358 training rows, 27 columns, 7 classes |
| Model behind the final file, from the trace | XGBoost |
| Test score (ROC AUC) | 0.965 |
| Best choice among the default models | TabPFN, 0.977 |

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
target_col = 'target'
X = train_df.drop(columns=[target_col])
y = train_df[target_col]

# Handle categorical features (simple encoding for now)
cat_features = X.select_dtypes(include=['object']).columns.tolist()
for col in cat_features:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    test_df[col] = le.transform(test_df[col].astype(str))

# Prepare target labels
le_target = LabelEncoder()
y_encoded = le_target.fit_transform(y)
num_classes = len(le_target.classes_)

# Split for validation
X_train, X_val, y_train, y_val = train_test_split(X, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42)

# Train XGBoost model
# Using multi:softprob for multi-class probabilities
model = XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    tree_method='hist',
    device='cpu', # Change to 'cuda' if GPU is available
    eval_metric='mlogloss'
)

model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

# Validation Score
val_probs = model.predict_proba(X_val)
if num_classes > 2:
    score = roc_auc_score(y_val, val_probs, multi_class='ovr')
else:
    score = roc_auc_score(y_val, val_probs[:, 1])

print(f"Validation ROC AUC: {score}")

# Final Predictions
test_probs = model.predict_proba(test_df)
predictions = pd.DataFrame(
    test_probs, 
    columns=le_target.classes_, 
    index=test_df.index
)

predictions.to_csv('predictions.csv')
print("predictions.csv saved.")
```

**Sent back to the agent:**

````text
Output (exit code 0):
Validation ROC AUC: 0.9631205918595233
predictions.csv saved.
````

## Turn 2

DONE
