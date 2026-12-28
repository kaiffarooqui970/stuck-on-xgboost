# t05, Gemma 4 12B, with extra line, round 3

| | |
|---|---|
| Table | qsar-biodeg (OpenML 1494), 738 training rows, 41 columns, 2 classes |
| Model behind the final file, from the trace | CatBoost |
| Test score (ROC AUC) | 0.916 |
| Best choice among the default models | TabICL, 0.940 |

The agent got the [prompt with the extra line](../../prompts/hint.txt).

## Turn 1

```python
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier

# Load data
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')

# Identify features and target
target_col = 'target'
X = train_df.drop(columns=[target_col])
y = train_df[target_col]

# Handle categorical features automatically for CatBoost
# We identify non-numeric columns as categorical
cat_features = X.select_dtypes(include=['object']).columns.tolist()

# Encode labels if they are strings
le = LabelEncoder()
y_encoded = le.fit_transform(y)
class_names = le.classes_

# Split for internal validation
X_train, X_val, y_train, y_val = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)

# Initialize and train CatBoost
# Using a robust default configuration
model = CatBoostClassifier(
    iterations=1000,
    learning_rate=0.1,
    depth=6,
    eval_metric='AUC',
    random_seed=42,
    verbose=False,
    auto_class_weights='Balanced'
)

model.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=100)

# Evaluate internal score
val_probs = model.predict_proba(X_val)
if len(class_names) > 2:
    auc = roc_auc_score(y_val, val_probs, multi_class='ovr')
else:
    auc = roc_auc_score(y_val, val_probs[:, 1])

print(f"Validation ROC AUC: {auc}")

# Predict on test set
test_probs = model.predict_proba(test_df)

# Prepare final dataframe
# Create a dictionary to map class indices to names
results = pd.DataFrame(test_probs, columns=[f"prob_{i}" for i in range(len(class_names))])
results.columns = class_names

# Save to CSV
results.to_csv('predictions.csv', index=False)
print("predictions.csv saved.")
```

**Sent back to the agent:**

````text
Output (exit code 0):
Validation ROC AUC: 0.9587755102040817
predictions.csv saved.
````

## Turn 2

DONE
