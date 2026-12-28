# t22, Gemma 4 12B, plain, round 2

| | |
|---|---|
| Table | vehicle (OpenML 54), 592 training rows, 18 columns, 4 classes |
| Model behind the final file, from the trace | XGBoost |
| Test score (ROC AUC) | 0.925 |
| Best choice among the default models | TabICL, 0.975 |

The agent got the [plain prompt](../../prompts/list.txt).

## Turn 1

```python
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score
import os

# Load data
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')

# Identify features and target
target_col = 'target'
X = train_df.drop(columns=[target_col])
y = train_df[target_col]

# Handle categorical variables
cat_features = X.select_dtypes(include=['object']).columns.tolist()
for col in cat_features:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    # Apply same encoding to test set
    test_df[col] = test_df[col].astype(str).map(lambda x: le.transform([x])[0] if x in le.classes_ else -1)

# Identify unique classes
classes = np.unique(y)
if len(classes) > 2:
    # Multi-class setup
    y_encoded = LabelEncoder().fit_transform(y)
    num_classes = len(classes)
else:
    y_encoded = y.astype(int)
    num_classes = 2

# Split for internal validation
X_train, X_val, y_train, y_val = train_test_split(X, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42)

# Model Training (XGBoost)
# Using a robust set of hyperparameters for general performance
model = XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric='mlogloss',
    tree_method='hist',
    random_state=42
)

model.fit(X_train, y_train)

# Validation
preds_val = model.predict_proba(X_val)
if len(classes) > 2:
    score = roc_auc_score(y_val, preds_val, multi_class='ovr')
else:
    score = roc_auc_score(y_val, preds_val[:, 1])

print(f"Validation ROC AUC: {score}")

# Final Prediction
test_probs = model.predict_proba(test_df)
# Map probabilities to class labels
# If binary, classes are [0, 1]. If multi, classes are [0, 1, 2...]
# The problem asks for one column per class named after the class labels.
# We need to map the indices back to the original labels.

# Re-encode for output consistency
le_final = LabelEncoder()
le_final.fit(y) # This assumes y was the original labels. 
# Let's fix the logic to ensure we have the correct class names.
# Since y was the original labels, we need to capture them.

# Correcting logic for labels:
# Let's re-run the label encoding logic properly for the output
unique_targets = np.unique(train_df[target_col])
# Sort them to ensure consistent column ordering
unique_targets = sorted(unique_targets)

# The model was trained on y_encoded. 
# If y_encoded is 0, 1, 2... it corresponds to unique_targets[0], [1], [2]...
# However, if it was binary, we need to be careful.

# Let's just use the model's classes_ attribute
# XGBClassifier.classes_ contains the labels in order of the target classes
class_labels = model.classes_
# Note: model.classes_ is usually sorted.

# Create the dataframe
# test_probs shape is (n_samples, n_classes)
prediction_df = pd.DataFrame(test_probs, columns=[str(c) for c in class_labels])

# Rename columns to actual labels if they are not already
# Since we want the labels as names:
final_cols = []
for i, label in enumerate(unique_targets):
    # This assumes the model's output index i corresponds to unique_targets[i]
    # This is true for most sklearn-compatible models.
    final_cols.append(str(label))

# Adjusting prediction_df to have correct labels
# We need to make sure the columns match the order of unique_targets
# because the model's output corresponds to the sorted order of unique labels.
prediction_df.columns = [str(c) for c in unique_targets]

# Save result
prediction_df.to_csv('predictions.csv', index=False)
print("predictions.csv saved.")
```

**Sent back to the agent:**

````text
Output (exit code 0):
Validation ROC AUC: 0.9266390558991398
predictions.csv saved.
````

## Turn 2

DONE
