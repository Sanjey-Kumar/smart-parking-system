import joblib
import numpy as np
import pandas as pd

MODEL_FILE = "parking_model.pkl"

model = joblib.load(MODEL_FILE)

print("=" * 60)
print("DEEP MODEL DIAGNOSTIC")
print("=" * 60)

print("\nModel:")
print(type(model))

print("\nNumber of trees:")
print(model.n_estimators)

print("\nNumber of features:")
print(model.n_features_in_)

print("\nFeature names:")
print(model.feature_names_in_)

# ---------------------------------------------------------
# INSPECT EACH TREE'S PREDICTION
# ---------------------------------------------------------

# Your current 30-feature row from the terminal
X = pd.DataFrame([[
    9,
    7,
    30,
    8,
    0.707107,
    -0.707107,
    -2.449294e-16,
    1.0,
    1,
    3.0,
    3.0,
    3.0,
    3.0,
    2.333333,
    3.5,
    5.25,
    1.378405,
    2.0,
    5.0,
    0.0,
    0.0,
    0.0,
    6.0,
    2.0,
    3.1,
    3.0,
    0.0,
    5.0,
    30,
    -0.1
]], columns=model.feature_names_in_)

print("\nInput:")
print(X.to_string(index=False))

# ---------------------------------------------------------
# MODEL PREDICTION
# ---------------------------------------------------------

prediction = model.predict(X)[0]

print("\nModel prediction:")
print(prediction)

# ---------------------------------------------------------
# TREE PREDICTIONS
# ---------------------------------------------------------

tree_predictions = np.array([
    tree.predict(X)[0]
    for tree in model.estimators_
])

print("\nTree prediction statistics:")
print("Minimum :", tree_predictions.min())
print("Maximum :", tree_predictions.max())
print("Mean    :", tree_predictions.mean())
print("Median  :", np.median(tree_predictions))

print("\nNegative tree predictions:")
print(np.sum(tree_predictions < 0))

print("\nFirst 30 tree predictions:")
print(tree_predictions[:30])

# ---------------------------------------------------------
# CHECK TREE LEAF VALUES
# ---------------------------------------------------------

print("\nChecking leaf values...")

negative_leaf_values = []

for tree_index, tree in enumerate(model.estimators_):

    leaf_id = tree.apply(X)[0]

    value = tree.tree_.value[leaf_id][0][0]

    if value < 0:
        negative_leaf_values.append(
            (tree_index, leaf_id, value)
        )

print(
    "Negative leaf values:",
    len(negative_leaf_values)
)

if negative_leaf_values:

    print("\nExamples:")
    for item in negative_leaf_values[:20]:
        print(item)

print("=" * 60)