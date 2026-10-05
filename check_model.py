import joblib
import numpy as np


MODEL_FILE = "parking_model.pkl"


print("=" * 60)
print("CHECKING PARKING MODEL")
print("=" * 60)

model = joblib.load(MODEL_FILE)

print("Model type:")
print(type(model))

print()
print("Model parameters:")

if hasattr(model, "get_params"):
    print(model.get_params())

print()
print("Number of features expected:")

if hasattr(model, "n_features_in_"):
    print(model.n_features_in_)
else:
    print("Not available")

print()
print("Feature names:")

if hasattr(model, "feature_names_in_"):
    print(model.feature_names_in_)
else:
    print("Model does not contain feature names")

print("=" * 60)