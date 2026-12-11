import pandas as pd
import joblib

from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor

# 1. Load the Diabetes dataset
dataset = load_diabetes()

X = pd.DataFrame(
    dataset.data,
    columns=dataset.feature_names
)

y = dataset.target

# 2. Train a Random Forest model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X, y)

# 3. Save the trained model
joblib.dump(model, "tree_model.pkl")

# 4. Save one sample for explanation
sample = X.iloc[[0]]
sample.to_csv("sample.csv", index=False)

print("Model trained and saved successfully!")
print("Saved files: tree_model.pkl and sample.csv")
