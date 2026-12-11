import argparse
import joblib
import pandas as pd
import shap
import numpy as np

# 1. Accept model and sample filenames
parser = argparse.ArgumentParser(
    description="Explain tree model predictions using SHAP"
)

parser.add_argument("--model", default="tree_model.pkl")
parser.add_argument("--sample", default="sample.csv")
parser.add_argument("--top", type=int, default=5)

args = parser.parse_args()

# 2. Load the trained model
model = joblib.load(args.model)

# 3. Load the sample data
sample = pd.read_csv(args.sample)

# 4. Predict the sample
prediction = model.predict(sample)[0]

print("\nSHAP MODEL EXPLANATION")
print("----------------------")

print("\nPredicted Output:", round(float(prediction), 3))

# 5. Create SHAP Tree Explainer
explainer = shap.TreeExplainer(model)

# 6. Calculate SHAP values
shap_values = explainer.shap_values(sample)

# 7. Handle classification and regression outputs
if isinstance(shap_values, list):
    # Older SHAP versions may return a list for classification
    class_index = int(np.argmax(model.predict_proba(sample)[0]))
    values = np.asarray(shap_values[class_index])[0]

elif isinstance(shap_values, shap.Explanation):
    values = np.asarray(shap_values.values)

    if values.ndim == 3:
        class_index = int(np.argmax(model.predict_proba(sample)[0]))
        values = values[0, :, class_index]
    elif values.ndim == 2:
        values = values[0]

else:
    values = np.asarray(shap_values)

    if values.ndim == 3:
        class_index = int(np.argmax(model.predict_proba(sample)[0]))
        values = values[0, :, class_index]
    elif values.ndim == 2:
        values = values[0]

# 8. Create feature contribution table
results = pd.DataFrame({
    "Feature": sample.columns,
    "Feature Value": sample.iloc[0].values,
    "SHAP Value": values
})

results["Importance"] = results["SHAP Value"].abs()

# 9. Sort features by contribution
results = results.sort_values(
    by="Importance",
    ascending=False
)

# 10. Display top contributing features
print("\nTop Contributing Features:")
print(
    results[
        ["Feature", "Feature Value", "SHAP Value"]
    ].head(args.top).to_string(index=False)
)

print("\nExplanation:")
print("Positive SHAP values push the prediction higher.")
print("Negative SHAP values push the prediction lower.")
print("\nSHAP analysis completed successfully!")
