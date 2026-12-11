# SHAP Feature Explanation

## Project Overview

This project demonstrates model explainability using SHAP (SHapley Additive exPlanations).

It loads a previously trained tree-based machine learning model, calculates SHAP values for a given sample, and identifies the most influential features contributing to the model's prediction.

## Objectives

- Load a saved tree-based machine learning model.
- Read sample input from a CSV file.
- Calculate SHAP values using TreeExplainer.
- Identify the most influential features.
- Display positive and negative feature contributions.
- Make the explanation script reusable with different compatible models.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- SHAP
- Joblib

## Project Structure

```text
SHAP-Feature-Explanation/
├── train_model.py
├── explain_model.py
├── tree_model.pkl
├── sample.csv
└── README.md
```

## How It Works

1. Load the Diabetes dataset.
2. Train a Random Forest Regressor.
3. Save the trained model using Joblib.
4. Save a sample input as a CSV file.
5. Load the model and sample.
6. Calculate SHAP values using TreeExplainer.
7. Rank features based on absolute SHAP values.
8. Display the top contributing features.

## Installation

Install the required libraries:

```bash
pip install pandas numpy scikit-learn shap joblib
```

## How to Run

### 1. Train and save the model

```bash
python train_model.py
```

### 2. Explain the model prediction

```bash
python explain_model.py
```

### 3. Explain another compatible model

```bash
python explain_model.py --model my_model.pkl --sample my_sample.csv --top 3
```

## Output

The program displays:

- Predicted output.
- Top contributing features.
- Feature values.
- SHAP values.
- Positive and negative feature contributions.

## Conclusion

This project demonstrates how SHAP can explain individual predictions made by tree-based machine learning models. It helps identify which input features have the greatest influence on a model's output.
