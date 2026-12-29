hf_readme_text = """---
title: Obesity Risk Prediction
emoji: ⚖️
colorFrom: blue
colorTo: green
sdk: streamlit
app_file: app.py
pinned: false
---

# Multi-Class Prediction of Obesity Risk

Streamlit application and benchmark pipeline for the Kaggle **Multi-Class Prediction of Obesity Risk** competition (`NObeyesdad`, 7 classes).

## Model Benchmark (80/20 Split)

| Rank | Model | Accuracy |
| :--- | :--- | :--- |
| 1 | LightGBM | 0.9056 |
| 2 | CatBoost | 0.9049 |
| 3 | HistGradientBoosting | 0.9039 |
| 4 | XGBoost | 0.9025 |
| 5 | Random Forest | 0.8919 |

- **5-Fold Stratified CV (LightGBM):** `0.9053 ± 0.0049`
- **Submission File:** `submission.csv` (`13,840` rows, `0` missing values, `7` unique classes)
- **Serialized Artifact:** `lgbm_obesity_model.joblib` (`[model, label_encoder, feature_columns]`)

## Usage on Hugging Face Spaces

1. Upload `app.py`, `requirements.txt`, `README.md`, and `lgbm_obesity_model.joblib` to the Space repository root.
2. Upload a preprocessed CSV containing the expected feature columns (optional `id` column).
3. Preview predictions, inspect class distribution, and download `predictions.csv`.

## Conclusion

In this project, we built and evaluated a multi-class classification pipeline for the **Multi-Class Prediction of Obesity Risk** dataset (`NObeyesdad`, 7 classes). Following exploratory data analysis, preprocessing, and feature encoding, we benchmarked five tree-based models on an 80/20 train/test split: **Random Forest** (0.8919), **XGBoost** (0.9025), **HistGradientBoosting** (0.9039), **CatBoost** (0.9049), and **LightGBM** (0.9056).

To verify generalization beyond a single split, we ran 5-fold Stratified Cross-Validation on LightGBM, obtaining a mean accuracy of **0.9053 ± 0.0049**, which confirmed strong consistency without noticeable overfitting. Based on both peak accuracy and training efficiency, **LightGBM** was selected as the final model.

Finally, we generated predictions for the test set, inverse-transformed the encoded labels back to their original class names, and exported `submission.csv` with **13,840 rows**, **7 unique classes**, and **0 missing values**. Class distribution checks showed close alignment between training labels and test predictions, and the model artifacts (classifier, label encoder, and feature order) were serialized into `lgbm_obesity_model.joblib` for reuse.
"""

with open("README.md", "w", encoding="utf-8") as f:
    f.write(hf_readme_text)

print("Updated README.md for Hugging Face Spaces")