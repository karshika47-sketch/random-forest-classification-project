# random-forest-classification-project
# Predictive Classification Using Random Forest Ensembles

This repository contains the Google Colab notebook (`Karshika_R_RandomForest.ipynb`) implementing a Random Forest classification workflow, including exploratory data analysis, preprocessing, model training, and evaluation metrics.

## Project Overview
- **Model:** `RandomForestClassifier` (`n_estimators=100`, `max_depth=10`, `random_state=42`)
- **Train / Test Split:** 80:20 stratified split
- **Feature Scaling:** Skipped, as tree-based models split on monotonic thresholds rather than feature distances

## Workflow
1. **Exploratory Data Analysis (EDA):** Inspected dataset shape, summary statistics, missing/null values, duplicates, feature distributions, and correlations.
2. **Preprocessing:** Checked missing values, encoded categorical features using One-Hot Encoding (`pd.get_dummies`) and target labels (`LabelEncoder`), and split the data 80:20.
3. **Model Development:** Trained a `RandomForestClassifier` on the encoded training set and generated class predictions and probability estimates on the test set.
4. **Evaluation & Visualizations:** Generated a confusion matrix heatmap, precision/recall/F1-score report, ROC-AUC curve, and feature importance bar chart.

## How to Run
1. Open `Karshika_R_RandomForest.ipynb` in Google Colab.
2. Upload your dataset when prompted and run the cells sequentially from top to bottom.
