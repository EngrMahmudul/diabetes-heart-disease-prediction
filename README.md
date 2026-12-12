# Diabetes & Heart Disease Prediction

Live app (Vercel): https://diabetes-heart-disease-prediction.vercel.app/

Kaggle notebook: https://www.kaggle.com/code/mahmudul109/diabetes-heart-disease-prediction

Posit Cloud RStudio project: https://posit.cloud/content/13533626

## What this project does
Predicts diabetes risk and heart disease risk from health inputs using Logistic Regression trained on the Pima Indians Diabetes dataset (768 rows, data/diabetes.csv) and the Cleveland Heart Disease dataset (297 rows, data/heart.csv). Educational demo only - not a medical diagnosis.

## Results (Kaggle notebook)
- Diabetes: Logistic Regression accuracy 0.7078, Random Forest 0.7338
- Heart: Logistic Regression accuracy 0.8333, Random Forest 0.8667
- Example: Diabetes risk 43.8%, Heart disease risk 97.4%

## Live app example results
- Diabetes defaults: 42.4% Moderate Risk
- Heart defaults: 97.9% High Risk

## Structure
- app.py + templates/index.html + api/index.py - Flask web app deployed on Vercel
- app.R - R Shiny version (run in RStudio / Posit Cloud)
- kaggle/diabetes_heart_disease_prediction.ipynb - Kaggle notebook
- data/ - diabetes.csv and heart.csv

## Run locally
pip install -r requirements.txt
python app.py
