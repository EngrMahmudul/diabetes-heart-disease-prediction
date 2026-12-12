"""Diabetes & Heart Disease Prediction - Flask app for Vercel.
Logistic Regression trained at startup from data/*.csv (Kaggle/UCI data).
Educational demo only - not a medical diagnosis.
"""
import os
import numpy as np
import pandas as pd
from flask import Flask, render_template, request
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)
BASE = os.path.dirname(os.path.abspath(__file__))

diabetes = pd.read_csv(os.path.join(BASE, "data", "diabetes.csv"))
for col in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
    diabetes[col] = diabetes[col].replace(0, np.nan)
    diabetes[col] = diabetes[col].fillna(diabetes[col].median())
D_COLS = [c for c in diabetes.columns if c != "Outcome"]
d_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
d_model.fit(diabetes[D_COLS], diabetes["Outcome"])

heart = pd.read_csv(os.path.join(BASE, "data", "heart.csv"))
H_COLS = [c for c in heart.columns if c != "target"]
h_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
h_model.fit(heart[H_COLS], heart["target"])


def risk(prob):
    pct = round(float(prob) * 100, 1)
    level = "Low Risk" if pct < 30 else "Moderate Risk" if pct < 60 else "High Risk"
    return pct, level


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        kind = request.form.get("kind")
        if kind == "diabetes":
            vals = [float(request.form[c]) for c in D_COLS]
            prob = d_model.predict_proba([vals])[0, 1]
            pct, level = risk(prob)
            result = {"title": "Diabetes Risk", "pct": pct, "level": level}
        elif kind == "heart":
            vals = [float(request.form[c]) for c in H_COLS]
            prob = h_model.predict_proba([vals])[0, 1]
            pct, level = risk(prob)
            result = {"title": "Heart Disease Risk", "pct": pct, "level": level}
    return render_template("index.html", result=result)


if __name__ == "__main__":
    app.run(debug=True)
