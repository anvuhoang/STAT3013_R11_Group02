"""Scoring logic of the demo app, kept apart from the user interface so it can be tested.

A "profile" is a dict that uses the coding of data/processed/data_clean.csv
(see notebooks/data_preprocessing.ipynb), plus `Race` as White, Black, Hispanic,
Multiracial or Other.
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_processing import RACE_COLS  # noqa: E402
from src.ml_xai_pipeline import compute_shap  # noqa: E402
from src.regression_tools import (GROUPS, calculate_stroke_risk, nomogram_points,  # noqa: E402
                                  profile_to_design)

RACE_COLUMN = {"White": "RaceEthnicityCategory_White_only_Non_Hispanic",
               "Black": None,  # omitted category of the one-hot coding
               "Hispanic": "RaceEthnicityCategory_Hispanic",
               "Multiracial": "RaceEthnicityCategory_Multiracial_Non_Hispanic",
               "Other": "RaceEthnicityCategory_Other_race_only_Non_Hispanic"}

LABELS = {"AgeCategory": "Age group", "Sex": "Sex", "Race": "Race / ethnicity",
          "GeneralHealth": "General health", "HadHeartAttack": "Heart attack",
          "SmokerStatus": "Smoking", "HadDiabetes": "Diabetes",
          "HadDepressiveDisorder": "Depressive disorder", "HadAngina": "Angina",
          "AlcoholDrinkers": "Alcohol use", "HadAsthma": "Asthma",
          "PhysicalHealthDays": "Unhealthy physical days", "HadKidneyDisease": "Kidney disease",
          "HadCOPD": "COPD", "PhysicalActivities": "Physical activity", "BMI": "BMI",
          "SleepHours": "Sleep hours", "MentalHealthDays": "Unhealthy mental days",
          "ECigaretteUsage": "E-cigarette use", "HadArthritis": "Arthritis",
          "HadSkinCancer": "Skin cancer", "HighBloodPressure": "Hypertension proxy",
          "RaceEthnicityCategory_Hispanic": "Race: Hispanic",
          "RaceEthnicityCategory_Multiracial_Non_Hispanic": "Race: Multiracial",
          "RaceEthnicityCategory_Other_race_only_Non_Hispanic": "Race: Other",
          "RaceEthnicityCategory_White_only_Non_Hispanic": "Race: White"}


def load_bundles():
    """(logistic bundle, tuned LightGBM bundle) saved by the notebooks."""
    return (joblib.load(ROOT / "models" / "logit_final.pkl"),
            joblib.load(ROOT / "models" / "stroke_model_bundle.pkl"))


def hypertension_proxy(profile):
    """The rule of notebooks/data_preprocessing.ipynb. It is not a blood-pressure measurement."""
    if profile["HadHeartAttack"] or profile["HadAngina"] or profile["HadKidneyDisease"]:
        return 1
    if profile["AgeCategory"] >= 6 and profile["BMI"] >= 28.0:
        if profile["HadDiabetes"] or profile["SmokerStatus"] >= 2:
            return 1
    if profile["AgeCategory"] >= 9 and profile["BMI"] >= 30.0:
        return 1
    return 0


def model_row(profile, features):
    """One-row table in the column order the LightGBM model was trained on."""
    row = dict(profile)
    chosen = RACE_COLUMN[profile["Race"]]
    for column in RACE_COLS:
        row[column] = int(column == chosen)
    row["HighBloodPressure"] = hypertension_proxy(profile)
    return pd.DataFrame([row])[list(features)]


def logistic_result(profile, bundle):
    """Probability, screening flag and odds ratios from the final logistic model."""
    return calculate_stroke_risk(profile, bundle)


def _lowest_log_odds(variable, beta):
    """Smallest log-odds contribution a variable can have (the level worth 0 points)."""
    columns = GROUPS[variable]
    if variable == "AgeCategory":
        return min(beta[columns[0]] * band for band in range(13))
    if variable == "PhysicalHealthDays":
        return min(0.0, beta[columns[0]] * 30)
    return min([0.0] + [beta[c] for c in columns])  # reference level and every other level


def nomogram_total(profile, bundle):
    """Points per variable on the nomogram of the report, and their total."""
    beta = bundle["model"].params
    # Only the 0-30 range of the unhealthy days changes the drawn axes; the rest is yes/no
    reference = pd.DataFrame({v: [0.0, 1.0] for v in bundle["variables"]})
    reference["PhysicalHealthDays"] = [0.0, 30.0]
    _, scale, _ = nomogram_points(bundle["model"], bundle["variables"], reference)
    design = profile_to_design(profile, bundle["features"]).iloc[0]
    points = pd.Series({v: (sum(beta[c] * design[c] for c in GROUPS[v]) - _lowest_log_odds(v, beta)) * scale
                        for v in bundle["variables"]}, dtype=float)
    return points, float(points.sum())


def lightgbm_result(profile, bundle):
    """Raw score, calibrated probability, screening flag and TreeSHAP values."""
    row = model_row(profile, bundle["features"])
    score = float(bundle["model"].predict_proba(row)[0, 1])
    probability = float(bundle["calibrator"].predict(np.array([score]))[0])
    _, values = compute_shap(bundle["model"], row)
    shap_values = pd.Series(values[0], index=row.columns)
    shap_values = shap_values.reindex(shap_values.abs().sort_values(ascending=False).index)
    return {"score": score, "probability": probability, "threshold": float(bundle["threshold"]),
            "above_threshold": bool(score >= bundle["threshold"]), "shap": shap_values}
