import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, 
                             precision_score, recall_score, f1_score, roc_auc_score)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

def apply_smote(X_train, y_train, random_state=42):
    """Applying SMOTE to balance the minority stroke class."""
    smote = SMOTE(random_state=random_state)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    print(f"[*] Class distribution before SMOTE: {np.bincount(y_train)} | After SMOTE: {np.bincount(y_res)}")
    return X_res, y_res

def get_candidate_models():
    """Initialize 5 candidate classifiers for clinical benchmarking."""
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
        'XGBoost': XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42, eval_metric='logloss'),
        'LightGBM': LGBMClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42, verbose=-1),
        'CatBoost': CatBoostClassifier(iterations=150, depth=6, learning_rate=0.1, verbose=0, random_state=42)
    }
    return models

def evaluate_model(model, X_test, y_test):
    """Compute comprehensive clinical evaluation metrics"""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred
    
    return {
        'Accuracy': np.round(accuracy_score(y_test, y_pred), 4),
        'Balanced_Acc': np.round(balanced_accuracy_score(y_test, y_pred), 4),
        'Precision': np.round(precision_score(y_test, y_pred, zero_division=0), 4),
        'Recall (Sensitivity)': np.round(recall_score(y_test, y_pred), 4),
        'F1-Score': np.round(f1_score(y_test, y_pred), 4),
        'ROC-AUC': np.round(roc_auc_score(y_test, y_prob), 4)
    }
