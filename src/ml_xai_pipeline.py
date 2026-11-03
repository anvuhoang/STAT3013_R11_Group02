"""Cost-sensitive stroke classification: class-weighted models, validation-based
thresholds and calibration, and SHAP. No synthetic resampling."""
import re

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier, early_stopping
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             brier_score_loss, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .data_processing import split_train_val_test

SEED = 42
EARLY_STOP_ROUNDS = 30
CONTINUOUS_COLS = ["BMI", "PhysicalHealthDays", "MentalHealthDays", "SleepHours",
                   "HeightInMeters", "WeightInKilograms"]
PROXY_COLS = ["HighBloodPressure"]
CONSEQUENCE_COLS = ["DifficultyWalking", "DifficultyDressingBathing",
                    "DifficultyErrands", "DifficultyConcentrating"]


# ----------------------------------------------------------------------------- data
def sanitize_columns(df):
    """Replace characters that LightGBM/XGBoost reject in feature names."""
    out = df.copy()
    out.columns = [re.sub(r"[^0-9A-Za-z_]+", "_", c).strip("_") for c in out.columns]
    return out


def prepare_data(df, target_col="HadStroke", exclude_consequences=True, seed=SEED):
    """Shared 64/16/20 split; the scaler is fitted on the training split only.

    The engineered HighBloodPressure proxy is always dropped. Likely consequences of
    stroke (CONSEQUENCE_COLS) are dropped unless exclude_consequences=False.
    """
    df = sanitize_columns(df)
    drop = PROXY_COLS + (CONSEQUENCE_COLS if exclude_consequences else [])
    df = df.drop(columns=[c for c in drop if c in df.columns])

    X_train, X_val, X_test, y_train, y_val, y_test = split_train_val_test(
        df, target_col=target_col, random_state=seed)

    cols = [c for c in CONTINUOUS_COLS if c in X_train.columns]
    scaler = StandardScaler().fit(X_train[cols])
    scaled = {}
    for key, X in (("train", X_train), ("val", X_val), ("test", X_test)):
        Xs = X.copy()
        Xs[cols] = scaler.transform(X[cols])
        scaled[f"Xs_{key}"] = Xs

    return {"X_train": X_train, "X_val": X_val, "X_test": X_test,
            "y_train": y_train, "y_val": y_val, "y_test": y_test,
            **scaled, "scaler": scaler, "features": list(X_train.columns)}


def compute_pos_weight(y):
    """Negative-to-positive ratio, used as the cost of missing a stroke."""
    y = np.asarray(y)
    return float((y == 0).sum() / (y == 1).sum())


# ----------------------------------------------------------------------------- models
def make_lightgbm(seed=SEED, **overrides):
    params = dict(n_estimators=1000, learning_rate=0.03, num_leaves=31, max_depth=6,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                  class_weight="balanced", metric="average_precision",
                  random_state=seed, n_jobs=-1, verbose=-1)
    params.update(overrides)
    return LGBMClassifier(**params)


def build_models(y_train, seed=SEED):
    """Class-weighted candidates as {name: (estimator, needs_scaled_features)}."""
    w = compute_pos_weight(y_train)
    return {
        "Logistic Regression": (LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=seed), True),
        "Random Forest": (RandomForestClassifier(
            n_estimators=300, max_depth=12, min_samples_leaf=20,
            class_weight="balanced_subsample", random_state=seed, n_jobs=-1), False),
        "XGBoost": (XGBClassifier(
            n_estimators=1000, max_depth=5, learning_rate=0.03, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=w, eval_metric="aucpr",
            early_stopping_rounds=EARLY_STOP_ROUNDS, tree_method="hist",
            random_state=seed, n_jobs=-1), False),
        "LightGBM": (make_lightgbm(seed), False),
        "CatBoost": (CatBoostClassifier(
            iterations=1000, depth=6, learning_rate=0.05, auto_class_weights="Balanced",
            eval_metric="PRAUC", early_stopping_rounds=EARLY_STOP_ROUNDS,
            random_seed=seed, verbose=0, thread_count=-1, allow_writing_files=False), False),
    }


def fit_candidate(estimator, X_train, y_train, X_val, y_val):
    """Fit one estimator; boosted models early-stop on validation PR-AUC."""
    if isinstance(estimator, XGBClassifier):
        estimator.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    elif isinstance(estimator, LGBMClassifier):
        estimator.fit(X_train, y_train, eval_set=[(X_val, y_val)],
                      callbacks=[early_stopping(EARLY_STOP_ROUNDS, verbose=False)])
    elif isinstance(estimator, CatBoostClassifier):
        estimator.fit(X_train, y_train, eval_set=(X_val, y_val))
    else:
        estimator.fit(X_train, y_train)
    return estimator


def tune_lightgbm(data, n_trials=15, timeout=180, seed=SEED):
    """Optuna search maximising validation PR-AUC; returns the study."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        model = make_lightgbm(
            seed,
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            num_leaves=trial.suggest_int("num_leaves", 15, 63),
            max_depth=trial.suggest_int("max_depth", 3, 8),
            min_child_samples=trial.suggest_int("min_child_samples", 20, 200),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True))
        fit_candidate(model, data["X_train"], data["y_train"], data["X_val"], data["y_val"])
        return average_precision_score(data["y_val"], model.predict_proba(data["X_val"])[:, 1])

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, timeout=timeout)
    return study


# ----------------------------------------------------------------------------- decision rule
def select_threshold(y_val, p_val, min_recall=0.75, beta=2.0):
    """Highest threshold that keeps validation recall >= min_recall.

    With min_recall=None the threshold maximising F-beta is returned instead.
    """
    precision, recall, thresholds = precision_recall_curve(y_val, p_val)
    precision, recall = precision[:-1], recall[:-1]
    if min_recall is None:
        b2 = beta ** 2
        f = (1 + b2) * precision * recall / np.maximum(b2 * precision + recall, 1e-12)
        return float(thresholds[int(np.argmax(f))])
    return float(thresholds[np.flatnonzero(recall >= min_recall)[-1]])


class ProbabilityCalibrator:
    """Maps class-weighted scores to probabilities; fit on validation data only."""

    def __init__(self, method="isotonic"):
        if method not in ("isotonic", "platt"):
            raise ValueError("method must be 'isotonic' or 'platt'")
        self.method = method

    @staticmethod
    def _logit(p):
        p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def fit(self, y_val, p_val):
        if self.method == "isotonic":
            self.model_ = IsotonicRegression(out_of_bounds="clip").fit(p_val, y_val)
        else:
            self.model_ = LogisticRegression(C=1e6, max_iter=1000).fit(self._logit(p_val), y_val)
        return self

    def predict(self, p):
        if self.method == "isotonic":
            return self.model_.predict(p)
        return self.model_.predict_proba(self._logit(p))[:, 1]


def evaluate_scores(y_true, p_raw, threshold, p_cal=None):
    """Threshold-dependent and threshold-free metrics for one model."""
    y_pred = (np.asarray(p_raw) >= threshold).astype(int)
    out = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Balanced Acc": balanced_accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred),
        "ROC-AUC": roc_auc_score(y_true, p_raw),
        "PR-AUC": average_precision_score(y_true, p_raw),
        "Brier raw": brier_score_loss(y_true, p_raw),
    }
    if p_cal is not None:
        out["Brier cal"] = brier_score_loss(y_true, p_cal)
    return out


def package_scores(name, model, p_val, p_test, data, calibration="isotonic", min_recall=0.75):
    """Select threshold + calibrator on validation, then score the test set once."""
    threshold = select_threshold(data["y_val"], p_val, min_recall)
    calibrator = ProbabilityCalibrator(calibration).fit(data["y_val"], p_val)
    p_test_cal = calibrator.predict(p_test)
    return {"name": name, "model": model, "threshold": threshold, "calibrator": calibrator,
            "p_val": p_val, "p_test": p_test, "p_test_cal": p_test_cal,
            "val_pr_auc": average_precision_score(data["y_val"], p_val),
            "metrics": evaluate_scores(data["y_test"], p_test, threshold, p_test_cal)}


def benchmark_candidate(name, estimator, needs_scaling, data, calibration="isotonic", min_recall=0.75):
    prefix = "Xs_" if needs_scaling else "X_"
    fit_candidate(estimator, data[prefix + "train"], data["y_train"],
                  data[prefix + "val"], data["y_val"])
    p_val = estimator.predict_proba(data[prefix + "val"])[:, 1]
    p_test = estimator.predict_proba(data[prefix + "test"])[:, 1]
    return package_scores(name, estimator, p_val, p_test, data, calibration, min_recall)


def results_table(fitted):
    rows = [{"Model": r["name"], "Threshold": r["threshold"], "Val PR-AUC": r["val_pr_auc"],
             **r["metrics"]} for r in fitted.values()]
    return pd.DataFrame(rows).set_index("Model")


def bootstrap_ci(y_true, p, threshold, n_boot=500, seed=SEED):
    """Percentile 95% CIs from resampled test rows; the same seed gives every model the same resamples."""
    y_true, p = np.asarray(y_true), np.asarray(p)
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        y, s = y_true[idx], p[idx]
        pred = s >= threshold
        tp = (pred & (y == 1)).sum()
        stats.append((average_precision_score(y, s), roc_auc_score(y, s),
                      tp / (y == 1).sum(), tp / max(pred.sum(), 1)))
    lo, hi = np.percentile(stats, [2.5, 97.5], axis=0)
    return dict(zip(["PR-AUC", "ROC-AUC", "Recall", "Precision"], zip(lo, hi)))


def bootstrap_table(fitted, y_test, n_boot=500, seed=SEED):
    rows = {}
    for name, r in fitted.items():
        ci = bootstrap_ci(y_test, r["p_test"], r["threshold"], n_boot, seed)
        rows[name] = {m: f"{r['metrics'][m]:.3f} [{lo:.3f}, {hi:.3f}]" for m, (lo, hi) in ci.items()}
    return pd.DataFrame(rows).T


# ----------------------------------------------------------------------------- explainability
def compute_shap(model, X):
    """TreeSHAP values for the positive class, shape (n_samples, n_features)."""
    import shap
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(X)
    if isinstance(values, list):
        values = values[-1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, -1]
    return explainer, values
