"""Helpers for the multivariable logistic regression module (notebooks/regression.ipynb).

- `encode` turns the cleaned columns into the regression design (race with White as reference,
  ordinal variables as dummies).
- `GROUPS` maps each variable to its design columns, so a variable enters or leaves a model as one unit.
- `nomogram_points` and `plot_nomogram` draw a points nomogram for a fitted statsmodels Logit.
- `calculate_stroke_risk` scores one person with the saved model bundle `models/logit_final.pkl`.
"""
import numpy as np
import pandas as pd

from .data_processing import CORE_FEATURES, HEALTH_STATUS_FEATURES, RACE_COLS

RACE_LABELS = {"RaceEthnicityCategory_Hispanic": "Race_Hispanic",
               "RaceEthnicityCategory_Multiracial_Non_Hispanic": "Race_Multiracial",
               "RaceEthnicityCategory_Other_race_only_Non_Hispanic": "Race_Other"}
RACE_CATEGORIES = {"White": None, "Black": "Race_Black", "Hispanic": "Race_Hispanic",
                   "Multiracial": "Race_Multiracial", "Other": "Race_Other"}
# variable: (reference value, {value: dummy suffix})
ORDINAL = {"GeneralHealth": (4, {0: "Poor", 1: "Fair", 2: "Good", 3: "VeryGood"}),
           "SmokerStatus": (0, {1: "Former", 2: "SomeDays", 3: "EveryDay"}),
           "ECigaretteUsage": (0, {1: "Former", 2: "SomeDays", 3: "EveryDay"})}
VARIABLES = [c for c in CORE_FEATURES + HEALTH_STATUS_FEATURES + ["HighBloodPressure"] if c not in RACE_COLS]

GROUPS = {"Race": ["Race_Black", *RACE_LABELS.values()]}
for _col in VARIABLES:
    GROUPS[_col] = ([f"{_col}_{label}" for label in ORDINAL[_col][1].values()] if _col in ORDINAL else [_col])

AGE_BANDS = ["18-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54", "55-59", "60-64",
             "65-69", "70-74", "75-79", "80+"]
GENERAL_HEALTH = ["Poor", "Fair", "Good", "Very good", "Excellent"]
SMOKING = ["Never", "Former", "Some days", "Every day"]


def columns(groups):
    """Design columns of a list of variables."""
    return [c for g in groups for c in GROUPS[g]]


def encode(X):
    """Regression design from sanitized cleaned columns (one row per person)."""
    out = pd.DataFrame(index=X.index)
    out["Race_Black"] = 1 - X[RACE_COLS].sum(axis=1)
    for col, new in RACE_LABELS.items():
        out[new] = X[col]
    for col in VARIABLES:
        if col in ORDINAL:
            for value, label in ORDINAL[col][1].items():
                out[f"{col}_{label}"] = (X[col] == value).astype(float)
        else:
            out[col] = X[col].astype(float)
    return out.astype(float)


# ----------------------------------------------------------------------------- nomogram
def _levels(variable, X_ref):
    """(label, design values) for every level drawn on the nomogram axis of one variable."""
    if variable == "Race":
        return [(name, {c: float(c == dummy) for c in GROUPS["Race"]}) for name, dummy in RACE_CATEGORIES.items()]
    if variable in ORDINAL:
        ref, mapping = ORDINAL[variable]
        names = GENERAL_HEALTH if variable == "GeneralHealth" else SMOKING
        return [(names[v], {f"{variable}_{lab}": float(v == k) for k, lab in mapping.items()})
                for v in sorted([ref, *mapping])]
    if variable == "AgeCategory":
        return [(AGE_BANDS[v], {variable: float(v)}) for v in range(13)]
    if variable == "Sex":
        return [("Female", {variable: 0.0}), ("Male", {variable: 1.0})]
    values = X_ref[variable]
    if values.nunique() <= 2:
        return [("No", {variable: 0.0}), ("Yes", {variable: 1.0})]
    lo, hi = float(values.min()), float(values.max())
    ticks = np.linspace(lo, hi, 4) if hi - lo > 3 else np.arange(lo, hi + 1)
    return [(f"{t:g}", {variable: float(t)}) for t in np.round(ticks)]


def nomogram_points(model, variables, X_ref):
    """Points per level: the variable with the widest log-odds range spans 0-100 points."""
    beta = model.params
    rows = []
    for var in variables:
        for label, values in _levels(var, X_ref):
            rows.append({"Variable": var, "Level": label,
                         "Log-odds": sum(beta[c] * v for c, v in values.items())})
    table = pd.DataFrame(rows)
    table["Log-odds"] -= table.groupby("Variable")["Log-odds"].transform("min")
    scale = 100 / table.groupby("Variable")["Log-odds"].max().max()
    table["Points"] = table["Log-odds"] * scale
    offset = beta["const"] + sum(
        min(sum(beta[c] * v for c, v in values.items()) for _, values in _levels(var, X_ref)) for var in variables)
    return table, scale, offset


def points_to_probability(total_points, scale, offset):
    return 1 / (1 + np.exp(-(offset + np.asarray(total_points) / scale)))


def plot_nomogram(table, scale, offset, probabilities=(0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7)):
    import matplotlib.pyplot as plt

    variables = list(dict.fromkeys(table.Variable))
    max_total = table.groupby("Variable").Points.max().sum()
    n_rows = len(variables) + 3
    fig, ax = plt.subplots(figsize=(13, 0.62 * n_rows + 1))
    ax.set_xlim(-38, 105)
    ax.set_ylim(-0.8, n_rows - 0.2)
    ax.axis("off")

    def axis_row(y, name, positions, labels, color="#30445e"):
        ax.text(-2, y, name, ha="right", va="center", fontsize=9, weight="bold")
        ax.plot([min(positions), max(positions)], [y, y], color=color, lw=1.2)
        for i, (x, lab) in enumerate(zip(positions, labels)):
            ax.plot([x, x], [y, y + 0.12], color=color, lw=1)
            ax.text(x, y + (0.2 if i % 2 == 0 else -0.32), lab, ha="center", va="center", fontsize=7.5)

    top = n_rows - 1
    axis_row(top, "Points", np.arange(0, 101, 10), [str(p) for p in range(0, 101, 10)])
    for i, var in enumerate(variables, start=1):
        rows = table[table.Variable == var].sort_values("Points")
        axis_row(top - i, var, rows.Points.to_numpy(), rows.Level.tolist(), color="#2a78d6")

    y_total, y_prob = top - len(variables) - 1, top - len(variables) - 2
    total_ticks = np.arange(0, np.ceil(max_total / 50) * 50 + 1, 50)
    to_axis = 100 / total_ticks.max()
    axis_row(y_total, "Total points", total_ticks * to_axis, [f"{t:.0f}" for t in total_ticks])
    logit = np.log(np.array(probabilities) / (1 - np.array(probabilities)))
    prob_points = (logit - offset) * scale
    keep = (prob_points >= 0) & (prob_points <= total_ticks.max())
    axis_row(y_prob, "Probability of\nstroke history", prob_points[keep] * to_axis,
             [f"{p:g}" for p in np.array(probabilities)[keep]], color="#eb6834")
    ax.set_title("Nomogram of the final logistic model", weight="bold")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- risk calculator
def profile_to_design(profile, features):
    """One-row design for `features` from a readable profile.

    `profile` uses the cleaned-data coding (for example GeneralHealth 0 = Poor ... 4 = Excellent,
    SmokerStatus 0 = Never ... 3 = Every day, binary 0/1), plus `Race` as one of
    White, Black, Hispanic, Multiracial, Other.
    """
    row = {}
    race = profile.get("Race", "White")
    if race not in RACE_CATEGORIES:
        raise ValueError(f"Race must be one of {list(RACE_CATEGORIES)}")
    for name, dummy in RACE_CATEGORIES.items():
        if dummy:
            row[dummy] = float(race == name)
    for var, (_, mapping) in ORDINAL.items():
        if var in profile:
            for value, label in mapping.items():
                row[f"{var}_{label}"] = float(profile[var] == value)
    for var in VARIABLES:
        if var not in ORDINAL and var in profile:
            row[var] = float(profile[var])
    missing = [c for c in features if c not in row]
    if missing:
        raise KeyError(f"Profile is missing values for: {sorted({c.split('_')[0] for c in missing})}")
    return pd.DataFrame([row])[features]


def calculate_stroke_risk(profile, bundle):
    """Probability of stroke history for one person from the saved logistic bundle.

    Returns the probability, whether it reaches the screening threshold, and each variable's
    odds ratio relative to the reference person (reference levels, age 18-24, zero days).
    """
    model, features = bundle["model"], bundle["features"]
    x = profile_to_design(profile, features)
    beta = model.params
    log_odds = beta["const"] + float(x.iloc[0] @ beta[features])
    probability = 1 / (1 + np.exp(-log_odds))
    contributions = {var: float(np.exp(sum(beta[c] * x.iloc[0][c] for c in GROUPS[var])))
                     for var in bundle["variables"]}
    contributions = pd.Series(contributions, name="Odds ratio vs reference").sort_values(ascending=False)
    return {"probability": probability,
            "above_threshold": bool(probability >= bundle["threshold"]),
            "threshold": bundle["threshold"],
            "contributions": contributions}
