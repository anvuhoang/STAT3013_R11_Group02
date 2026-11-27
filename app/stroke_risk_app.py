"""Live demo: forecasting stroke occurrence with the saved logistic and LightGBM models.

Run from the project root:   streamlit run app/stroke_risk_app.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import streamlit as st

from predictor import (LABELS, ROOT, hypertension_proxy, lightgbm_result, load_bundles,
                       logistic_result, nomogram_total)

AGE = ["18-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54", "55-59", "60-64",
       "65-69", "70-74", "75-79", "80 or older"]
SEX = ["Female", "Male"]
RACE = ["White", "Black", "Hispanic", "Multiracial", "Other"]
HEALTH = ["Poor", "Fair", "Good", "Very good", "Excellent"]
SMOKING = ["Never smoked", "Former smoker", "Smokes some days", "Smokes every day"]
ECIG = ["Never used", "Not at the moment", "Some days", "Every day"]
CONDITIONS = ["HadHeartAttack", "HadAngina", "HadDiabetes", "HadKidneyDisease", "HadCOPD",
              "HadAsthma", "HadDepressiveDisorder", "HadArthritis", "HadSkinCancer"]

HEALTHY = {"AgeCategory": 2, "Sex": 0, "Race": "White", "GeneralHealth": 4, "SmokerStatus": 0,
           "ECigaretteUsage": 0, "AlcoholDrinkers": 1, "PhysicalActivities": 1, "BMI": 22.0,
           "SleepHours": 7, "PhysicalHealthDays": 0, "MentalHealthDays": 0,
           **{c: 0 for c in CONDITIONS}}
# The worked nomogram example of the report (Section 5.3)
EXAMPLE = {**HEALTHY, "AgeCategory": 10, "Sex": 1, "Race": "Black", "GeneralHealth": 1,
           "SmokerStatus": 3, "AlcoholDrinkers": 0, "PhysicalActivities": 0, "BMI": 29.0,
           "PhysicalHealthDays": 10, "HadHeartAttack": 1, "HadDiabetes": 1}
MIDDLE = {**HEALTHY, "AgeCategory": 7, "Sex": 1, "GeneralHealth": 2, "SmokerStatus": 1,
          "BMI": 30.0, "SleepHours": 6, "PhysicalHealthDays": 2, "HadDiabetes": 1}
PRESETS = {"Young and healthy": HEALTHY, "Middle-aged with diabetes": MIDDLE,
           "Report example (older, previous heart attack)": EXAMPLE}

POS_COLOR = "#c2410c"
POS_FILL = "#ea580c"
NEG_COLOR = "#1d4ed8"
NEG_FILL = "#2563eb"
NEUTRAL_TEXT = "#0f172a"
GRID_COLOR = "#cbd5e1"


@st.cache_resource
def bundles():
    return load_bundles()


def inject_styles():
    """Theme-safe styling that works in both Streamlit Dark Mode and Light Mode."""
    st.markdown(
        """
        <style>
        div[data-testid="stMetric"] {
            background: rgba(148, 163, 184, 0.12);
            border: 1px solid rgba(148, 163, 184, 0.32);
            border-radius: 10px;
            padding: 12px 16px;
        }
        div[data-testid="stMetricLabel"] p {
            font-weight: 600 !important;
            opacity: 0.92;
        }
        div[data-testid="stMetricValue"] {
            font-weight: 700 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def apply_preset():
    for key, value in PRESETS[st.session_state.preset].items():
        st.session_state[key] = bool(value) if key in CONDITIONS + ["AlcoholDrinkers", "PhysicalActivities"] else value


def options(label, key, names):
    return st.selectbox(label, range(len(names)), format_func=lambda i: names[i], key=key)


def profile_form():
    """Sidebar inputs; returns a profile in the coding of the cleaned data."""
    side = st.sidebar
    side.header("Respondent profile")
    side.selectbox("Example profile", list(PRESETS), key="preset", on_change=apply_preset)
    with side:
        st.subheader("Demographics")
        age = options("Age group", "AgeCategory", AGE)
        sex = options("Sex", "Sex", SEX)
        race = st.selectbox("Race / ethnicity", RACE, key="Race")
        st.subheader("Health status")
        health = options("General health", "GeneralHealth", HEALTH)
        physical = st.slider("Unhealthy physical days (last 30)", 0, 30, key="PhysicalHealthDays")
        mental = st.slider("Unhealthy mental days (last 30)", 0, 30, key="MentalHealthDays")
        st.subheader("Body and lifestyle")
        bmi = st.slider("Body mass index", 12.0, 70.0, step=0.5, key="BMI")
        sleep = st.slider("Sleep hours per day", 3, 18, key="SleepHours")
        smoking = options("Smoking", "SmokerStatus", SMOKING)
        ecig = options("E-cigarette use", "ECigaretteUsage", ECIG)
        alcohol = st.checkbox("Drinks alcohol", key="AlcoholDrinkers")
        active = st.checkbox("Physically active", key="PhysicalActivities")
        st.subheader("Diagnosed conditions")
        conditions = {c: int(st.checkbox(LABELS[c], key=c)) for c in CONDITIONS}
    return {"AgeCategory": age, "Sex": sex, "Race": race, "GeneralHealth": health,
            "PhysicalHealthDays": physical, "MentalHealthDays": mental, "BMI": bmi,
            "SleepHours": sleep, "SmokerStatus": smoking, "ECigaretteUsage": ecig,
            "AlcoholDrinkers": int(alcohol), "PhysicalActivities": int(active), **conditions}


def make_bar_figure(values, title, xlabel):
    """Build publication-style horizontal diverging bar figure with direct value labels and legend."""
    values = values.iloc[::-1]
    labels = [LABELS.get(v, v) for v in values.index]
    vals = values.values.astype(float)

    fig_h = max(3.6, 0.40 * len(values) + 1.35)
    fig, ax = plt.subplots(figsize=(7.6, fig_h), dpi=160)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f8fafc")

    bar_colors = [POS_FILL if v >= 0 else NEG_FILL for v in vals]
    edge_colors = [POS_COLOR if v >= 0 else NEG_COLOR for v in vals]

    bars = ax.barh(
        labels,
        vals,
        color=bar_colors,
        edgecolor=edge_colors,
        linewidth=0.9,
        height=0.64,
        alpha=0.94,
        zorder=3,
    )

    ax.axvline(0, color="#1e293b", lw=1.1, zorder=4)
    ax.grid(axis="x", linestyle="--", linewidth=0.6, color=GRID_COLOR, alpha=0.85, zorder=0)

    max_abs = max(float(np.max(np.abs(vals))), 0.05)
    min_val, max_val = float(np.min(vals)), float(np.max(vals))
    left_lim = (min_val - 0.22 * max_abs) if min_val < 0 else (-0.06 * max_abs)
    right_lim = (max_val + 0.22 * max_abs) if max_val > 0 else (0.06 * max_abs)
    ax.set_xlim(left_lim, right_lim)

    offset = (right_lim - left_lim) * 0.016
    for bar, v in zip(bars, vals):
        y = bar.get_y() + bar.get_height() / 2.0
        ha = "left" if v >= 0 else "right"
        x_pos = v + offset if v >= 0 else v - offset
        ax.text(
            x_pos,
            y,
            f"{v:+.2f}",
            va="center",
            ha=ha,
            fontsize=8.6,
            fontweight="bold",
            color=POS_COLOR if v >= 0 else NEG_COLOR,
            zorder=5,
        )

    ax.set_title(title, fontsize=11, fontweight="bold", color=NEUTRAL_TEXT, loc="left", pad=26)
    ax.set_xlabel(xlabel, fontsize=9.2, color="#334155", labelpad=6)
    ax.tick_params(axis="y", labelsize=9.2, colors=NEUTRAL_TEXT)
    ax.tick_params(axis="x", labelsize=8.5, colors="#334155")

    legend_handles = [
        Patch(facecolor=POS_FILL, edgecolor=POS_COLOR, label="Raises stroke risk (+)"),
        Patch(facecolor=NEG_FILL, edgecolor=NEG_COLOR, label="Lowers stroke risk (-)"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.01),
        ncol=2,
        frameon=False,
        fontsize=8.4,
        labelcolor=NEUTRAL_TEXT,
    )

    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["left"].set_color("#94a3b8")
    ax.spines["bottom"].set_color("#94a3b8")
    fig.tight_layout()
    return fig


def bar_chart(values, title, xlabel):
    fig = make_bar_figure(values, title, xlabel)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def make_gauge_figure(value, threshold, label, max_scale=None, is_percent=True):
    """Build compact horizontal clinical risk gauge comparing current score against cutoff."""
    if max_scale is None:
        max_scale = max(0.50 if is_percent else 1.0, float(value) * 1.15, float(threshold) * 2.2)

    fig, ax = plt.subplots(figsize=(9.2, 1.35), dpi=160)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    # Background zones: green safe zone (< threshold) and warm amber screening zone (>= threshold)
    ax.barh([0], [threshold], left=0, height=0.34, color="#dcfce7", edgecolor="#86efac", linewidth=0.9, zorder=1)
    ax.barh(
        [0],
        [max_scale - threshold],
        left=threshold,
        height=0.34,
        color="#ffedd5",
        edgecolor="#fdba74",
        linewidth=0.9,
        zorder=1,
    )

    clamped = min(max(float(value), 0.0), max_scale)
    bar_color = POS_FILL if value >= threshold else "#15803d"
    if clamped > 0:
        ax.barh([0], [clamped], left=0, height=0.15, color=bar_color, alpha=0.95, zorder=3)
    ax.scatter([clamped], [0], color=bar_color, edgecolor="#ffffff", linewidth=1.2, s=75, zorder=5)

    ax.axvline(threshold, color="#b91c1c", linestyle="--", linewidth=1.5, zorder=4)
    fmt_cut = (lambda x: f"{x:.2%}") if is_percent else (lambda x: f"{x:.3f}")
    fmt_val = (lambda x: f"{x:.1%}") if is_percent else (lambda x: f"{x:.3f}")

    # Smart horizontal alignment so labels near 0 or max_scale never clip
    cut_ha = "left" if threshold < 0.15 * max_scale else ("right" if threshold > 0.85 * max_scale else "center")
    cut_x = threshold + (0.008 * max_scale if cut_ha == "left" else (-0.008 * max_scale if cut_ha == "right" else 0.0))
    val_ha = "left" if clamped < 0.12 * max_scale else ("right" if clamped > 0.88 * max_scale else "center")

    ax.text(
        cut_x,
        0.23,
        f"Cutoff: {fmt_cut(threshold)}",
        color="#b91c1c",
        fontsize=8.5,
        fontweight="bold",
        ha=cut_ha,
        va="bottom",
    )
    ax.text(
        clamped,
        -0.23,
        f"Patient: {fmt_val(value)}",
        color=bar_color,
        fontsize=8.7,
        fontweight="bold",
        ha=val_ha,
        va="top",
    )

    pad = 0.015 * max_scale
    ax.set_xlim(-pad, max_scale + pad)
    ax.set_ylim(-0.56, 0.56)
    ax.set_yticks([])
    ticks = np.linspace(0, max_scale, 6)
    ax.set_xticks(ticks)
    if is_percent:
        ax.set_xticklabels([f"{t:.0%}" for t in ticks], fontsize=8.2, color="#334155")
    else:
        ax.set_xticklabels([f"{t:.2f}" for t in ticks], fontsize=8.2, color="#334155")

    ax.set_title(label, fontsize=9.5, fontweight="bold", color=NEUTRAL_TEXT, loc="left", pad=4)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#cbd5e1")
    fig.tight_layout()
    return fig


def threshold_gauge(value, threshold, label, max_scale=None, is_percent=True):
    fig = make_gauge_figure(value, threshold, label, max_scale=max_scale, is_percent=is_percent)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def verdict(flag, threshold_text):
    if flag:
        st.warning(f"Above the screening threshold ({threshold_text}): flag for a follow-up check.")
    else:
        st.success(f"Below the screening threshold ({threshold_text}): no flag.")


def logistic_tab(profile, bundle):
    result = logistic_result(profile, bundle)
    points, total = nomogram_total(profile, bundle)

    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted stroke probability", f"{result['probability']:.1%}")
    m2.metric("Nomogram total points", f"{total:.1f}")
    m3.metric("Screening cutoff (Val. Recall >= 0.75)", f"{result['threshold']:.2%}")

    verdict(result["above_threshold"], f"{result['threshold']:.2%}")
    threshold_gauge(
        result["probability"],
        result["threshold"],
        "Screening threshold position (Logistic regression probability scale)",
        max_scale=0.50,
        is_percent=True,
    )

    odds = result["contributions"]
    changed = odds[(odds - 1).abs() > 1e-9]

    col_chart, col_table = st.columns([1.22, 1.0], gap="large")
    with col_chart:
        if changed.empty:
            st.info("Every variable is at its reference level.")
        else:
            log_odds = np.log(changed)
            log_odds = log_odds.reindex(log_odds.abs().sort_values(ascending=False).index)
            bar_chart(
                log_odds,
                "Contribution of each variable (log odds ratio)",
                "Log odds ratio compared with the reference level",
            )

    with col_table:
        st.markdown("##### Variable Odds Ratios & Nomogram Points")
        share = (points / total * 100.0) if total > 0 else points * 0.0
        table = pd.DataFrame({
            "Odds ratio vs reference": odds.round(2),
            "Nomogram points": points.round(1),
            "Share (%)": share.round(1),
        })
        table.index = [LABELS.get(v, v) for v in table.index]
        table = table.sort_values("Nomogram points", ascending=False)
        st.dataframe(
            table.style.format({
                "Odds ratio vs reference": "{:.2f}",
                "Nomogram points": "{:.1f}",
                "Share (%)": "{:.1f}%",
            }),
            use_container_width=True,
            height=410,
        )

    with st.expander("Show the nomogram"):
        st.image(str(ROOT / "reports" / "figures" / "regression" / "nomogram.png"), use_container_width=True)


def lightgbm_tab(profile, bundle):
    result = lightgbm_result(profile, bundle)
    proxy_flag = bool(hypertension_proxy(profile))
    proxy = "positive" if proxy_flag else "negative"

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Calibrated probability", f"{result['probability']:.1%}")
    m2.metric("Raw class-weighted score", f"{result['score']:.3f}")
    m3.metric("Raw screening cutoff", f"{result['threshold']:.3f}")
    m4.metric("Hypertension proxy", proxy.capitalize())

    verdict(result["above_threshold"], f"raw score {result['threshold']:.3f}")
    threshold_gauge(
        result["score"],
        result["threshold"],
        "Screening threshold position (LightGBM raw class-weighted score scale, 0 to 1)",
        max_scale=1.0,
        is_percent=False,
    )

    if result["probability"] >= 0.99:
        st.caption("A calibrated risk near 100% is an artefact of isotonic regression at the extreme "
                   "upper end, where very few validation records exist. It does not mean certainty.")
    if result["probability"] < 0.001:
        st.caption("A calibrated risk near 0% means that almost no validation record with such a low score "
                   "reported a stroke. It does not mean the risk is zero.")
    st.caption(f"Hypertension proxy for this profile: {proxy}. It is derived from other answers by a "
               "rule and is not a blood-pressure measurement.")

    top = result["shap"].head(10).copy()
    chosen = f"RaceEthnicityCategory_{profile['Race']}"
    top.index = [f"{LABELS[v]} = {'yes' if v.startswith(chosen) else 'no'}"
                 if v.startswith("RaceEthnicityCategory") else LABELS.get(v, v) for v in top.index]

    col_chart, col_table = st.columns([1.22, 1.0], gap="large")
    with col_chart:
        bar_chart(
            top,
            "TreeSHAP: what drives this prediction (top 10)",
            "SHAP value (log-odds contribution to the model score)",
        )
    with col_table:
        st.markdown("##### Top-10 TreeSHAP Feature Contributions")
        shap_df = pd.DataFrame({
            "SHAP value (log-odds)": top.values.round(3),
            "Effect direction": ["Raises risk (+)" if v >= 0 else "Lowers risk (-)" for v in top.values],
        }, index=top.index)
        st.dataframe(
            shap_df.style.format({"SHAP value (log-odds)": "{:+.3f}"}),
            use_container_width=True,
            height=380,
        )


def performance_tab(logit):
    st.subheader("Final logistic model on the test set (n = 48,906)")
    table = logit["metrics_test_ci"].copy()
    st.dataframe(table.style.format("{:.4f}"), use_container_width=True)

    figures = ROOT / "reports" / "figures"
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.subheader("Machine learning models")
        st.image(str(figures / "machine_learning" / "model_comparison_roc_pr.png"), use_container_width=True)
    with c2:
        st.subheader("Deep learning models")
        st.image(str(figures / "deep_learning" / "fig_dl_roc_pr.png"), use_container_width=True)

    st.subheader("Global SHAP summary (tuned LightGBM)")
    st.image(str(figures / "machine_learning" / "shap_summary.png"), use_container_width=True)


def main():
    st.set_page_config(page_title="Stroke Occurrence Forecasting Demo", layout="wide")
    inject_styles()
    if "AgeCategory" not in st.session_state:
        st.session_state.preset = next(iter(PRESETS))
        apply_preset()

    st.title("Analyzing Cardio-Hypertensive Risk Factors and Forecasting Stroke Occurrence")
    st.caption("STAT3013.R11, Group 02. CDC BRFSS 2022, 244,530 respondents.")
    st.info("The models estimate **stroke occurrence** from risk factors: whether a respondent has had a stroke, "
            "which is what BRFSS 2022 records. This is not a forecast over time of a future stroke, nor a medical diagnosis.")

    logit, lightgbm = bundles()
    profile = profile_form()
    first, second, third = st.tabs(["Logistic regression", "LightGBM + SHAP", "Model performance"])
    with first:
        logistic_tab(profile, logit)
    with second:
        lightgbm_tab(profile, lightgbm)
    with third:
        performance_tab(logit)


if __name__ == "__main__":
    main()
