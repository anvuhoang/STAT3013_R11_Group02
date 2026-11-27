# Analyzing Cardio-Hypertensive Risk Factors and Forecasting Stroke Occurrence


This project analyses the lifestyle, cardiometabolic and comorbidity factors associated with stroke history in the CDC BRFSS 2022 survey. It combines inferential statistics, logistic regression, structural equation modelling (SEM), explainable machine learning (XAI) and deep learning.

| | |
|---|---|
| **Data** | CDC BRFSS 2022 (cleaned Kaggle release), 244,530 respondents, 43 columns after pre-processing |
| **Target** | `HadStroke` (ever diagnosed with a stroke), 4.09% positive |
| **Language** | Python ≥ 3.10 (analyses run with 3.14) |
| **Working branch** | `dev` |

**Links**

- Dataset used: [Indicators of Heart Disease (2022 update), Kaggle](https://www.kaggle.com/datasets/kamilpytlak/personal-key-indicators-of-heart-disease)
- Original survey: [CDC BRFSS 2022 annual data](https://www.cdc.gov/brfss/annual_data/annual_2022.html)
- Demo video: to be added

---

## Contents

1. [Research questions](#1-research-questions)
2. [Data](#2-data)
3. [Shared analysis design](#3-shared-analysis-design)
4. [Project structure](#4-project-structure)
5. [Modules](#5-modules)
6. [Key results](#6-key-results)
7. [Setup and reproduction](#7-setup-and-reproduction)
8. [Limitations](#8-limitations)

---

## 1. Research questions

1. Which demographic, lifestyle, cardiometabolic and comorbidity factors are independently associated with stroke history, and how strongly (adjusted odds ratios)?
2. Does stroke history mediate the association of diabetes and age with functional limitation?
3. Which model classifies stroke history best, and do complex models outperform logistic regression?
4. Which factors drive the model predictions (SHAP, LIME), and do they agree with the statistical results?

> `HadStroke` records **a history of stroke** in a cross-sectional survey. In this project, "prediction" means classifying whether a respondent has ever had a stroke, not forecasting future stroke risk.

---

## 2. Data

| File | Description |
|---|---|
| `data/raw/heart_2022_no_nans.csv` | BRFSS 2022 with missing values removed ([Kaggle](https://www.kaggle.com/datasets/kamilpytlak/personal-key-indicators-of-heart-disease)) |
| `data/processed/data_clean.csv` | Pre-processed data: binary and ordinal encoding, one-hot race categories |
| `data/Data_Dictionary.md` | Variable dictionary: type, coding and clinical meaning |

**Hypertension proxy.** The [2022 BRFSS questionnaire](https://www.cdc.gov/brfss/questionnaires/pdf-ques/2022-BRFSS-Questionnaire-508.pdf) contains no blood-pressure question. Because hypertension is part of the topic, `notebooks/data_preprocessing.ipynb` builds `HighBloodPressure` with a rule based on heart attack, angina, kidney disease, age, BMI, diabetes and smoking.

- It is **not** measured blood pressure.
- It is fully derived from other variables, so when it enters a model together with its components, their coefficients change mechanically.
- Every module labels it clearly and uses it in a secondary or sensitivity model whenever coefficients are interpreted.

---

## 3. Shared analysis design

The classification models share the data split; the conventions below make their results comparable. The unweighted baselines keep a threshold of 0.5, and the stepwise logistic regression selects its own variables and is not recalibrated.

| Component | Convention |
|---|---|
| **Data split** | 64% Train / 16% Validation / 20% Test, stratified on `HadStroke`, `seed = 42` (`split_train_val_test`). Train 156,499 · Validation 39,125 · Test 48,906 |
| **Shared feature set** | 25 columns (`RISK_FACTOR_FEATURES` in `src/data_processing.py`): demographics, race, BMI, lifestyle, 9 comorbidities, 3 self-rated health variables and the `HighBloodPressure` proxy |
| **Excluded variables** | `Difficulty*` (possible consequences of stroke); healthcare-use variables (`ChestScan`, `LastCheckupTime`, vaccines, `HIVTesting`); `Height`/`Weight` (covered by BMI); `RemovedTeeth`, `HighRiskLastYear`, `CovidPos` |
| **Class imbalance** | Cost-sensitive learning (class weights, `scale_pos_weight`, `pos_weight`). No SMOTE: in an earlier experiment (commit `465d8d8`, 42 predictors, different split) SMOTE-based models reached ROC-AUC 0.66–0.73, against 0.81–0.83 without it |
| **Decision threshold** | Highest threshold that keeps validation recall ≥ 0.75 (`select_threshold`) |
| **Calibration** | Isotonic, fitted on Validation, for class-weighted models |
| **Evaluation** | Test set scored once; 95% confidence intervals from bootstrap resampling of the Test set |

---

## 4. Project structure

```text
.
├── data/
│   ├── raw/                      # Original data (Kaggle)
│   ├── processed/                # data_clean.csv
│   └── Data_Dictionary.md
├── notebooks/
│   ├── data_preprocessing.ipynb  # Cleaning, encoding, HighBloodPressure proxy
│   ├── descriptive.ipynb         # Descriptive statistics
│   ├── inferential.ipynb         # Inferential statistics
│   ├── regression.ipynb          # Multivariable logistic regression
│   ├── sem_modeling.ipynb        # Structural equation modelling
│   ├── machine_learning.ipynb    # Machine learning and XAI
│   ├── deep_learning.ipynb       # MLP and TabNet
│   └── time_series.ipynb         # Empty placeholder (time series not carried out)
├── app/                          # Streamlit demo application
├── src/
│   ├── data_processing.py        # Data loading, splitting, shared feature set
│   ├── statistical_analysis.py   # Helpers for descriptive and inferential statistics
│   ├── regression_tools.py       # Variable coding, nomogram, calculate_stroke_risk()
│   ├── ml_xai_pipeline.py        # ML models, threshold, calibration, bootstrap, SHAP
│   ├── dl_pipeline.py            # MLP (PyTorch) and TabNet, multi-seed ensembles
│   ├── sem_pipeline.py           # Early SEM draft (not used by the notebook)
│   └── time_series_forecaster.py # ADF test and forecast metrics
├── scripts/                      # TabNet training outside the notebook (checkpoints)
├── models/                       # Saved models and predicted scores
├── reports/figures/<module>/     # Figures of each notebook
├── requirements.txt
└── README.md
```

**Saved models (`models/`):**

| File | Contents |
|---|---|
| `logit_final.pkl` | Final logistic regression (BIC): model, variables, threshold, Test metrics, aOR tables |
| `stroke_model_bundle.pkl` | Tuned LightGBM: model, feature list, threshold, calibrator |
| `dl_scores.pkl` | Validation and Test probabilities of the MLP and TabNet models |
| `tabnet_seed_{42..46}_ckpt.pkl` | TabNet checkpoints for 5 seeds |

---

## 5. Modules

| # | Module | Notebook | Status |
|---|---|---|---|
| 0 | Pre-processing | `data_preprocessing.ipynb` | Done |
| 1 | Descriptive statistics | `descriptive.ipynb` | Done |
| 2 | Inferential statistics | `inferential.ipynb` | Done |
| 3 | Multivariable logistic regression | `regression.ipynb` | Done |
| 4 | Structural equation modelling | `sem_modeling.ipynb` | Done |
| 5 | Machine learning and XAI | `machine_learning.ipynb` | Done |
| 6 | Deep learning | `deep_learning.ipynb` | Done |
| 7 | Time series | `time_series.ipynb` | Not carried out |

### 5.1. Descriptive statistics

- Sample characteristics by stroke status (Table 1), distributions of continuous variables, correlations.
- Stroke prevalence by age, sex, risk subgroup and number of accumulated risk factors.
- Figures: `reports/figures/descriptive/` (6 figures).

### 5.2. Inferential statistics

- χ² tests with Cramér's V for categorical variables, t-tests for continuous variables.
- Logistic regression with 12 variables chosen a priori; interaction tests (diabetes × age, BMI × sex, heart attack × sleep) by likelihood-ratio test.
- Sensitivity analyses (excluding respondents aged 80+, excluding kidney disease) and a model with the hypertension proxy.
- Comparison of factor rankings between statistics and SHAP; fairness across subgroups.
- Figures: `reports/figures/inferential/` (6 figures).

### 5.3. Multivariable logistic regression

- Age, sex and race are always included. The other 18 variables go through bidirectional stepwise selection by AIC and BIC on Train. Ordinal variables are dummy-coded, and each variable enters or leaves the model as one block.
- Final model (BIC): 15 variables, 23 coefficients. The functional form of age and unhealthy days is checked with likelihood-ratio tests and BIC.
- aOR with 95% CI, compared with crude OR. Three secondary models: all 21 variables, with the hypertension proxy, and without the self-rated health variables.
- Test evaluation: ROC/PR curves, calibration, Hosmer–Lemeshow, bootstrap CI; VIF.
- Nomogram and `calculate_stroke_risk()` in `src/regression_tools.py`.
- Figures: `reports/figures/regression/` (`stepwise_aic_bic_path`, `roc_pr_curves`, `calibration_curve`, `forest_plot_final`, `nomogram`).

### 5.4. Structural equation modelling (SEM)

- Latent factor **Functional Limitation (FL)**, measured by difficulty walking, dressing/bathing and running errands. Estimated with MLW and robust standard errors on a fixed sample of 50,000 rows.
- Weeks 1–3: CFA, a structural model with lifestyle and cardiometabolic blocks, modification indices, and lifestyle → cardiometabolic → stroke mediation.
- Final model (M1): diabetes and age → stroke → FL, adjusted for sex. Indirect effects are tested with Monte Carlo (20,000 draws) and bootstrap (5,000 resamples) intervals.
- Competing models M1/M2/M3 (Δχ², ΔCFI, ΔRMSEA, AIC, BIC) and a sensitivity model with the hypertension proxy.
- Figures: `reports/figures/sem_modeling/` (11 figures).

### 5.5. Machine learning and XAI

- Three unweighted baselines (logistic regression, decision tree, random forest) to illustrate the accuracy paradox.
- Five class-weighted models (logistic regression, random forest, XGBoost, LightGBM, CatBoost), plus LightGBM tuned with Optuna on validation PR-AUC.
- Feature-set sensitivity analysis; bootstrap CIs for PR-AUC, ROC-AUC, recall and precision.
- SHAP (beeswarm, importance, two example cases) and LIME for a high-risk case.
- Figures: `reports/figures/machine_learning/` (9 figures).

### 5.6. Deep learning

- MLP (PyTorch, BatchNorm + Dropout) with two losses: weighted BCE and focal loss. TabNet with weighted cross-entropy. Each model averages 5 seeds and early-stops on validation PR-AUC.
- Compared with LightGBM on the same data, threshold rule and calibration; per-seed tables; TabNet vs LightGBM feature importance.
- Figures: `reports/figures/deep_learning/` (5 figures).

### 5.7. Time series (not carried out)

- The data are a single survey year, so time-series forecasting is outside the scope of the project.

---

## 6. Key results

### 6.1. Classification performance on the Test set

Every model's threshold follows the same rule (validation recall ≥ 0.75), except the baseline shown at the default 0.5.

| Model | Features | ROC-AUC | PR-AUC | Recall | Precision |
|---|---|---|---|---|---|
| Logistic baseline, threshold 0.5 | 25 columns | 0.809 | 0.170 | 0.009 | 0.531 |
| Logistic regression (BIC) | 15 variables | 0.807 | 0.168 | 0.731 | 0.104 |
| Weighted logistic regression | 25 columns | 0.809 | 0.169 | 0.736 | 0.103 |
| XGBoost | 25 columns | 0.813 | 0.175 | 0.745 | 0.105 |
| CatBoost | 25 columns | 0.813 | 0.175 | 0.748 | 0.105 |
| **LightGBM (Optuna)** | 25 columns | **0.813** | **0.177** | 0.747 | 0.105 |
| MLP (weighted BCE) | 25 columns | 0.815 | 0.179 | 0.732 | 0.106 |
| MLP (focal loss) | 25 columns | 0.814 | 0.179 | 0.736 | 0.107 |
| TabNet | 25 columns | 0.809 | 0.162 | 0.732 | 0.104 |

- The PR-AUC of a random classifier equals the prevalence, 0.041.
- Bootstrap confidence intervals overlap across models (for example PR-AUC 0.163–0.193 for tuned LightGBM and 0.155–0.183 for the logistic regression). On this data the models perform equivalently, around ROC-AUC 0.81.
- At threshold 0.5 the baseline reaches 0.959 accuracy but almost zero recall.

### 6.2. Associated factors (final logistic regression)

| Factor | aOR (95% CI) |
|---|---|
| Self-rated health *Poor* (vs *Excellent*) | 4.01 (3.43–4.68) |
| Previous heart attack | 2.57 (2.38–2.77) |
| Daily smoker (vs never) | 1.53 (1.41–1.67) |
| Angina | 1.40 (1.30–1.52) |
| Diabetes | 1.29 (1.22–1.37) |
| Kidney disease | 1.29 (1.19–1.40) |
| Age (per 5-year band) | 1.21 (1.20–1.23) |
| Hypertension proxy (secondary model) | 1.26 (1.17–1.35) |

The top SHAP factors (LightGBM) are age, self-rated health and the hypertension proxy, consistent with the statistical results.

### 6.3. SEM

- M1 fits acceptably: CFI 0.975, RMSEA 0.047, SRMR 0.021; TLI 0.926.
- Stroke history is associated with functional limitation (standardized β 0.138) after adjusting for diabetes, age and sex.
- Stroke history partially mediates both exposures: VAF 6.4% for diabetes and 8.0% for age. Monte Carlo and bootstrap intervals both exclude zero.

---

## 7. Setup and reproduction

```bash
# 1. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start Jupyter
jupyter notebook

# 4. Run the demo application
python -m streamlit run app/stroke_risk_app.py
```

**Notebook order:**

| Step | Notebook | Notes |
|---|---|---|
| 1 | `data_preprocessing.ipynb` | Creates `data/processed/data_clean.csv` |
| 2 | `descriptive.ipynb`, `inferential.ipynb` | Independent of each other |
| 3 | `regression.ipynb` | Stepwise selection takes about 5–10 minutes |
| 4 | `sem_modeling.ipynb` | The 5,000-resample bootstrap takes a few minutes |
| 5 | `machine_learning.ipynb` | Creates `models/stroke_model_bundle.pkl` |
| 6 | `deep_learning.ipynb` | Uses `models/dl_scores.pkl` and the TabNet checkpoints; retrain TabNet with `scripts/retrain_tabnet_all_seeds.py` |

- Every notebook locates the project root itself, so it runs from the root or from `notebooks/`.
- Do not run `scripts/create_deep_learning_notebook.py`: it overwrites `deep_learning.ipynb` with an older version.


---

## 8. Limitations

- **Cross-sectional design:** `HadStroke` is a history variable, and the factors are measured at the same time, so results are associations, not causal effects. Some factors may have changed after the stroke.
- **No survey weights:** the Kaggle release has no BRFSS survey weights, so results describe the sample, not the US population.
- **Hypertension proxy:** `HighBloodPressure` is rule-based, not measured blood pressure.
- **Self-reported data:** comorbidities and behaviours are reported by the respondents.
- **Performance ceiling:** all models plateau around ROC-AUC 0.81 with the available variables.

---

