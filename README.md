# Analyzing Cardio-Hypertensive Risk Factors and Forecasting Stroke Occurrence

**Evidence from the CDC BRFSS 2022 Survey**

This project analyses the demographic, lifestyle, cardiometabolic, and comorbidity factors associated with stroke history (`HadStroke`) among 244,530 U.S. adults in the CDC BRFSS 2022 survey. It combines descriptive and inferential statistics, multivariable logistic regression (with a 15-variable clinical nomogram), structural equation modelling (SEM) with mediation analysis, explainable machine learning (SHAP and LIME), and tabular deep learning (MLP and TabNet) under one shared evaluation framework, alongside an interactive **Streamlit** risk-screening web application.

| Item | Details |
|---|---|
| **Course** | `STAT3013.R11.CTTT` — Statistical Learning / Data Analysis (UIT, VNU-HCM) |
| **Group** | Group 02 — Vu Hoang An (Leader), Ngo Hong An, Nguyen Vu Hieu, Tran Huu Thang |
| **Supervisors** | Dr. Tran Van Hai Trieu, MSc. Nguyen Minh Nhut |
| **Data** | CDC BRFSS 2022 (cleaned Kaggle release), `244,530` respondents after cleaning (`40` raw variables) |
| **Target** | `HadStroke` (self-reported history of stroke), `10,002` cases (`4.09%` positive) |
| **Environment** | Python ≥ 3.10 (verified on Python 3.10–3.14; Windows / macOS / Linux) |
| **Working branch** | `dev` |
| **License** | MIT License (for educational and research use; see [Section 10](#10-license)) |

### Direct Resource Links

- **Dataset (Kaggle release used):** [Personal Key Indicators of Heart Disease — 2022 Update (`heart_2022_no_nans.csv`)](https://www.kaggle.com/datasets/kamilpytlak/personal-key-indicators-of-heart-disease/data)
- **Original survey documentation:** [CDC BRFSS 2022 Annual Survey Data & Questionnaire](https://www.cdc.gov/brfss/annual_data/annual_2022.html)
- **Narrated Demo Video (15 minutes, Google Drive):** [Watch / Download Demo Video](https://drive.google.com/drive/folders/15SmCf9lMGA0XN0Aw4OLw45pxmWKOQim9?usp=sharing)
- **Presentation Slides (Canva):** [View Presentation Slides](https://canva.link/rjr2v5mfrcxfkyb)
- **Interactive Web App (local):** `python -m streamlit run app/stroke_risk_app.py`

---

## Contents

1. [Research questions, scope, and inputs/outputs](#1-research-questions-scope-and-inputsoutputs)
2. [Data](#2-data)
3. [Shared analysis design](#3-shared-analysis-design)
4. [Project structure](#4-project-structure)
5. [Modules](#5-modules)
6. [Key results](#6-key-results)
7. [Environment requirements, setup, and reproduction](#7-environment-requirements-setup-and-reproduction)
8. [Limitations and ethical AI](#8-limitations-and-ethical-ai)
9. [Team](#9-team)
10. [License](#10-license)

---

## 1. Research questions, scope, and inputs/outputs

1. **RQ1:** Which personal traits, daily habits, and health conditions link most strongly to stroke—and by how many times do they raise the odds (adjusted odds ratios)?
2. **RQ2:** Does having a stroke act as a bridge (mediator) between aging or diabetes and trouble with daily movement (**Functional Limitation**)?
3. **RQ3:** With only `4.09%` stroke cases, which model spots stroke history best—and do Machine Learning or Deep Learning actually beat a simple Logistic Regression?
4. **RQ4:** Which factors drive the AI's predictions in **SHAP and LIME**—and does that ranking match our classical statistics?

> **Cross-sectional scope & resource-allocation framing:** `HadStroke` records **a self-reported history of stroke** in a single-year cross-sectional survey. In this project, *"forecasting / predicting stroke occurrence"* means classifying whether a respondent profile matches stroke history today—not forecasting over time when a future stroke will occur. Even though BRFSS does not record medical bills or income, these four questions address a practical **fixed-budget resource-allocation problem**: because clinics, employers, and insurers cannot screen everyone intensively, calibrated risk rankings concentrate a limited follow-up budget on the highest-risk group first.

### Problem Inputs and Model Outputs

- **Input ($\mathbf{x}$, 25 features):** One adult respondent profile covering demographics (`AgeCategory`, `Sex`, 4 one-hot `RaceEthnicityCategory` indicators), body & lifestyle (`BMI`, `SleepHours`, `SmokerStatus`, `ECigaretteUsage`, `AlcoholDrinkers`, `PhysicalActivities`), 9 diagnosed comorbidities (`HadHeartAttack`, `HadAngina`, `HadDiabetes`, `HadKidneyDisease`, `HadCOPD`, `HadAsthma`, `HadArthritis`, `HadSkinCancer`, `HadDepressiveDisorder`), 3 self-rated health items (`GeneralHealth`, `PhysicalHealthDays`, `MentalHealthDays`), and 1 rule-based `HighBloodPressure` proxy (reduced to **15 variables** in the BIC-selected logistic nomogram).
- **Outputs (3 components per respondent):**
  1. **Calibrated stroke-history probability** $\hat{p} \in [0, 1]$ alongside total **Nomogram points** (`0–350`).
  2. **Binary screening flag** $\hat{y} \in \{0, 1\}$ evaluated at the validation `Recall ≥ 0.75` cutoff (`0.0405` for logistic regression; raw score `0.531` for tuned LightGBM).
  3. **Individual factor attribution:** TreeSHAP log-odds contributions and multivariable adjusted odds ratios (`aOR`) explaining what raises or lowers the respondent's risk *(plus a latent **Functional Limitation** score in the SEM module)*.

---

## 2. Data

| File | Description |
|---|---|
| `data/raw/heart_2022_no_nans.csv` | Raw Kaggle BRFSS 2022 complete-case release (`246,022` rows, `40` variables; [Kaggle link](https://www.kaggle.com/datasets/kamilpytlak/personal-key-indicators-of-heart-disease)) |
| `data/processed/data_clean.csv` | Cleaned dataset (`244,530` rows after filtering plausible `BMI` 12–70 and `SleepHours` 3–18 h; `1,492` outliers or `0.61%` dropped; binary/ordinal encoding + one-hot race columns) |
| `data/Data_Dictionary.md` | Complete variable dictionary with types, coding schemes, and clinical meanings |

**Hypertension proxy (`HighBloodPressure`).** The [2022 BRFSS core questionnaire](https://www.cdc.gov/brfss/questionnaires/pdf-ques/2022-BRFSS-Questionnaire-508.pdf) omitted the blood-pressure question (fielded in odd survey years). Because hypertension is central to cardio-hypertensive risk, `notebooks/data_preprocessing.ipynb` constructs a transparent rule-based proxy (`24.9%` positive) from coronary disease, kidney disease, age, BMI, diabetes, and smoking:

- It is **not** a clinical blood-pressure measurement.
- Because it is deterministically derived from other predictors, entering it alongside its components mechanically shifts their coefficients.
- Every statistical and regression module therefore keeps `HighBloodPressure` out of the primary coefficient model and evaluates it separately in a secondary/sensitivity model.

---

## 3. Shared analysis design

All classification models share the same stratified split and evaluation protocol so metrics are directly comparable:

| Component | Convention |
|---|---|
| **Data split** | Stratified `64%` Train (`156,499`) / `16%` Validation (`39,125`) / `20%` Test (`48,906`, `2,000` stroke cases), `seed = 42` (`split_train_val_test` in `src/data_processing.py`). Test is locked until final reporting. |
| **Shared feature set** | `25` columns (`RISK_FACTOR_FEATURES`): all predictors significant ($p < 0.001$), `max VIF = 2.11 (< 5)`, nested LightGBM ablation (`0.801` AUC on 21 core vars → `0.813` with health status → `0.814` with BP proxy). |
| **Excluded variables** | `DifficultyWalking`, `DifficultyDressingBathing`, `DifficultyErrands` (proven post-stroke functional consequences in SEM, $\Delta\chi^2 = 840.0, p < 0.001$, excluded to prevent target leakage); healthcare-utilization items (`ChestScan`, `LastCheckupTime`, vaccines, `HIVTesting`); `Height`/`Weight` (collinear with `BMI`); `RemovedTeeth`, `HighRiskLastYear`, `CovidPos`. |
| **Class imbalance** | Cost-sensitive learning (`class_weight='balanced'`, `scale_pos_weight ≈ 23.45`, `pos_weight`). Synthetic oversampling (SMOTE) was rejected after validation ROC-AUC dropped from `0.81–0.83` down to `0.66–0.73`. |
| **Decision threshold** | Highest validation threshold maintaining `Recall ≥ 0.75` (`select_threshold`), aligning Precision, Specificity, and F1/F2 comparisons at a shared sensitivity target. |
| **Calibration** | Post-hoc isotonic regression fitted on Validation (`IsotonicRegression`) to map class-weighted scores back to empirical probabilities. |
| **Evaluation** | Locked Test set scored once with percentile `95%` bootstrap confidence intervals (`500–1,000` resamples) across `ROC-AUC`, `PR-AUC (AP)`, `Recall`, `Specificity`, `Precision`, `F1 / F2`, and `Brier score`. |

---

## 4. Project structure

```text
.
├── app/
│   ├── predictor.py              # Scoring, nomogram points, BP proxy & TreeSHAP logic
│   └── stroke_risk_app.py        # Interactive Streamlit clinical screening & XAI web app
├── data/
│   ├── raw/                      # Original Kaggle CSV (heart_2022_no_nans.csv)
│   ├── processed/                # Cleaned dataset (data_clean.csv)
│   └── Data_Dictionary.md        # Variable definitions and coding
├── models/                       # Saved fitted models, calibrators, and DL checkpoints
├── notebooks/
│   ├── data_preprocessing.ipynb  # Cleaning, encoding, HighBloodPressure proxy
│   ├── descriptive.ipynb         # Descriptive statistics & cumulative risk profiles
│   ├── inferential.ipynb         # Hypothesis tests, interactions, rank agreement & fairness
│   ├── regression.ipynb          # Stepwise AIC/BIC logistic regression & nomogram
│   ├── sem_modeling.ipynb        # Structural equation modelling & mediation analysis
│   ├── machine_learning.ipynb    # Cost-sensitive ML benchmark, Optuna tuning, SHAP & LIME
│   ├── deep_learning.ipynb       # 5-seed PyTorch MLP (BCE / Focal) & TabNet benchmark
│   └── time_series.ipynb         # Placeholder (single-year cross-sectional data)
├── reports/
│   └── figures/<module>/         # Exported high-resolution figures by module
├── scripts/                      # Multi-seed TabNet & DL benchmark training scripts
├── src/
│   ├── data_processing.py        # Data loading, stratified 64/16/20 split, feature sets
│   ├── statistical_analysis.py   # Helpers for descriptive and inferential statistics
│   ├── regression_tools.py       # Categorical coding, nomogram, calculate_stroke_risk()
│   ├── ml_xai_pipeline.py        # Class-weighted ML, threshold, calibration, bootstrap, SHAP
│   ├── dl_pipeline.py            # PyTorch MLP & TabNet multi-seed training/evaluation
│   ├── sem_pipeline.py           # Initial SEM helper module
│   └── time_series_forecaster.py # Time-series utility template
├── requirements.txt              # Python package dependencies
└── README.md
```

**Saved model bundles (`models/`):**

| File | Contents |
|---|---|
| `logit_final.pkl` | Final 15-variable BIC logistic regression: fitted model, variable list, validation threshold (`0.0405`), Test metrics & bootstrap CIs, aOR tables |
| `stroke_model_bundle.pkl` | Optuna-tuned LightGBM: fitted model, 25-column feature list, raw threshold (`0.531`), fitted isotonic calibrator |
| `dl_scores.pkl` | Validation and Test probability predictions across 5 seeds (`42–46`) for Weighted-BCE MLP, Focal-Loss MLP, and TabNet |
| `tabnet_seed_{42..46}_ckpt.pkl` | Individual trained TabNet seed checkpoints |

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
| 7 | Time series | `time_series.ipynb` | Outside scope (1 survey year) |

- **5.1 Descriptive statistics:** Sample characteristics by stroke status, continuous distributions, correlations, and cumulative stroke prevalence across `0` to `6` cardiometabolic risk factors (`2.1% → 34.9%`, Cochran–Armitage $z = 84.2, p < 0.001$).
- **5.2 Inferential statistics:** $\chi^2$ tests with Cramér's $V$, Welch $t$-tests with Cohen's $d$ (`PhysicalHealthDays` $d = 0.65$), likelihood-ratio interaction tests (`Diabetes × Age` $\text{LR }\chi^2 = 89.3$: diabetes risk ratio `3.1×` at ages 18–44 vs `1.3×` at 65+), sensitivity models, Spearman rank agreement with SHAP ($\rho = 0.82$), and subgroup fairness checks.
- **5.3 Multivariable logistic regression:** Blockwise bidirectional AIC/BIC stepwise selection on Train keeps `15` variables (`23` coefficients), verified for collinearity (`max VIF = 2.11`) and functional form, translated into a paper **Nomogram** and Python risk calculator.
- **5.4 Structural equation modelling (SEM):** Latent **Functional Limitation (`FL`)** factor (`walking` loading `0.931`, `dressing` `0.420`, `errands` `0.406`) estimated via Wishart ML with robust SEs on `50,000` rows; tests mediation (`Diabetes / Age → HadStroke → FL`) via `20,000` Monte Carlo draws and `5,000` bootstrap resamples against competing models M2 and M3.
- **5.5 Machine learning & XAI:** Contrasts 3 unweighted baselines (accuracy paradox) against 5 class-weighted classifiers and Optuna-tuned LightGBM, calibrated with isotonic regression and audited globally/locally with TreeSHAP and LIME.
- **5.6 Deep learning:** Benchmarks 5-seed ensembles (`seeds 42–46`) of PyTorch MLP (`25–128–64–1`, BatchNorm, Dropout `0.3`, AdamW) under weighted BCE and focal loss alongside TabNet.

---

## 6. Key results

### 6.1. Classification benchmark on the locked Test set ($n = 48,906$)

All weighted models use validation thresholds targeting `Recall ≥ 0.75` and isotonic probability calibration; the unweighted baseline uses the default `0.5` cutoff.

| Model | Features | ROC-AUC | PR-AUC (AP) | Recall / Spec. | Precision | F1 / F2 | Brier |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Unweighted logistic baseline (`thr = 0.5`) | 25 | 0.809 | 0.170 | 0.009 / **0.999** | **0.531** | 0.018 / 0.011 | 0.0389 |
| **Logistic regression (BIC, Nomogram)** | **15** | 0.807 | 0.168 | 0.731 / 0.731 | 0.104 | 0.182 / 0.331 | 0.0366 |
| Weighted logistic regression | 25 | 0.809 | 0.169 | 0.736 / 0.728 | 0.103 | 0.181 / 0.330 | 0.0365 |
| Weighted random forest | 25 | 0.810 | 0.172 | 0.741 / 0.727 | 0.104 | 0.182 / 0.333 | 0.0364 |
| XGBoost | 25 | 0.813 | 0.175 | 0.745 / 0.730 | 0.105 | 0.184 / 0.336 | 0.0362 |
| CatBoost | 25 | 0.813 | 0.175 | **0.748** / 0.728 | 0.105 | 0.184 / 0.336 | 0.0362 |
| **LightGBM (Optuna-tuned)** | 25 | 0.813 | 0.177 | 0.747 / 0.730 | 0.105 | 0.184 / 0.336 | **0.0360** |
| **MLP, weighted BCE (5-seed)** | 25 | **0.815** | **0.179** | 0.732 / 0.738 | 0.106 | 0.185 / 0.335 | **0.0360** |
| **MLP, focal loss (5-seed)** | 25 | 0.814 | **0.179** | 0.736 / **0.739** | 0.107 | **0.187 / 0.338** | **0.0360** |
| TabNet (5-seed) | 25 | 0.809 | 0.162 | 0.732 / 0.730 | 0.104 | 0.182 / 0.331 | 0.0368 |

- **Common performance ceiling (`~0.81` ROC-AUC):** 95% bootstrap CIs overlap across all main models (e.g., tuned LightGBM PR-AUC `0.163–0.193` vs. 15-variable logistic `0.155–0.183`; random baseline PR-AUC = `0.041`). Complex ensembles and neural networks add `≤ 0.01` over parsimonious logistic regression on coarse self-reported survey features.
- **Why `Precision ≈ 0.105` under `4.09%` prevalence (Fixed-Budget Triage):** In `1,000` respondents (`41` stroke cases, `959` non-stroke), tuned LightGBM flags **`289` people** (`top 28.9%`) and captures **`31` of `41` stroke cases** (`~9` false alerts in `10`). While unsuitable for clinical diagnosis, screening only the top `28.9%` cuts follow-up volume by **`71%`** under a constrained screening budget while Lifting Precision to **`2.6×` random** and **`F1 / F2` by `10×–30×`** over the `0.5`-threshold baseline.

### 6.2. Independently associated factors (15-variable BIC logistic model)

| Factor | Adjusted OR (95% CI) |
|---|---|
| Self-rated health: *Poor* (vs *Excellent*) | `4.01` (`3.43–4.68`) |
| Self-rated health: *Fair* (vs *Excellent*) | `3.24` (`2.79–3.76`) |
| Previous heart attack | `2.57` (`2.38–2.77`, crude OR `7.03`) |
| Current smoker: *Some days* / *Every day* (vs *Never*) | `1.63` / `1.53` |
| Race: *Black* (vs *White*) | `1.46` (`1.34–1.59`) |
| Angina / coronary heart disease | `1.40` (`1.30–1.52`) |
| Depressive disorder | `1.30` (`1.23–1.38`) |
| Diabetes / Kidney disease | `1.29` (`1.22–1.37`) / `1.29` (`1.19–1.40`) |
| Age (per 5-year category) | `1.21` (`1.20–1.23`) |
| Hypertension proxy *(secondary model)* | `1.26` (`1.17–1.35`) |

Global TreeSHAP importance (`Age` `0.587`, `GeneralHealth` `0.330`, `HighBloodPressure` `0.323`) and local LIME attributions agree closely with classical statistical inference ($\rho = 0.82$).

### 6.3. Structural equation modelling & mediation (RQ2)

- **Model M1 fit:** $\chi^2(7) = 772.9$, `CFI = 0.975`, `TLI = 0.926`, `RMSEA = 0.047`, `SRMR = 0.021`; deleting `HadStroke → FL` strongly degrades fit ($\Delta\chi^2 = 840.0, p < 0.001$).
- **Clinical vs. standardised scale:** Standardised paths into stroke (`0.088` diabetes, `0.117` age) and linear $R^2$ (`0.026`) are mathematically bounded by the `4.20%` rare binary prevalence (*Cox & Wermuth, 1992*); on the unstandardised scale, diabetes raises stroke probability by **`+5.16` percentage points** ($a = 0.0516$), and an occurred stroke worsens mobility ($b = 0.2259$) **more than diabetes directly** ($c' = 0.1714$).
- **Partial mediation:** Stroke history mediates **`6.36%`** (diabetes) and **`7.98%`** (age) of total effects on functional limitation (*VanderWeele, 2016*), with 95% Monte Carlo and bootstrap CIs strictly above zero.

---

## 7. Environment requirements, setup, and reproduction

### Environment Requirements

- **Operating System:** Windows 10/11, macOS 12+, or Linux (Ubuntu 20.04+)
- **Python:** `Python ≥ 3.10` (tested up to Python 3.14)
- **Hardware:** ≥ 8 GB RAM recommended (`244,530` rows; CPU-only execution supported for all notebooks and the Streamlit app; GPU optional for PyTorch/TabNet retraining)
- **Core Libraries (`requirements.txt`):** `numpy`, `pandas`, `scipy`, `statsmodels`, `scikit-learn`, `lightgbm`, `xgboost`, `catboost`, `optuna`, `shap`, `lime`, `semopy`, `torch`, `pytorch-tabnet`, `matplotlib`, `seaborn`, `joblib`, `streamlit`

### Installation & Execution

```bash
# 1. Clone repository and navigate to project root
git clone https://github.com/anvuhoang/STAT3013_R11_Group02.git
cd STAT3013_R11_Group02

# 2. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # macOS / Linux

# 3. Install pinned package dependencies
pip install -r requirements.txt

# 4. Launch the interactive Streamlit risk-screening web app
python -m streamlit run app/stroke_risk_app.py

# 5. Or open Jupyter Notebook to reproduce experiments
jupyter notebook
```

### Recommended Notebook Execution Order

| Step | Notebook | Notes |
|---|---|---|
| 1 | `notebooks/data_preprocessing.ipynb` | Reads `data/raw/heart_2022_no_nans.csv` and generates `data/processed/data_clean.csv` |
| 2 | `notebooks/descriptive.ipynb`, `notebooks/inferential.ipynb` | Can be executed in any order after Step 1 |
| 3 | `notebooks/regression.ipynb` | Runs stepwise AIC/BIC selection (~5–10 min) and exports `models/logit_final.pkl` |
| 4 | `notebooks/sem_modeling.ipynb` | Fits M1–M3 and runs 5,000-draw bootstrap mediation (~3–5 min) |
| 5 | `notebooks/machine_learning.ipynb` | Runs class-weighted ML, Optuna tuning, SHAP/LIME, and saves `models/stroke_model_bundle.pkl` |
| 6 | `notebooks/deep_learning.ipynb` | Evaluates 5-seed MLP & TabNet (`models/dl_scores.pkl`); full retraining via `scripts/retrain_tabnet_all_seeds.py` |

> **Note:** Every notebook resolves the project root dynamically, so it can be launched from either the repository root or `notebooks/`. Do not run legacy `scripts/create_deep_learning_notebook.py`, as it overwrites `deep_learning.ipynb`.

---

## 8. Limitations and ethical AI

- **Cross-sectional & self-reported data:** Exposures and `HadStroke` are recorded simultaneously without stroke onset dates; findings reflect statistical associations rather than causal effects or future risk forecasts (e.g., inverse `AlcoholDrinkers` aOR `0.81` reflects *sick-quitter* reverse causation).
- **Unweighted convenience release:** The public Kaggle CSV omits CDC complex survey weights (`_LLCPWT`), so estimates describe the `244,530` survey respondents rather than the U.S. adult population.
- **Rule-based hypertension proxy:** `HighBloodPressure` approximates cardiometabolic risk from related conditions and is not sphygmomanometer blood pressure.
- **Subgroup fairness & ethical boundaries:** A single validation cutoff (`Recall = 0.756` overall) yields only `0.32` recall in adults aged `18–44` and lower recall in Hispanic respondents (`0.61` vs `0.78` White), while producing higher false-positive rates in older adults. Risk scores are strictly triage aids for preventive follow-up and must **never** be used for autonomous clinical diagnosis, care denial, or insurance underwriting.

---

## 9. Team

| Member | Student ID | Role & Primary Modules |
|---|---|---|
| **Vu Hoang An** | `24520080` | **Team Leader** — Shared framework (`src/`), Pre-processing, Streamlit Web App (`app/`), Integration |
| **Ngo Hong An** | `24520052` | Descriptive & Inferential Statistics, Multivariable Logistic Regression & Nomogram |
| **Nguyen Vu Hieu** | `24520511` | Structural Equation Modelling (`SEM`), Mediation & Competing-Model Validation |
| **Tran Huu Thang** | `24521614` | Cost-Sensitive Machine Learning, Optuna Tuning, Explainable AI (`SHAP`/`LIME`) & Deep Learning (`MLP`/`TabNet`) |

**Supervisors:** Dr. Tran Van Hai Trieu and MSc. Nguyen Minh Nhut — Faculty of Information Systems, University of Information Technology (UIT), VNU-HCM.

---

## 10. License

This project is licensed under the **MIT License** for academic and research purposes.

```text
MIT License — Copyright (c) 2026 Group 02 (STAT3013.R11.CTTT, UIT - VNU-HCM)

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
associated documentation files to deal in the Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the
Software, subject to the inclusion of the above copyright notice and this permission notice.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, MEDICAL OR OTHERWISE.
```
