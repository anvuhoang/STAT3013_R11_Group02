# 📖 DATA DICTIONARY

**Project Topic:** Analyzing Cardio-Hypertensive Risk Factors and Forecasting Stroke Occurrence  
**Primary Data Source:** U.S. Centers for Disease Control and Prevention (CDC) — Behavioral Risk Factor Surveillance System (BRFSS 2022)  
**Kaggle Source:** [Personal Key Indicators of Heart Disease (2022 UPDATE)](https://www.kaggle.com/datasets/kamilpytlak/personal-key-indicators-of-heart-disease/data)  
**Cleaned Dataset Dimension (`data_clean.csv`):** ~244,500 observations, 42 numeric features, 0% missing values (Complete Case Analysis after outlier filtration).

---

## 1. GENERAL ENCODING STANDARDS

* **Binary Variables:** Encoded as `1` (Yes / Present / Male) and `0` (No / Absent / Female).
* **Ordinal Variables:** Encoded as monotonically increasing integers (`0, 1, 2, ...`) reflecting progressive clinical severity or frequency.
* **Continuous Variables:** Maintained in standard physiological units (kilograms, meters, hours, days).
* **Nominal Variables:** Transformed via One-Hot Encoding (e.g., `RaceEthnicityCategory`) with baseline reference categories dropped.

---

## 2. DETAILED FEATURE SPECIFICATIONS

### CATEGORY I: PRIMARY TARGET VARIABLE

| Feature Name | Data Type | Clinical / Epidemiological Definition | Values & Encoding Schema | Modeling Role |
| :--- | :---: | :--- | :--- | :--- |
| **`HadStroke`** | `int64` | History of cerebrovascular accident (Stroke). | • `1`: Diagnosed with stroke (Yes)<br>• `0`: No stroke history (No) | **Primary Target ($y$)** across all classification, regression, and SEM models. |

---

### CATEGORY II: CARDIO-HYPERTENSIVE & METABOLIC RISK FACTORS

| Feature Name | Data Type | Clinical / Epidemiological Definition | Values & Encoding Schema | Modeling Role |
| :--- | :---: | :--- | :--- | :--- |
| **`HighBloodPressure`** | `int64` | Clinical Hypertension Indicator Proxy. | • `1`: Hypertensive risk state<br>• `0`: Normotensive | **Engineered feature** based on AHA guidelines combining vascular, renal, and BMI risks. |
| **`HadHeartAttack`** | `int64` | History of myocardial infarction (Heart attack). | • `1`: Yes<br>• `0`: No | Major coronary vascular risk indicator; predictor in ML and SEM. |
| **`HadAngina`** | `int64` | History of angina pectoris or coronary heart disease. | • `1`: Yes<br>• `0`: No | Chronic coronary artery disease indicator. |
| **`HadDiabetes`** | `int64` | Diagnosed diabetes mellitus. | • `1`: Confirmed diabetic<br>• `0`: Non-diabetic | Endothelial damage and metabolic risk factor. |
| **`HadKidneyDisease`**| `int64` | History of chronic kidney disease (CKD). | • `1`: Yes<br>• `0`: No | Target organ damage indicator related to hypertensive vascular disease. |
| **`BMI`** | `float64` | Body Mass Index ($kg/m^2$). | Continuous: $12.0 \le \text{BMI} \le 70.0$ | Filtered for clinical plausibility; evaluated in T-tests and multivariable regression. |
| **`HeightInMeters`** | `float64` | Patient stature in meters. | Continuous: $0.91 \le h \le 2.41$ | Morphometric baseline measure. |
| **`WeightInKilograms`**| `float64`| Patient body weight in kilograms. | Continuous: $28.0 \le w \le 292.0$ | Morphometric baseline measure. |

---

### CATEGORY III: LIFESTYLE & BEHAVIORAL INDICATORS

| Feature Name | Data Type | Clinical / Epidemiological Definition | Values & Encoding Schema | Modeling Role |
| :--- | :---: | :--- | :--- | :--- |
| **`SmokerStatus`** | `int64` | Cigarette smoking frequency and history. | • `0`: Never smoked<br>• `1`: Former smoker<br>• `2`: Current smoker - some days<br>• `3`: Current smoker - every day | Ordinal scale; core observed variable for latent Lifestyle construct in SEM. |
| **`ECigaretteUsage`** | `int64` | Electronic vaping device usage pattern. | • `0`: Never used<br>• `1`: Not currently using<br>• `2`: Use some days<br>• `3`: Use every day | Modern nicotine exposure risk indicator. |
| **`AlcoholDrinkers`** | `int64` | Alcohol consumption within the past 30 days. | • `1`: Consumer<br>• `0`: Non-consumer | Evaluated in Chi-square tests and SEM Lifestyle latent construct. |
| **`PhysicalActivities`**| `int64` | Participation in physical exercise during leisure time. | • `1`: Active (Yes)<br>• `0`: Sedentary (No) | Cardiovascular protective factor. |
| **`SleepHours`** | `float64` | Average daily sleep duration in hours. | Continuous: $3.0 \le \text{SleepHours} \le 18.0$ | Sleep deprivation/excess as a circadian vascular stressor. |

---

### CATEGORY IV: SUBJECTIVE HEALTH & FUNCTIONAL IMPAIRMENT

| Feature Name | Data Type | Clinical / Epidemiological Definition | Values & Encoding Schema | Modeling Role |
| :--- | :---: | :--- | :--- | :--- |
| **`GeneralHealth`** | `int64` | Self-rated general health perception. | • `0`: Poor<br>• `1`: Fair<br>• `2`: Good<br>• `3`: Very good<br>• `4`: Excellent | Measure of patient health perception and overall subjective well-being. |
| **`PhysicalHealthDays`**| `float64`| Number of days physical health was not good (past 30 days). | Continuous scale: `0.0` to `30.0` days. | Evaluated via One-Way ANOVA across stratified age cohorts. |
| **`MentalHealthDays`** | `float64`| Number of days mental health was not good (past 30 days). | Continuous scale: `0.0` to `30.0` days. | Psychosocial burden and chronic stress indicator. |
| **`RemovedTeeth`** | `int64` | Number of permanent teeth extracted due to decay or disease. | • `0`: None<br>• `1`: 1 to 5 teeth<br>• `2`: 6 or more, but not all<br>• `3`: All teeth removed | Proxy for chronic oral inflammation and advanced aging. |
| **`DifficultyWalking`** | `int64` | Serious difficulty walking or climbing stairs. | • `1`: Yes<br>• `0`: No | Indicator of lower-extremity physical disability. |
| **`DifficultyConcentrating`**| `int64`| Cognitive impairment (difficulty remembering/concentrating). | • `1`: Yes<br>• `0`: No | Neurocognitive functional deficit indicator. |
| **`DifficultyDressingBathing`**| `int64`| Impairment in basic Activities of Daily Living (ADLs). | • `1`: Yes<br>• `0`: No | Functional dependency indicator. |
| **`DifficultyErrands`** | `int64` | Difficulty doing errands alone (Instrumental ADLs). | • `1`: Yes<br>• `0`: No | Social independence and functional status measure. |
| **`DeafOrHardOfHearing`** | `int64`| Auditory sensory deficit. | • `1`: Yes<br>• `0`: No | Sensory impairment metric. |
| **`BlindOrVisionDifficulty`**| `int64`| Visual sensory deficit (even when wearing corrective lenses). | • `1`: Yes<br>• `0`: No | Sensory deficit and microvascular damage proxy. |

---

### CATEGORY V: CHRONIC CO-MORBIDITIES

| Feature Name | Data Type | Clinical / Epidemiological Definition | Values & Encoding Schema | Modeling Role |
| :--- | :---: | :--- | :--- | :--- |
| **`HadAsthma`** | `int64` | Diagnosed bronchial asthma. | • `1`: Yes<br>• `0`: No | Chronic inflammatory respiratory condition. |
| **`HadCOPD`** | `int64` | Chronic Obstructive Pulmonary Disease / Emphysema. | • `1`: Yes<br>• `0`: No | Hypoxic stressor strongly associated with heavy smoking. |
| **`HadDepressiveDisorder`**| `int64`| Diagnosed depressive disorder. | • `1`: Yes<br>• `0`: No | Affective disorder associated with poor medical adherence. |
| **`HadArthritis`** | `int64` | Diagnosed arthritis, rheumatoid arthritis, gout, or lupus. | • `1`: Yes<br>• `0`: No | Chronic systemic inflammatory burden. |
| **`HadSkinCancer`** | `int64` | History of skin carcinoma or melanoma. | • `1`: Yes<br>• `0`: No | Epithelial malignancy control feature. |

---

### CATEGORY VI: PREVENTIVE HEALTHCARE & CLINICAL SCREENING

| Feature Name | Data Type | Clinical / Epidemiological Definition | Values & Encoding Schema | Modeling Role |
| :--- | :---: | :--- | :--- | :--- |
| **`LastCheckupTime`** | `int64` | Elapsed time since last routine medical checkup. | • `0`: Within past year<br>• `1`: Within past 2 years<br>• `2`: Within past 5 years<br>• `3`: 5 or more years ago | Metric of healthcare utilization and proactive clinical monitoring. |
| **`ChestScan`** | `int64` | History of computed tomography (CT) or chest X-ray. | • `1`: Yes<br>• `0`: No | Cardiopulmonary diagnostic screening indicator. |
| **`FluVaxLast12`** | `int64` | Influenza vaccination received in the past 12 months. | • `1`: Vaccinated<br>• `0`: Unvaccinated | Preventative health behavior indicator. |
| **`PneumoVaxEver`** | `int64` | Lifetime pneumococcal pneumonia vaccination status. | • `1`: Vaccinated<br>• `0`: Unvaccinated | Clinical prophylactic measure for vulnerable populations. |
| **`TetanusLast10Tdap`**| `int64` | Tetanus toxoid vaccination received within the past decade. | • `1`: Vaccinated<br>• `0`: Unvaccinated | Routine adult immunoprophylaxis indicator. |
| **`HIVTesting`** | `int64` | Lifetime screening for Human Immunodeficiency Virus. | • `1`: Tested<br>• `0`: Never tested | Diagnostic screening indicator. |
| **`CovidPos`** | `int64` | Confirmed history of SARS-CoV-2 infection. | • `1`: Positive history<br>• `0`: Negative | Post-viral thromboembolic and inflammatory covariate. |
| **`HighRiskLastYear`** | `int64` | Self-reported high-risk epidemiological behaviors. | • `1`: Yes<br>• `0`: No | High-risk behavioral covariate. |

---

### CATEGORY VII: DEMOGRAPHICS

| Feature Name | Data Type | Clinical / Epidemiological Definition | Values & Encoding Schema | Modeling Role |
| :--- | :---: | :--- | :--- | :--- |
| **`Sex`** | `int64` | Biological sex at birth. | • `1`: Male<br>• `0`: Female | Critical demographic control variable. |
| **`AgeCategory`** | `int64` | Stratified 5-year chronological age intervals. | • `0`: Age 18–24 &nbsp;&nbsp;• `7`: Age 55–59<br>• `1`: Age 25–29 &nbsp;&nbsp;• `8`: Age 60–64<br>• `2`: Age 30–34 &nbsp;&nbsp;• `9`: Age 65–69<br>• `3`: Age 35–39 &nbsp;&nbsp;• `10`: Age 70–74<br>• `4`: Age 40–44 &nbsp;&nbsp;• `11`: Age 75–79<br>• `5`: Age 45–49 &nbsp;&nbsp;• `12`: Age 80 or older<br>• `6`: Age 50–54 | Primary non-modifiable risk factor exhibiting exponential stroke risk scaling. |
| **`RaceEthnicityCategory_*`**| `int64`| Self-identified racial and ethnic heritage (Dummies). | • `Race_Black only, Non-Hispanic`<br>• `Race_Hispanic`<br>• `Race_Multiracial, Non-Hispanic`<br>• `Race_Other race only, Non-Hispanic`<br>*(Reference category: White only, Non-Hispanic)* | Evaluates racial and ethnic disparities in cardiovascular outcomes. |

---

## 3. METHODOLOGY MAPPING MATRIX

| Analytical Pillar | Key Features Involved | Research Objectives & Core Outputs |
| :--- | :--- | :--- |
| **Descriptive Statistics** | All features; emphasis on `BMI`, `SleepHours`, `AgeCategory`, `HadStroke` | Generate baseline cohort characteristics (Table 1), calculate dispersion metrics (Mean, SD, Skewness), and plot Correlation Heatmaps. |
| **Inferential Statistics** | • `HadStroke` vs. `HighBloodPressure`, `HadHeartAttack`, `HadDiabetes`, `SmokerStatus`<br>• `BMI`, `SleepHours` stratified by `HadStroke`<br>• `PhysicalHealthDays` across `AgeCategory` | Conduct Chi-square tests of independence ($\chi^2$), Cramer's V effect sizes, Two-sample T-tests, and One-Way ANOVA tests ($p < 0.05$). |
| **Multivariable Regression** | Dependent: `HadStroke`<br>Independent: `HighBloodPressure`, `HadHeartAttack`, `HadAngina`, `HadDiabetes`, `BMI`, `SmokerStatus`, `AgeCategory`, `Sex` | Estimate Adjusted Odds Ratios (OR), 95% Confidence Intervals (CI), and diagnose Multicollinearity via Variance Inflation Factors (VIF < 5). |
| **Structural Equation Modeling (SEM)** | • *Latent 1 (Lifestyle):* `SmokerStatus`, `ECigaretteUsage`, `AlcoholDrinkers`, `PhysicalActivities`<br>• *Latent 2 (Cardio-Metabolic):* `HighBloodPressure`, `HadHeartAttack`, `HadAngina`, `HadDiabetes`, `BMI`<br>• *Latent 3 (Impairment):* `GeneralHealth`, `PhysicalHealthDays`<br>• *Outcome:* `HadStroke` | Execute Confirmatory Factor Analysis (CFA), estimate structural path coefficients ($\beta$), conduct mediation analysis, and evaluate fit indices (CFI $\ge 0.90$, RMSEA $\le 0.08$). |
| **Machine Learning & XAI** | Target: `HadStroke`<br>Predictors: Full clinical and demographic feature set (41 predictors) | Train Random Forest, XGBoost, LightGBM, and CatBoost with SMOTE balancing; perform hyperparameter optimization via Optuna; interpret feature impacts using SHAP (Beeswarm/Waterfall) and LIME. |

---
*Document maintained by Group 02 — STAT3013. Last updated: October 2026.*
