# Week 1 Deliverable — SEM Theoretical Framework (Draft v1.0)

**Project:** Analyzing Cardio-Hypertensive Risk Factors and Forecasting Stroke Occurrence  
**Dataset:** CDC BRFSS 2022-derived cleaned dataset  
**Status:** Conceptual proposal; not yet fitted or validated.

## 1. Objective
Propose and justify candidate measurement constructs for an SEM-related analysis of self-reported stroke history and functional difficulties. Because BRFSS 2022 is cross-sectional, structural paths are hypotheses about associations, not established causal effects or forecasts of future stroke.

## 2. Construct–Indicator Mapping

| Construct | Operational definition | Indicators (dataset field names) | Measurement decision | Caveats |
|---|---|---|---|---|
| **Functional Limitation (FL)** | Shared tendency toward difficulties with mobility, self-care and independent daily activities | `DifficultyWalking` (0/1), `DifficultyDressingBathing` (0/1), `DifficultyErrands` (0/1) | **Candidate reflective latent factor** | Three binary items cover different functional domains; test dimensionality, local dependence, and categorical CFA suitability. `DifficultyErrands` can also reflect cognition or environmental constraints. |
| **Unhealthy Lifestyle (UL)** | Index of selected behavioral exposures | `SmokerStatus` (0–3), `AlcoholDrinkers` (0/1), `PhysicalActivities` (0/1; reverse-code inactivity) | **Candidate formative/composite index, NOT validated reflective latent factor** | AlcoholDrinkers is any past-month use, not necessarily harmful use; smoking ordinal coding is not a validated dose scale. Avoid arbitrary equal weights without justification. |
| **Cardiometabolic Burden (CB)** | Composite of selected metabolic/vascular conditions | `BMI` (continuous), `HadDiabetes` (0/1), `HighBloodPressure` (0/1 engineered proxy) | **Candidate composite, NOT validated reflective latent factor** | `HighBloodPressure` is engineered from other risks and not directly measured hypertension; possible circularity with BMI and other features. Consider excluding proxy until derivation audited. |

**Additional variables:** `DifficultyConcentrating` is a candidate cognitive indicator, not automatically part of FL. `AgeCategory`, `Sex` and other theoretically relevant variables may be covariates; confirm exact coding and selection.

## 3. Proposed Measurement Model

`FL =~ DifficultyWalking + DifficultyDressingBathing + DifficultyErrands`

Interpretation: higher FL is hypothesized to increase the probability of reporting each difficulty. This is a **theoretical reflective specification**. Since indicators are binary, assess with categorical-factor methods (e.g. probit CFA with WLSMV, if supported by chosen software), not by assuming standard continuous normal indicators. A three-indicator one-factor CFA may be just-identified, so global fit alone is insufficient to validate the construct.

## 4. Proposed Structural Hypotheses

- **H1 (measurement):** FL is reflected by the three functional difficulty items with loadings oriented positively.
- **H2 (association):** Respondents with `HadStroke=1` report higher FL on average, conditional on appropriately selected covariates. **Do not claim temporal or causal direction from cross-sectional data.**
- **H3 (exploratory):** Behavioral exposures represented by UL are associated with `HadStroke`; assess components individually before adopting a composite.
- **H4 (exploratory):** Selected cardiometabolic indicators are associated with `HadStroke`; assess individually and audit engineered hypertension proxy before adopting CB.

**Conceptual structure:** `HadStroke — FL` (association; a directional arrow from stroke history to limitations may be used only as a theory-driven model specification), while lifestyle and cardiometabolic indicators can be modeled as covariates of stroke history in a separate categorical-outcome model. Do **not** treat UL and CB as validated latent variables. Do **not** assume a mediation path such as UL → stroke → FL is causally identified.

## 5. Conceptual SEM Diagram 

```mermaid
flowchart TB
    UL["Unhealthy Lifestyle<br/>(Candidate Composite)"]
    CB["Cardiometabolic Burden<br/>(Candidate Composite)"]
    HS["HadStroke<br/>(Observed Binary Variable)"]
    FL(["Functional Limitation<br/>(Candidate Reflective Factor)"])

    DW["DifficultyWalking"]
    DD["DifficultyDressingBathing"]
    DE["DifficultyErrands"]

    UL -.->|"H3: Association"| HS
    CB -.->|"H4: Association"| HS
    HS -.->|"H2: Association"| FL

    FL -->|"H1: Loading"| DW
    FL -->|"H1: Loading"| DD
    FL -->|"H1: Loading"| DE
```


## 6. Methodological Decisions / Risks

1. Validate original CDC question wording and preprocessing codes against Data Dictionary and source dataset.
2. Check binary indicator frequencies, pairwise tetrachoric associations, and potential near-zero categories.
3. Select an estimator appropriate for categorical indicators and binary `HadStroke`; ordinary `semopy.Model.fit` is not by itself evidence that a categorical SEM has been fitted appropriately.
4. BRFSS complex survey weights, strata, and clusters may not be available in the Kaggle cleaned extract; do not claim nationally representative population inference without design variables.
5. Use confirmatory hypotheses grounded in literature; distinguish exploratory model revision from preregistered confirmatory analysis.
6. If FL is not empirically supported as one factor, retain domain-specific observed indicators or investigate a justified alternative.

## 7. Literature To Verify and Cite

- CDC BRFSS 2022 survey documentation and original questionnaire/codebook: https://www.cdc.gov/brfss/annual_data/annual_2022.html
- Washington Group Short Set on Functioning (conceptual reference for functional domains, **not validation of this exact 3-item factor**): https://www.washingtongroup-disability.com/question-sets/wg-short-set-on-functioning-wg-ss/
- WHO International Classification of Functioning, Disability and Health (ICF): https://www.who.int/standards/classifications/international-classification-of-functioning-disability-and-health

These are starting references to inspect; the team's exact model still needs directly relevant measurement and stroke/function literature before the final paper.

## . Week 1 Handoff / Next Actions

**Completed as a draft:** construct definitions, indicator mapping, measurement approach, initial hypotheses, risks and literature-search directions.  
**Not completed:** verified literature review, CFA estimation, SEM fit, fit indices, statistical results, or validation of proxy hypertension.  
**Week 2:** verify data provenance/coding; inspect distributions and associations; select categorical CFA/SEM implementation; test FL measurement model; revise model only with documented rationale.
