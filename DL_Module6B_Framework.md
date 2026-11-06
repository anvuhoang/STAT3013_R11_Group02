# Module 6B Deliverable — Deep Learning Theoretical & Empirical Framework

**Project:** Analyzing Cardio-Hypertensive Risk Factors and Forecasting Stroke Occurrence  
**Dataset:** CDC BRFSS 2022-derived cleaned dataset (244,530 observations; stroke prevalence ~4.09%, imbalance ratio 1:23.45)  
**Contributors:** Hữu Thắng (MLP Architectures & Loss Formulations), Hoàng Ân (TabNet Implementation)  
**Status:** Completed, verified, and pre-rendered in `notebooks/deep_learning.ipynb`.

---

## 1. Objective

To benchmark deep neural architectures (Multi-Layer Perceptrons and TabNet) against gradient-boosted decision trees (LightGBM) for predicting stroke history under extreme class imbalance. The framework establishes:
1. The inductive biases of feedforward neural networks versus sparse attention tabular networks on survey data.
2. The empirical trade-offs between cost-sensitive Weighted Binary Cross-Entropy and Focal Loss ($\gamma = 2.0$).
3. Five-seed ensemble stability and variance reduction across independent random initializations.
4. Feature importance alignment between TabNet's aggregate attention masks and LightGBM's TreeSHAP values.

---

## 2. Feature Representation & Input Mapping

All models ingest the standardized feature matrix `data['Xs_*']` across 25 predictor variables:

| Domain | Predictor Variables | Type / Encoding | Preprocessing | Clinical / Theoretical Rationale |
|---|---|---|---|---|
| **Demographics** | `Sex`, `AgeCategory`, 4 Race/Ethnicity one-hot indicators (`Hispanic`, `Multiracial`, `Other_race`, `White_only`) | Binary / Ordinal | Standardized (`Xs_*`) | Key non-modifiable epidemiological risk drivers; age is the strongest population predictor. |
| **Lifestyle & Habits** | `SmokerStatus`, `ECigaretteUsage`, `AlcoholDrinkers`, `PhysicalActivities`, `SleepHours` | Binary / Ordinal / Continuous | Standardized (`Xs_*`) | Modifiable behavioral exposures linked to vascular health and endothelial integrity. |
| **Cardiovascular Comorbidities** | `HadHeartAttack`, `HadAngina`, `HadDiabetes`, `HadKidneyDisease`, `HadCOPD`, `HadAsthma`, `HadArthritis`, `HadSkinCancer`, `HadDepressiveDisorder` | Binary (0/1) | Standardized (`Xs_*`) | Major systemic comorbidities with known vascular, microvascular, or inflammatory etiologies. |
| **Self-Rated Health** | `GeneralHealth`, `PhysicalHealthDays`, `MentalHealthDays` | Ordinal / Continuous | Standardized (`Xs_*`) | Subjective symptom perception and functional burden preceding clinical stroke diagnosis. |
| **Vascular Proxy** | `HighBloodPressure` | Binary (0/1 engineered) | Standardized (`Xs_*`) | Rule-based proxy for hypertension risk (audited in ML notebook). |

> **Embedding Layer Decision**: All input features are binary (0/1) or ordered discrete categories with low cardinalities ($\le 13$ for `AgeCategory`, $\le 5$ for `GeneralHealth`). Categorical embedding layers (`nn.Embedding`) would introduce excessive unregularized parameters without semantic distance benefits. Continuous standardization (`StandardScaler` fitted strictly on `Train`) preserves monotonic ordering and stabilizes gradient propagation.

---

## 3. Mathematical Formulations & Architecture Specifications

### 3.1. PyTorch Multi-Layer Perceptron (MLP)
- **Layer Topology**: Fully connected feedforward network:
  $$\mathbf{h}_1 = \text{ReLU}\left(\text{BatchNorm}\left(\mathbf{W}_1 \mathbf{x} + \mathbf{b}_1\right)\right), \quad \mathbf{h}_1 \in \mathbb{R}^{128}$$
  $$\mathbf{h}_2 = \text{ReLU}\left(\text{BatchNorm}\left(\mathbf{W}_2 \mathbf{h}_1 + \mathbf{b}_2\right)\right), \quad \mathbf{h}_2 \in \mathbb{R}^{64}$$
  $$z = \mathbf{w}_3^T \mathbf{h}_2 + b_3, \quad z \in \mathbb{R}$$
- **Regularization**: `Dropout(p=0.3)` applied immediately following each hidden activation layer.
- **Optimization**: AdamW optimizer ($\text{lr} = 10^{-3}$, $\beta = (0.9, 0.999)$, weight decay $= 10^{-4}$), mini-batch size $= 1024$, maximum 40 epochs.
- **Early Stopping**: Monitored on validation PR-AUC with `patience = 6` epochs, restoring the best model checkpoint.

### 3.2. Cost-Sensitive Loss Formulations

#### 1. Weighted Binary Cross-Entropy Loss
$$\mathcal{L}_{\text{BCE}}(y, z) = -\left[ w \cdot y \log(\sigma(z)) + (1 - y) \log(1 - \sigma(z)) \right]$$
where $\sigma(z) = \frac{1}{1 + e^{-z}}$ represents predicted stroke probability, and $w = \frac{N_-}{N_+} \approx 23.45$ equalizes gradient contributions between the positive stroke class and negative majority class.

#### 2. Focal Loss with Imbalance Weighting
$$\mathcal{L}_{\text{Focal}}(p_t) = -\alpha_t (1 - p_t)^\gamma \log(p_t)$$
where:
$$p_t = \begin{cases} \sigma(z) & \text{if } y = 1 \\ 1 - \sigma(z) & \text{if } y = 0 \end{cases}, \qquad \alpha_t = \begin{cases} w & \text{if } y = 1 \\ 1.0 & \text{if } y = 0 \end{cases}$$
The focusing parameter $\gamma = 2.0$ downweights easy negatives ($p_t \to 1$), dynamically focusing backpropagation updates on ambiguous or hard-to-classify patient profiles.

### 3.3. PyTorch TabNet Architecture
- **Attentive Decision Steps**: TabNet employs sequential decision steps ($n_{\text{steps}} = 4$) with feature transformer dimension $n_d = 16$ and attention transformer dimension $n_a = 16$.
- **Sparse Feature Selection**: Mask $\mathbf{M}[i] \in \mathbb{R}^D$ is generated via Sparsemax at step $i$, enforcing sparse feature selection with relaxation factor $\gamma = 1.5$.
- **Imbalance Handling**: Weighted Cross-Entropy Loss with class weights $[1.0, 23.45]$.
- **Training Protocol**: Uniform across all 5 seeds: mini-batch size $= 4096$, virtual batch size $= 512$, early stopping on validation PR-AUC with `patience = 10` (max 50 epochs).

---

## 4. End-to-End Pipeline Architecture

```mermaid
flowchart TD
    Raw["Clean BRFSS Survey<br/>(N = 244,530)"] --> Split["Stratified Split (64/16/20)<br/>Train=156,499 | Val=39,125 | Test=48,906"]
    
    Split --> Scl["StandardScaler<br/>(Fit on Train only)"]
    Scl --> Feat["25 Normalized Features<br/>Xs_train, Xs_val, Xs_test"]

    subgraph DL_Ensemble ["Deep Learning 5-Seed Ensemble (Seeds 42–46)"]
        Feat --> MLP_W["MLP (Weighted BCE)<br/>25->128->64->1 | w=23.45"]
        Feat --> MLP_F["MLP (Focal Loss)<br/>gamma=2.0 | alpha=23.45"]
        Feat --> TabNet["TabNet Classifier<br/>n_d=16, n_a=16, steps=4"]
    end

    subgraph Baseline ["Tree Benchmark"]
        Feat --> LGBM["LightGBM Classifier<br/>class_weight='balanced'"]
    end

    MLP_W --> Ens_W["Average Probabilities<br/>p_test_MLP_W"]
    MLP_F --> Ens_F["Average Probabilities<br/>p_test_MLP_F"]
    TabNet --> Ens_T["Average Probabilities<br/>p_test_TabNet"]
    LGBM --> Out_L["Single Best Seed<br/>p_test_LGBM"]

    subgraph Val_Tuning ["Validation Calibration & Thresholding"]
        Ens_W & Ens_F & Ens_T & Out_L --> Thresh["Decision Threshold<br/>max(T) s.t. Val Recall >= 0.75"]
        Ens_W & Ens_F & Ens_T & Out_L --> Calib["Isotonic Regression<br/>Fitted on Val Probabilities"]
    end

    Thresh --> Eval["Test-Set Evaluation<br/>Accuracy, Balanced Acc, Precision, Recall"]
    Calib --> Prob["Calibrated Risk Estimates<br/>Brier Score (Calibrated vs Raw)"]
    Eval & Prob --> Boot["500 Percentile Bootstrap<br/>95% Confidence Intervals"]
    Ens_W & Ens_F & Ens_T & Out_L --> Store[("models/dl_scores.pkl<br/>Reusable Probability Cache")]
```

---

## 5. Empirical Benchmark Results

### 5.1. Per-Seed Stability & Variance ($N=5$ Seeds, Sample Std $\text{ddof}=1$)

#### Test Set Performance
| Seed / Metric | MLP (Weighted BCE)<br/>ROC-AUC \| PR-AUC | MLP (Focal Loss)<br/>ROC-AUC \| PR-AUC | TabNet (Sparse Attention)<br/>ROC-AUC \| PR-AUC |
|:---|:---:|:---:|:---:|
| **seed 42** | 0.8136 \| 0.1772 | 0.8135 \| 0.1776 | 0.7990 \| 0.1431 |
| **seed 43** | 0.8137 \| 0.1767 | 0.8137 \| 0.1763 | 0.7985 \| 0.1494 |
| **seed 44** | 0.8134 \| 0.1763 | 0.8123 \| 0.1764 | 0.8048 \| 0.1520 |
| **seed 45** | 0.8132 \| 0.1777 | 0.8139 \| 0.1794 | 0.8041 \| 0.1553 |
| **seed 46** | 0.8137 \| 0.1782 | 0.8149 \| 0.1792 | 0.8062 \| 0.1518 |
| **Mean** | **0.8135 \| 0.1772** | **0.8137 \| 0.1778** | **0.8025 \| 0.1503** |
| **Sample Std ($s$)** | **0.0002 \| 0.0008** | **0.0009 \| 0.0015** | **0.0035 \| 0.0046** |

#### Validation Set Performance
| Model | Val ROC-AUC ($\text{mean} \pm s$) | Val PR-AUC ($\text{mean} \pm s$) |
|:---|:---:|:---:|
| **MLP (Weighted BCE)** | $0.8139 \pm 0.0006$ | $0.1771 \pm 0.0004$ |
| **MLP (Focal Loss)** | $0.8141 \pm 0.0004$ | $0.1778 \pm 0.0009$ |
| **TabNet** | $0.8092 \pm 0.0013$ | $0.1585 \pm 0.0028$ |

> **Variance Analysis**:
> - MLP with weighted BCE exhibits near-zero cross-seed variance ($\text{std} = 0.0008$ on PR-AUC, $\text{std} = 0.0002$ on ROC-AUC).
> - TabNet early-stopped cleanly across all seeds between epochs 19 and 42 (effective patience 10), yielding $\text{std} = 0.0046$ on PR-AUC.

---

### 5.2. Test-Set Comparative Benchmark (Ensemble Predictions, $N=48,906$)

| Model | Val Threshold | Val PR-AUC | Accuracy | Balanced Acc | Precision | Recall | ROC-AUC | PR-AUC | Brier (Raw) | Brier (Calibrated) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **MLP (focal)** | 0.5214 | 0.1771 | **0.7398** | **0.7401** | **0.1082** | 0.7405 | **0.8145** | **0.1792** | 0.1940 | **0.0363** |
| **MLP (weighted)** | 0.5553 | 0.1770 | 0.7375 | 0.7365 | 0.1067 | 0.7355 | 0.8143 | 0.1783 | 0.1834 | 0.0364 |
| **LightGBM** | 0.5263 | 0.1733 | 0.7300 | 0.7381 | 0.1053 | **0.7470** | 0.8137 | 0.1741 | **0.1773** | 0.0364 |
| **TabNet** | 0.5407 | 0.1679 | 0.7303 | 0.7311 | 0.1037 | 0.7320 | 0.8089 | 0.1616 | 0.1860 | 0.0366 |

---

### 5.3. Bootstrap 95% Confidence Intervals (500 Test Resamples)

| Model | PR-AUC [95% CI] | ROC-AUC [95% CI] | Recall [95% CI] | Precision [95% CI] |
|---|:---:|:---:|:---:|:---:|
| **LightGBM** | 0.174 [0.161, 0.189] | 0.814 [0.805, 0.822] | 0.747 [0.729, 0.765] | 0.105 [0.100, 0.111] |
| **MLP (weighted)** | 0.178 [0.165, 0.195] | 0.814 [0.806, 0.822] | 0.736 [0.715, 0.754] | 0.107 [0.102, 0.112] |
| **MLP (focal)** | **0.179 [0.166, 0.195]** | **0.814 [0.806, 0.823]** | 0.741 [0.719, 0.760] | **0.108 [0.103, 0.114]** |
| **TabNet** | 0.162 [0.149, 0.175] | 0.809 [0.800, 0.818] | 0.732 [0.712, 0.750] | 0.104 [0.099, 0.109] |

---

### 5.4. Interpretability Alignment: TabNet Attention vs LightGBM TreeSHAP

| Rank | TabNet Feature | TabNet Attention Weight | LightGBM Feature | LightGBM Mean(\|SHAP\|) |
|:---:|---|:---:|---|:---:|
| **1** | `AgeCategory` | **0.2634** | `AgeCategory` | **0.5774** |
| **2** | `GeneralHealth` | **0.1841** | `GeneralHealth` | **0.3270** |
| **3** | `HadDiabetes` | **0.0766** | `HighBloodPressure` | **0.3193** |
| **4** | `Sex` | **0.0633** | `PhysicalHealthDays` | **0.1073** |
| **5** | `HadHeartAttack` | **0.0592** | `SmokerStatus` | **0.0980** |

> **Epidemiological Consensus**: Both architectures strongly identify `AgeCategory` and `GeneralHealth` as the two dominant non-linear risk determinants. TabNet prioritizes discrete clinical conditions (`HadDiabetes`, `HadHeartAttack`), whereas LightGBM places heavier attribution on cumulative lifestyle burdens (`PhysicalHealthDays`, `SmokerStatus`).

---

## 6. Methodological Decisions & Limitations

1. **No Resampling (No SMOTE / Undersampling)**: Synthetic oversampling distort joint probability densities of discrete categorical survey variables. Class weighting and Focal Loss address the 23.45:1 imbalance purely through gradient scaling, preserving natural incidence calibration.
2. **Strict Validation Tuning**: Decision threshold selection ($\text{Recall} \ge 0.75$) and Isotonic Calibration are strictly fitted on the validation set (`Xs_val`, `y_val`). No test set leakage occurs.
3. **Cross-Sectional Nature of BRFSS**: The label `HadStroke` records personal lifetime stroke history. The models quantify cross-sectional associative risk profiles rather than prospectively incident stroke prediction.
4. **Survey Sampling Weights**: BRFSS complex survey weights are omitted in the standardized benchmark extract, representing sample-level rather than nationally representative weighted inferences.

---

## 7. Key Literature & References

- **Focal Loss**: Lin, T. Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). *Focal loss for dense object detection*. IEEE International Conference on Computer Vision (ICCV), 2980-2988.
- **TabNet**: Arik, S. Ö., & Pfister, T. (2021). *TabNet: Attentive interpretable tabular learning*. Proceedings of the AAAI Conference on Artificial Intelligence, 35(8), 6679-6687.
- **TreeSHAP**: Lundberg, S. M., & Lee, S. I. (2017). *A unified approach to interpreting model predictions*. Advances in Neural Information Processing Systems (NeurIPS), 30, 4765-4774.
- **Isotonic Calibration**: Zadrozny, B., & Elkan, C. (2002). *Transforming classifier scores into accurate multiclass probability estimates*. ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD), 694-699.
- **CDC BRFSS Survey Documentation**: Centers for Disease Control and Prevention (2022). *Behavioral Risk Factor Surveillance System Survey Data and Codebook*. Atlanta, Georgia: U.S. Department of Health and Human Services.

---

## 8. Deliverable Handoff Checklist

- [x] **PyTorch MLP**: Both Weighted BCE and Focal Loss trained across 5 seeds (42–46), early stopping on Val PR-AUC (patience 6).
- [x] **PyTorch TabNet**: All 5 seeds trained with identical configuration (`max_epochs=50`, `patience=10`, `gamma=1.5`).
- [x] **Benchmark LightGBM**: Fitted via `ml.benchmark_candidate` using `ml.make_lightgbm(seed=SEED)`.
- [x] **Output Tables**: Per-seed table ($N-1$ sample std `ddof=1`), 4-model comparison table, and 95% bootstrap CI table generated and verified.
- [x] **Figures Exported**: All 5 diagnostic figures saved to `reports/figures/machine_learning/`.
- [x] **Cache Exported**: `models/dl_scores.pkl` containing validation and test probabilities for all models.
- [x] **Notebook Synchronized**: `notebooks/deep_learning.ipynb` rewritten in concise English matching `notebooks/machine_learning.ipynb`.

