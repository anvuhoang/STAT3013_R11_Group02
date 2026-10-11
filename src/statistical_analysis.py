import numpy as np
import pandas as pd
from scipy import stats

def compute_descriptive_stats(df, numeric_cols):
    """Compute descriptive statistics for numeric variables."""
    results = []
    for col in numeric_cols:
        if col in df.columns:
            s = df[col]
            results.append({
                'Feature': col,
                'Mean': np.round(s.mean(), 2),
                'Std': np.round(s.std(), 2),
                'Median': np.round(s.median(), 2),
                'IQR': np.round(s.quantile(0.75) - s.quantile(0.25), 2),
                'Skewness': np.round(s.skew(), 2),
                'Kurtosis': np.round(s.kurtosis(), 2)
            })
    return pd.DataFrame(results)

def calculate_cramers_v(contingency_table):
    """Compute Cramer's V effect size for Chi-square test."""
    chi2 = stats.chi2_contingency(contingency_table)[0]
    n = contingency_table.sum().sum()
    r, k = contingency_table.shape
    return np.sqrt(chi2 / (n * (min(r, k) - 1)))

def run_chi_square_test(df, col, target_col="HadStroke"):
    """Run Chi-square test for independence and compute Cramer's V."""
    contingency = pd.crosstab(df[col], df[target_col])
    chi2, p_val, dof, _ = stats.chi2_contingency(contingency)
    cramers_v = calculate_cramers_v(contingency)
    return {
        'Feature': col,
        'Chi2_Statistic': np.round(chi2, 2),
        'Degrees_of_Freedom': dof,
        'p_value': p_val,
        'Cramers_V': np.round(cramers_v, 4),
        'Significance': "Significant (p < 0.05)" if p_val < 0.05 else "Not Significant"
    }

def run_two_sample_ttest(df, numeric_col, group_col="HadStroke"):
    """Run Independent Two-Sample T-test to compare two disease groups."""
    group0 = df[df[group_col] == 0][numeric_col]
    group1 = df[df[group_col] == 1][numeric_col]
    
    # Test for equal variances using Levene test
    _, levene_p = stats.levene(group0, group1)
    equal_var = levene_p > 0.05
    
    t_stat, p_val = stats.ttest_ind(group1, group0, equal_var=equal_var)
    return {
        'Feature': numeric_col,
        'Mean_No_Stroke': np.round(group0.mean(), 2),
        'Mean_Stroke': np.round(group1.mean(), 2),
        't_statistic': np.round(t_stat, 2),
        'p_value': p_val,
        'Equal_Variance_Assumed': equal_var
    }

def run_one_way_anova(df, numeric_col, group_col="AgeCategory"):
    """Run One-Way ANOVA to compare across multiple stratified groups."""
    groups = [group[numeric_col].values for _, group in df.groupby(group_col)]
    f_stat, p_val = stats.f_oneway(*groups)
    return {
        'Feature': numeric_col,
        'Group_By': group_col,
        'F_Statistic': np.round(f_stat, 2),
        'p_value': p_val,
        'Significance': "Significant (p < 0.05)" if p_val < 0.05 else "Not Significant"
    }
