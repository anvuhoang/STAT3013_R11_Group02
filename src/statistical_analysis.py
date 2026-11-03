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

def cohens_d(x1, x0):
    """Cohen's d with pooled standard deviation (x1 minus x0)."""
    n1, n0 = len(x1), len(x0)
    pooled = np.sqrt(((n1 - 1) * np.var(x1, ddof=1) + (n0 - 1) * np.var(x0, ddof=1)) / (n1 + n0 - 2))
    return (np.mean(x1) - np.mean(x0)) / pooled

def run_two_sample_ttest(df, numeric_col, group_col="HadStroke"):
    """Welch t-test and Mann-Whitney U (group 1 vs group 0) with Cohen's d and rank-biserial r."""
    group0 = df[df[group_col] == 0][numeric_col]
    group1 = df[df[group_col] == 1][numeric_col]

    t_stat, p_val = stats.ttest_ind(group1, group0, equal_var=False)
    u_stat, u_p = stats.mannwhitneyu(group1, group0, alternative='two-sided')
    return {
        'Feature': numeric_col,
        'Mean_No_Stroke': np.round(group0.mean(), 2),
        'Mean_Stroke': np.round(group1.mean(), 2),
        't_statistic': np.round(t_stat, 2),
        'p_value': p_val,
        'U_statistic': u_stat,
        'U_p_value': u_p,
        'Cohens_d': np.round(cohens_d(group1, group0), 3),
        'Rank_biserial_r': np.round(2 * u_stat / (len(group1) * len(group0)) - 1, 3)
    }

def run_one_way_anova(df, numeric_col, group_col="AgeCategory"):
    """Classic and Welch one-way ANOVA with eta-squared."""
    groups = [group[numeric_col].values for _, group in df.groupby(group_col)]
    f_stat, p_val = stats.f_oneway(*groups)
    welch_f, welch_df1, welch_df2, welch_p = welch_anova(groups)
    grand = np.concatenate(groups).mean()
    ss_between = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    ss_total = sum(((g - grand) ** 2).sum() for g in groups)
    return {
        'Feature': numeric_col,
        'Group_By': group_col,
        'F_Statistic': np.round(f_stat, 2),
        'p_value': p_val,
        'Welch_F': np.round(welch_f, 2),
        'Welch_df': (welch_df1, np.round(welch_df2, 1)),
        'Welch_p_value': welch_p,
        'Eta_squared': np.round(ss_between / ss_total, 4),
        'Significance': "Significant (p < 0.05)" if p_val < 0.05 else "Not Significant"
    }

def welch_anova(groups):
    """Welch's heteroscedastic one-way ANOVA. Returns (F, df1, df2, p)."""
    k = len(groups)
    n = np.array([len(g) for g in groups])
    m = np.array([g.mean() for g in groups])
    w = n / np.array([g.var(ddof=1) for g in groups])
    m_w = (w * m).sum() / w.sum()
    a = (w * (m - m_w) ** 2).sum() / (k - 1)
    lam = ((1 - w / w.sum()) ** 2 / (n - 1)).sum()
    b = 1 + 2 * (k - 2) / (k ** 2 - 1) * lam
    df2 = (k ** 2 - 1) / (3 * lam)
    f = a / b
    return f, k - 1, df2, stats.f.sf(f, k - 1, df2)

def games_howell(df, numeric_col, group_col):
    """Games-Howell post-hoc test for all pairs of groups (unequal variances and sizes)."""
    summary = df.groupby(group_col)[numeric_col].agg(['mean', 'var', 'count'])
    levels = list(summary.index)
    k = len(levels)
    rows = []
    for i in range(k):
        for j in range(i + 1, k):
            a, b = summary.loc[levels[i]], summary.loc[levels[j]]
            se2_a, se2_b = a['var'] / a['count'], b['var'] / b['count']
            diff = a['mean'] - b['mean']
            se = np.sqrt(se2_a + se2_b)
            dof = (se2_a + se2_b) ** 2 / (se2_a ** 2 / (a['count'] - 1) + se2_b ** 2 / (b['count'] - 1))
            q = abs(diff) / se * np.sqrt(2)
            rows.append({
                'Group_A': levels[i], 'Group_B': levels[j],
                'Mean_Diff': np.round(diff, 3),
                '95% CI Lower': np.round(diff - stats.studentized_range.ppf(0.95, k, dof) / np.sqrt(2) * se, 3),
                '95% CI Upper': np.round(diff + stats.studentized_range.ppf(0.95, k, dof) / np.sqrt(2) * se, 3),
                'p_value': stats.studentized_range.sf(q, k, dof)
            })
    return pd.DataFrame(rows)

def cochran_armitage_trend(cases, totals, scores=None):
    """Cochran-Armitage test for a linear trend in proportions. Returns (z, two-sided p)."""
    cases, totals = np.asarray(cases, float), np.asarray(totals, float)
    scores = np.arange(len(cases), dtype=float) if scores is None else np.asarray(scores, float)
    p_bar = cases.sum() / totals.sum()
    t = (scores * (cases - totals * p_bar)).sum()
    var = p_bar * (1 - p_bar) * ((totals * scores ** 2).sum() - (totals * scores).sum() ** 2 / totals.sum())
    z = t / np.sqrt(var)
    return z, 2 * stats.norm.sf(abs(z))

def standardized_mean_difference(x1, x0):
    """Standardized mean difference between two samples (balance diagnostic)."""
    return (np.mean(x1) - np.mean(x0)) / np.sqrt((np.var(x1, ddof=1) + np.var(x0, ddof=1)) / 2)
