import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

def fit_multivariate_logistic(X, y):
    """Initializing and training a statistically standard Logistic Regression model."""
    X_const = sm.add_constant(X)
    logit_model = sm.Logit(y, X_const)
    results = logit_model.fit(disp=False)
    return results

def extract_odds_ratios(logit_results):
    """Extract beta coefficients, Odds Ratios (exp(beta)), and 95% CI confidence intervals."""
    params = logit_results.params
    conf = logit_results.conf_int()
    conf['OR'] = params
    conf.columns = ['95% CI Lower', '95% CI Upper', 'Coefficient']
    
    or_df = np.exp(conf)
    or_df['p_value'] = logit_results.pvalues
    or_df['Std_Error'] = logit_results.bse
    return or_df.round(4)

def check_vif(X):
    """Calculate the Variance Inflation Factor (VIF) to check for multicollinearity."""
    X_const = sm.add_constant(X)
    vif_data = pd.DataFrame()
    vif_data["Feature"] = X_const.columns
    vif_data["VIF"] = [variance_inflation_factor(X_const.values, i) for i in range(X_const.shape[1])]
    vif_data["Status"] = vif_data["VIF"].apply(lambda v: "OK (<5)" if v < 5 else "Warning (>=5)")
    return vif_data.round(2)
