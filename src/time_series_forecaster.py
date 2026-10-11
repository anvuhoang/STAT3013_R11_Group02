import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller
from sklearn.metrics import mean_squared_error, mean_absolute_error

def test_stationarity_adf(timeseries):
    """Test stationarity using Augmented Dickey-Fuller (ADF) Test."""
    result = adfuller(timeseries.dropna())
    return {
        'ADF_Statistic': np.round(result[0], 4),
        'p_value': np.round(result[1], 4),
        'Lags_Used': result[2],
        'Observations': result[3],
        'Is_Stationary': "Yes (p < 0.05)" if result[1] < 0.05 else "No (p >= 0.05)"
    }

def calculate_time_series_metrics(y_true, y_pred):
    """Calculate time-series evaluation metrics: RMSE, MAE, MAPE."""
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    return {
        'RMSE': np.round(rmse, 2),
        'MAE': np.round(mae, 2),
        'MAPE (%)': np.round(mape, 2)
    }
