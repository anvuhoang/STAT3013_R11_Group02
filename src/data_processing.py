import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def get_project_root():
    """Automatically determine the project root directory."""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.dirname(current_dir)

def load_clean_data(filename="data_clean.csv"):
    """Load clean data."""
    root = get_project_root()
    path = os.path.join(root, "data", "processed", filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Could not find the file at {path}. Run notebook 00 first!")
    df = pd.read_csv(path)
    return df

def split_and_prepare_data(df, target_col="HadStroke", test_size=0.2, random_state=42):
    """
    Split the dataset into Train and Test with Stratified sampling
    to maintain the stroke label ratio ~4.1%.
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"[*] Split data: Train={len(X_train):,} samples | Test={len(X_test):,} samples")
    return X_train, X_test, y_train, y_test

def split_train_val_test(df, target_col="HadStroke", val_size=0.16, test_size=0.2, random_state=42):
    """
    Shared 64/16/20 stratified split. The test set is identical to split_and_prepare_data();
    validation is carved out of the remaining training data.
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=val_size / (1 - test_size), random_state=random_state, stratify=y_rest
    )
    print(f"[*] Split data: Train={len(X_train):,} | Val={len(X_val):,} | Test={len(X_test):,} samples")
    return X_train, X_val, X_test, y_train, y_val, y_test

def scale_continuous_features(X_train, X_test, cols_to_scale=None):
    """Standardize continuous variables using StandardScaler (avoid data leakage)."""
    if cols_to_scale is None:
        cols_to_scale = ['BMI', 'PhysicalHealthDays', 'MentalHealthDays', 'SleepHours', 
                         'HeightInMeters', 'WeightInKilograms']
    
    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    
    valid_cols = [c for c in cols_to_scale if c in X_train.columns]
    X_train_scaled[valid_cols] = scaler.fit_transform(X_train[valid_cols])
    X_test_scaled[valid_cols] = scaler.transform(X_test[valid_cols])
    
    return X_train_scaled, X_test_scaled, scaler
