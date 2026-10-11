import pandas as pd
import semopy

def get_clinical_sem_syntax():
    """Trả về cú pháp lý thuyết 3 biến tiềm ẩn chuẩn dịch tễ học."""
    syntax = """
    # 1. Measurement Model (Mô hình đo lường CFA)
    Lifestyle =~ SmokerStatus + ECigaretteUsage + AlcoholDrinkers + PhysicalActivities + SleepHours
    CardioRisk =~ HighBloodPressure + HadHeartAttack + HadAngina + HadDiabetes + BMI
    HealthImpairment =~ GeneralHealth + PhysicalHealthDays + DifficultyWalking

    # 2. Structural Model (Mô hình đường dẫn nhân quả)
    CardioRisk ~ Lifestyle
    HealthImpairment ~ CardioRisk + Lifestyle
    HadStroke ~ CardioRisk + HealthImpairment
    """
    return syntax

def fit_sem_model(df, syntax=None):
    """Estimate SEM model parameters."""
    if syntax is None:
        syntax = get_clinical_sem_syntax()
    model = semopy.Model(syntax)
    model.fit(df)
    return model

def extract_sem_results(model):
    """Extract estimated path coefficients: beta, z-value, and p-value."""
    estimates = model.inspect()
    return estimates

def get_fit_indices(model):
    """Calculate model fit indices: CFI, TLI, RMSEA."""
    stats = semopy.calc_stats(model)
    return stats
