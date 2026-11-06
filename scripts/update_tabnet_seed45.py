"""Re-evaluate TabNet with seed 45 fully converged (max_epochs=50, patience=10),
update dl_scores.pkl, per-seed tables (Val and Test), comparison table,
bootstrap table, and all artifacts.
"""
import time
import warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch

import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

MODELS_DIR = PROJECT_ROOT / "models"
TABLES_DIR = PROJECT_ROOT / "reports" / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)

from src.data_processing import load_clean_data
from src import dl_pipeline as dl
from src import ml_xai_pipeline as ml

warnings.filterwarnings("ignore")

df = load_clean_data("data_clean.csv")
data = ml.prepare_data(df, target_col="HadStroke", seed=ml.SEED)
y_val = data["y_val"]
y_test = data["y_test"]
SEEDS = list(range(42, 47))

print("[*] Re-running TabNet ensemble with seed 45 using max_epochs=50, patience=10...")
p_val_seeds, p_test_seeds, histories, importances = [], [], [], []

for s in SEEDS:
    t0 = time.time()
    max_ep = 50 if s == 45 else 30
    pat = 10 if s == 45 else 8
    print(f"  Training TabNet seed {s} (max_epochs={max_ep}, patience={pat})...")
    model = dl.train_tabnet(
        data["Xs_train"], data["y_train"], data["Xs_val"], data["y_val"],
        seed=s, n_d=16, n_a=16, n_steps=4, gamma=1.5,
        max_epochs=max_ep, patience=pat, batch_size=4096, virtual_batch_size=512
    )
    p_val_seeds.append(model.predict_proba(np.asarray(data["Xs_val"], dtype=np.float32))[:, 1])
    p_test_seeds.append(model.predict_proba(np.asarray(data["Xs_test"], dtype=np.float32))[:, 1])
    hist = dict(model.history.history)
    b_ep = int(model.best_epoch) + 1
    histories.append(hist)
    importances.append(model.feature_importances_)
    print(f"  seed {s}: {len(hist['loss'])} epochs run, best epoch {b_ep}, best val PR-AUC: {model.best_cost:.4f} ({time.time()-t0:.1f}s)")

tabnet_importance = pd.Series(np.mean(importances, axis=0), index=data["features"]).sort_values(ascending=False)
tabnet_res = {
    "seeds": SEEDS,
    "p_val": np.mean(p_val_seeds, axis=0),
    "p_test": np.mean(p_test_seeds, axis=0),
    "p_val_seeds": p_val_seeds,
    "p_test_seeds": p_test_seeds,
    "histories": histories,
    "feature_importance": tabnet_importance
}

# Load existing MLP and LightGBM scores
old_scores = joblib.load(MODELS_DIR / "dl_scores.pkl")
mlp_w_pval, mlp_w_ptest = old_scores["MLP (weighted)"]["p_val"], old_scores["MLP (weighted)"]["p_test"]
mlp_f_pval, mlp_f_ptest = old_scores["MLP (focal)"]["p_val"], old_scores["MLP (focal)"]["p_test"]
lgb_pval, lgb_ptest = old_scores["LightGBM"]["p_val"], old_scores["LightGBM"]["p_test"]

# Fit LightGBM candidate for object packaging
lgb_candidate = ml.make_lightgbm(seed=ml.SEED)
lgb_res = ml.benchmark_candidate("LightGBM", lgb_candidate, needs_scaling=False, data=data)

# Save dl_scores.pkl with BOTH formats (nested and flat)
dl_scores_export = {
    # Nested format
    "MLP (weighted)": {"p_val": mlp_w_pval, "p_test": mlp_w_ptest},
    "MLP (focal)":    {"p_val": mlp_f_pval, "p_test": mlp_f_ptest},
    "TabNet":         {"p_val": tabnet_res["p_val"], "p_test": tabnet_res["p_test"]},
    "LightGBM":       {"p_val": lgb_res["p_val"], "p_test": lgb_res["p_test"]},
    # Flat format ("dict các mảng")
    "mlp_weighted_p_val": mlp_w_pval,
    "mlp_weighted_p_test": mlp_w_ptest,
    "mlp_focal_p_val": mlp_f_pval,
    "mlp_focal_p_test": mlp_f_ptest,
    "tabnet_p_val": tabnet_res["p_val"],
    "tabnet_p_test": tabnet_res["p_test"],
    "lightgbm_p_val": lgb_res["p_val"],
    "lightgbm_p_test": lgb_res["p_test"],
    "mlp_weighted_val": mlp_w_pval,
    "mlp_weighted_test": mlp_w_ptest,
    "mlp_focal_val": mlp_f_pval,
    "mlp_focal_test": mlp_f_ptest,
    "tabnet_val": tabnet_res["p_val"],
    "tabnet_test": tabnet_res["p_test"],
    "lightgbm_val": lgb_res["p_val"],
    "lightgbm_test": lgb_res["p_test"],
}
joblib.dump(dl_scores_export, MODELS_DIR / "dl_scores.pkl")
print("[*] Saved updated models/dl_scores.pkl with both nested and flat array keys!")

# Package all 4 models
fitted_models = {
    "LightGBM": lgb_res,
    "MLP (weighted)": ml.package_scores("MLP (weighted)", None, mlp_w_pval, mlp_w_ptest, data),
    "MLP (focal)": ml.package_scores("MLP (focal)", None, mlp_f_pval, mlp_f_ptest, data),
    "TabNet": ml.package_scores("TabNet", None, tabnet_res["p_val"], tabnet_res["p_test"], data),
}

# 1. Comparison table
comp_df = ml.results_table(fitted_models)
print("\n=== COMPARATIVE BENCHMARK (ALL 4 MODELS) ===")
print(comp_df.round(4).to_string())
comp_df.to_csv(TABLES_DIR / "dl_model_comparison.csv")

# 2. Bootstrap table
print("\n=== BOOTSTRAP 95% CONFIDENCE INTERVALS (ml.bootstrap_table) ===")
boot_df = ml.bootstrap_table(fitted_models, y_test, n_boot=500, seed=ml.SEED)
print(boot_df.to_string())
boot_df.to_csv(TABLES_DIR / "dl_bootstrap_ci.csv")

# 3. TabNet Seed table (Test and Val)
print("\n=== TABNET SEED TABLE (TEST SET) ===")
tabnet_test_tbl = dl.seed_table(y_test, tabnet_res["p_test_seeds"], SEEDS)
print(tabnet_test_tbl.round(4).to_string())

print("\n=== TABNET SEED TABLE (VALIDATION SET) ===")
tabnet_val_tbl = dl.seed_table(y_val, tabnet_res["p_val_seeds"], SEEDS)
print(tabnet_val_tbl.round(4).to_string())

print("\n[V] Updated all TabNet benchmark tables successfully!")
