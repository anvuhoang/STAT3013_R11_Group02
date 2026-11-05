"""Training and Evaluation Benchmark for Stroke Risk Classification:
LightGBM vs PyTorch MLP (Weighted Loss) vs PyTorch MLP (Focal Loss) vs TabNet.

Runs 5 seeds (42-46) per deep learning architecture, evaluates on the common
64/16/20 split, compares with LightGBM on the test set, generates tables,
bootstrap 95% CIs, visualizations, and exports predictions to models/dl_scores.pkl.
"""
import os
import sys
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score,
                             confusion_matrix, precision_recall_curve,
                             roc_auc_score, roc_curve)
import torch

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_processing import load_clean_data
from src import dl_pipeline as dl
from src import ml_xai_pipeline as ml

warnings.filterwarnings("ignore")

MODELS_DIR = PROJECT_ROOT / "models"
FIG_DIR = PROJECT_ROOT / "reports" / "figures" / "machine_learning"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = list(range(42, 47))  # 42, 43, 44, 45, 46

# Formatting & styling
plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
})

COLORS = {
    "LightGBM": "#2a78d6",       # Blue
    "MLP (weighted)": "#eb6834", # Orange
    "MLP (focal)": "#9b59b6",    # Purple
    "TabNet": "#1baf7a",         # Emerald Green
}


def print_banner(text):
    print("\n" + "=" * 78, flush=True)
    print(f" {text}", flush=True)
    print("=" * 78, flush=True)


def main():
    print_banner("1. DEVICE & ENVIRONMENT VERIFICATION")
    device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device_desc = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[*] PyTorch Version : {torch.__version__}")
    print(f"[*] Computation Device: {device_name.upper()} ({device_desc})")
    print(f"[*] Seeds to evaluate: {SEEDS}")
    print(f"[*] Output directory for figures: {FIG_DIR.relative_to(PROJECT_ROOT)}")
    print(f"[*] Output directory for models : {MODELS_DIR.relative_to(PROJECT_ROOT)}")

    print_banner("2. DATA LOADING & PREPARATION")
    df = load_clean_data("data_clean.csv")
    data = ml.prepare_data(df, target_col="HadStroke", seed=ml.SEED)
    y_test = data["y_test"]
    pos_weight = ml.compute_pos_weight(data["y_train"])
    print(f"[*] Training samples   : {len(data['y_train']):,} (stroke pos_weight = {pos_weight:.2f})")
    print(f"[*] Validation samples : {len(data['y_val']):,}")
    print(f"[*] Test samples       : {len(data['y_test']):,}")
    print(f"[*] Features (25 cols) : {data['features']}")

    print_banner("3. BENCHMARK BASELINE: LIGHTGBM")
    t0 = time.time()
    lgb_candidate = ml.make_lightgbm(seed=ml.SEED)
    lgb_result = ml.benchmark_candidate("LightGBM", lgb_candidate, needs_scaling=False, data=data)
    print(f"[*] LightGBM fitted in {time.time() - t0:.2f}s")
    print(f"    - Val PR-AUC   : {lgb_result['val_pr_auc']:.4f}")
    print(f"    - Test PR-AUC  : {lgb_result['metrics']['PR-AUC']:.4f}")
    print(f"    - Test ROC-AUC : {lgb_result['metrics']['ROC-AUC']:.4f}")
    print(f"    - Threshold    : {lgb_result['threshold']:.3f}")

    print("[*] Computing LightGBM TreeSHAP global feature importance...")
    explainer, shap_vals = ml.compute_shap(lgb_result["model"], data["X_test"].sample(5000, random_state=ml.SEED))
    lgb_shap_importance = pd.Series(
        np.mean(np.abs(shap_vals), axis=0),
        index=data["features"]
    ).sort_values(ascending=False)
    print("    Top 5 LightGBM features by mean(|SHAP|):")
    for rank, (feat, val) in enumerate(lgb_shap_importance.head(5).items(), 1):
        print(f"      {rank}. {feat:<28} : {val:.4f}")

    print_banner("4. PYTORCH MLP (WEIGHTED BCE LOSS) - 5 SEED ENSEMBLE")
    print("[*] Architecture: 25 -> 128 (BN, ReLU, Dropout 0.3) -> 64 (BN, ReLU, Dropout 0.3) -> 1")
    print(f"[*] Loss: BCEWithLogitsLoss(pos_weight={pos_weight:.2f}), Optimizer: AdamW (lr=1e-3, wd=1e-4)")
    t0 = time.time()
    mlp_w_res = dl.train_mlp_ensemble(
        data,
        seeds=SEEDS,
        loss="weighted",
        batch_size=1024,
        max_epochs=40,
        patience=6,
        lr=1e-3,
        weight_decay=1e-4,
        verbose=True
    )
    print(f"[*] MLP (weighted) ensemble completed in {time.time() - t0:.1f}s")

    print_banner("5. PYTORCH MLP (FOCAL LOSS, gamma=2.0) - 5 SEED ENSEMBLE")
    print(f"[*] Loss: Focal Loss (gamma=2.0, pos_weight={pos_weight:.2f}), Optimizer: AdamW (lr=1e-3, wd=1e-4)")
    t0 = time.time()
    mlp_f_res = dl.train_mlp_ensemble(
        data,
        seeds=SEEDS,
        loss="focal",
        focal_gamma=2.0,
        batch_size=1024,
        max_epochs=40,
        patience=6,
        lr=1e-3,
        weight_decay=1e-4,
        verbose=True
    )
    print(f"[*] MLP (focal) ensemble completed in {time.time() - t0:.1f}s")

    print_banner("6. PYTORCH TABNET - 5 SEED ENSEMBLE")
    print("[*] TabNetClassifier: n_d=16, n_a=16, n_steps=4, gamma=1.5")
    print(f"[*] Loss: CrossEntropyLoss(weight=[1.0, {pos_weight:.2f}]), early-stopping on validation PR-AUC")
    t0 = time.time()
    tabnet_res = dl.train_tabnet_ensemble(
        data,
        seeds=SEEDS,
        n_d=16,
        n_a=16,
        n_steps=4,
        gamma=1.5,
        max_epochs=50,
        patience=10,
        batch_size=4096,
        virtual_batch_size=512,
        device_name=device_name,
        verbose=True
    )
    print(f"[*] TabNet ensemble completed in {time.time() - t0:.1f}s")

    print_banner("7. FEATURE IMPORTANCE: TABNET vs LIGHTGBM SHAP (TOP 5)")
    tabnet_top5 = tabnet_res["feature_importance"].head(5)
    lgb_top5 = lgb_shap_importance.head(5)

    feat_comp_rows = []
    for i in range(5):
        feat_comp_rows.append({
            "Rank": i + 1,
            "TabNet Feature": tabnet_top5.index[i],
            "TabNet Importance": f"{tabnet_top5.iloc[i]:.4f}",
            "LightGBM Feature": lgb_top5.index[i],
            "LightGBM mean(|SHAP|)": f"{lgb_top5.iloc[i]:.4f}"
        })
    feat_comp_df = pd.DataFrame(feat_comp_rows)
    print(feat_comp_df.to_string(index=False))

    print_banner("8. PER-SEED TABLES (PR-AUC & ROC-AUC)")
    print("\n[A] TEST SET EVALUATION (per seed + mean +/- std)")
    print("\n--- 1. MLP (Weighted BCE Loss) - TEST ---")
    mlp_w_test_tbl = dl.seed_table(y_test, mlp_w_res["p_test_seeds"], SEEDS)
    print(mlp_w_test_tbl.round(4).to_string())

    print("\n--- 2. MLP (Focal Loss, gamma=2.0) - TEST ---")
    mlp_f_test_tbl = dl.seed_table(y_test, mlp_f_res["p_test_seeds"], SEEDS)
    print(mlp_f_test_tbl.round(4).to_string())

    print("\n--- 3. TabNet (Sparse Attention) - TEST ---")
    tabnet_test_tbl = dl.seed_table(y_test, tabnet_res["p_test_seeds"], SEEDS)
    print(tabnet_test_tbl.round(4).to_string())

    print("\n[B] VALIDATION SET EVALUATION (per seed + mean +/- std)")
    y_val = data["y_val"]
    print("\n--- 1. MLP (Weighted BCE Loss) - VALIDATION ---")
    mlp_w_val_tbl = dl.seed_table(y_val, mlp_w_res["p_val_seeds"], SEEDS)
    print(mlp_w_val_tbl.round(4).to_string())

    print("\n--- 2. MLP (Focal Loss, gamma=2.0) - VALIDATION ---")
    mlp_f_val_tbl = dl.seed_table(y_val, mlp_f_res["p_val_seeds"], SEEDS)
    print(mlp_f_val_tbl.round(4).to_string())

    print("\n--- 3. TabNet (Sparse Attention) - VALIDATION ---")
    tabnet_val_tbl = dl.seed_table(y_val, tabnet_res["p_val_seeds"], SEEDS)
    print(tabnet_val_tbl.round(4).to_string())

    print_banner("9. TEST SET COMPARATIVE BENCHMARK (ALL 4 MODELS)")
    # Package ensemble scores with validation-chosen threshold & isotonic calibration
    fitted_models = {
        "LightGBM": lgb_result,
        "MLP (weighted)": ml.package_scores("MLP (weighted)", None, mlp_w_res["p_val"], mlp_w_res["p_test"], data),
        "MLP (focal)": ml.package_scores("MLP (focal)", None, mlp_f_res["p_val"], mlp_f_res["p_test"], data),
        "TabNet": ml.package_scores("TabNet", None, tabnet_res["p_val"], tabnet_res["p_test"], data),
    }

    results_df = ml.results_table(fitted_models)
    print(results_df.round(4).to_string())

    print_banner("10. 95% BOOTSTRAP CONFIDENCE INTERVALS (500 RESAMPLES)")
    boot_df = ml.bootstrap_table(fitted_models, y_test, n_boot=500, seed=ml.SEED)
    print(boot_df.to_string())

    print_banner("11. GENERATING & SAVING FIGURES")
    # Figure 1: Learning curves across seeds
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=False)
    
    # MLP Weighted
    for idx, h in enumerate(mlp_w_res["histories"]):
        epochs = range(1, len(h["train_loss"]) + 1)
        axes[0].plot(epochs, h["val_pr_auc"], label=f"seed {SEEDS[idx]} (best {max(h['val_pr_auc']):.3f})", alpha=0.8)
    axes[0].set_title("MLP (Weighted BCE) - Val PR-AUC", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation PR-AUC")
    axes[0].legend(fontsize=8, loc="lower right")

    # MLP Focal
    for idx, h in enumerate(mlp_f_res["histories"]):
        epochs = range(1, len(h["train_loss"]) + 1)
        axes[1].plot(epochs, h["val_pr_auc"], label=f"seed {SEEDS[idx]} (best {max(h['val_pr_auc']):.3f})", alpha=0.8)
    axes[1].set_title("MLP (Focal Loss) - Val PR-AUC", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].legend(fontsize=8, loc="lower right")

    # TabNet
    for idx, h in enumerate(tabnet_res["histories"]):
        val_key = "val_pr_auc" if "val_pr_auc" in h else "val_0_pr_auc"
        epochs = range(1, len(h[val_key]) + 1)
        axes[2].plot(epochs, h[val_key], label=f"seed {SEEDS[idx]} (best {max(h[val_key]):.3f})", alpha=0.8)
    axes[2].set_title("TabNet - Val PR-AUC", fontweight="bold")
    axes[2].set_xlabel("Epoch")
    axes[2].legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    p1 = FIG_DIR / "dl_learning_curves.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    print(f"[*] Saved: {p1.relative_to(PROJECT_ROOT)}")

    # Figure 2: ROC and Precision-Recall Curves
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(13, 5))
    for name, r in fitted_models.items():
        fpr, tpr, _ = roc_curve(y_test, r["p_test"])
        prec, rec, _ = precision_recall_curve(y_test, r["p_test"])
        roc_auc = r["metrics"]["ROC-AUC"]
        pr_auc = r["metrics"]["PR-AUC"]
        c = COLORS.get(name, "#333333")
        ax_roc.plot(fpr, tpr, color=c, lw=2, label=f"{name} (AUC = {roc_auc:.3f})")
        ax_pr.plot(rec, prec, color=c, lw=2, label=f"{name} (AUC = {pr_auc:.3f})")

    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random chance")
    ax_roc.set_title("Test Set ROC Curves", fontweight="bold")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate (Recall)")
    ax_roc.legend(loc="lower right")

    baseline_prev = (y_test == 1).mean()
    ax_pr.axhline(baseline_prev, color="k", linestyle="--", alpha=0.4, label=f"Prevalence ({baseline_prev:.1%})")
    ax_pr.set_title("Test Set Precision-Recall Curves", fontweight="bold")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.legend(loc="upper right")

    fig.tight_layout()
    p2 = FIG_DIR / "dl_model_comparison_roc_pr.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    print(f"[*] Saved: {p2.relative_to(PROJECT_ROOT)}")

    # Figure 3: Calibration Curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for name, r in fitted_models.items():
        c = COLORS.get(name, "#333333")
        fop_raw, mpv_raw = calibration_curve(y_test, r["p_test"], n_bins=10, strategy="quantile")
        fop_cal, mpv_cal = calibration_curve(y_test, r["p_test_cal"], n_bins=10, strategy="quantile")
        axes[0].plot(mpv_raw, fop_raw, "s-", color=c, lw=1.5, label=f"{name} (Brier {r['metrics']['Brier raw']:.3f})")
        axes[1].plot(mpv_cal, fop_cal, "o-", color=c, lw=1.5, label=f"{name} (Brier {r['metrics']['Brier cal']:.3f})")

    for ax, title in zip(axes, ["Raw Probabilities (Class-Weighted)", "After Isotonic Calibration"]):
        ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Perfect calibration")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Mean Predicted Probability")
        ax.legend(loc="upper left", fontsize=9)
    axes[0].set_ylabel("Observed Stroke Frequency")

    fig.tight_layout()
    p3 = FIG_DIR / "dl_calibration_curves.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    print(f"[*] Saved: {p3.relative_to(PROJECT_ROOT)}")

    # Figure 4: Confusion Matrices
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
    for ax, (name, r) in zip(axes, fitted_models.items()):
        y_pred = (r["p_test"] >= r["threshold"]).astype(int)
        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Stroke", "Stroke"])
        disp.plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"{name}\n(thresh = {r['threshold']:.3f})", fontsize=10, fontweight="bold")
    fig.tight_layout()
    p4 = FIG_DIR / "dl_confusion_matrices.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    print(f"[*] Saved: {p4.relative_to(PROJECT_ROOT)}")

    # Figure 5: Feature Importance Comparison (TabNet vs LightGBM SHAP)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    tabnet_top5[::-1].plot(kind="barh", ax=ax1, color="#1baf7a")
    ax1.set_title("TabNet Top 5 Feature Importance\n(Mean Attention Weights)", fontweight="bold")
    ax1.set_xlabel("Relative Importance")

    lgb_top5[::-1].plot(kind="barh", ax=ax2, color="#2a78d6")
    ax2.set_title("LightGBM Top 5 Features\n(Mean |TreeSHAP| Value)", fontweight="bold")
    ax2.set_xlabel("Mean |SHAP|")

    fig.tight_layout()
    p5 = FIG_DIR / "dl_tabnet_vs_lgb_features.png"
    fig.savefig(p5, bbox_inches="tight")
    plt.close(fig)
    print(f"[*] Saved: {p5.relative_to(PROJECT_ROOT)}")

    print_banner("12. PERSISTENCE: SAVING SCORES TO MODELS/DL_SCORES.PKL")
    dl_scores_export = {
        # Format 1: Nested structure (standard for pipeline and dl_pipeline.py)
        "MLP (weighted)": {"p_val": mlp_w_res["p_val"], "p_test": mlp_w_res["p_test"]},
        "MLP (focal)":    {"p_val": mlp_f_res["p_val"], "p_test": mlp_f_res["p_test"]},
        "TabNet":         {"p_val": tabnet_res["p_val"], "p_test": tabnet_res["p_test"]},
        "LightGBM":       {"p_val": lgb_result["p_val"], "p_test": lgb_result["p_test"]},
        # Format 2: Flat dictionary of arrays ("dict các mảng" for easy direct lookup)
        "mlp_weighted_p_val": mlp_w_res["p_val"],
        "mlp_weighted_p_test": mlp_w_res["p_test"],
        "mlp_focal_p_val": mlp_f_res["p_val"],
        "mlp_focal_p_test": mlp_f_res["p_test"],
        "tabnet_p_val": tabnet_res["p_val"],
        "tabnet_p_test": tabnet_res["p_test"],
        "lightgbm_p_val": lgb_result["p_val"],
        "lightgbm_p_test": lgb_result["p_test"],
        "mlp_weighted_val": mlp_w_res["p_val"],
        "mlp_weighted_test": mlp_w_res["p_test"],
        "mlp_focal_val": mlp_f_res["p_val"],
        "mlp_focal_test": mlp_f_res["p_test"],
        "tabnet_val": tabnet_res["p_val"],
        "tabnet_test": tabnet_res["p_test"],
        "lightgbm_val": lgb_result["p_val"],
        "lightgbm_test": lgb_result["p_test"],
    }
    dl_scores_path = MODELS_DIR / "dl_scores.pkl"
    joblib.dump(dl_scores_export, dl_scores_path)
    print(f"[*] Successfully saved scores dictionary to: {dl_scores_path.relative_to(PROJECT_ROOT)}")
    print(f"    Nested keys: ['MLP (weighted)', 'MLP (focal)', 'TabNet', 'LightGBM']")
    print(f"    Flat array keys: [mlp_weighted_val, mlp_weighted_test, tabnet_val, tabnet_test, ...]")
    print("\n[V] ALL BENCHMARK TASKS COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
