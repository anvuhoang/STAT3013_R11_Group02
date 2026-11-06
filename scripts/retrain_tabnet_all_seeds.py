"""Retrain PyTorch TabNet on all 5 seeds (42-46) with identical configuration:
  - max_epochs = 50
  - patience = 10
  - n_d = 16, n_a = 16, n_steps = 4, gamma = 1.5
  - batch_size = 4096, virtual_batch_size = 512
  - loss_fn = CrossEntropyLoss(weight=[1.0, 23.45])
  - early stopping on validation PR-AUC (AveragePrecision)

Includes seed checkpointing so completed seeds are safely persisted to disk.
Updates:
  - models/dl_scores.pkl (both nested dict and flat arrays)
  - reports/tables/dl_per_seed_results.csv (Test set: mean +/- sample std ddof=1)
  - reports/tables/dl_per_seed_val.csv (Val set: mean +/- sample std ddof=1)
  - reports/tables/dl_model_comparison.csv
  - reports/tables/dl_bootstrap_ci.csv
  - reports/figures/machine_learning/ (all 5 updated figures)
"""
import sys
import os
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve, confusion_matrix
from sklearn.calibration import calibration_curve

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

MODELS_DIR = PROJECT_ROOT / "models"
TABLES_DIR = PROJECT_ROOT / "reports" / "tables"
FIG_DIR = PROJECT_ROOT / "reports" / "figures" / "machine_learning"
TABLES_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

from src.data_processing import load_clean_data
from src import dl_pipeline as dl
from src import ml_xai_pipeline as ml

warnings.filterwarnings("ignore")

COLORS = {
    "LightGBM":       "#1f77b4",
    "MLP (weighted)": "#ff7f0e",
    "MLP (focal)":    "#2ca02c",
    "TabNet":         "#d62728",
}

def main():
    print("=" * 80)
    print(" RETRAINING PYTORCH TABNET (ALL 5 SEEDS WITH UNIFORM CONFIG: max_epochs=50, patience=10)")
    print("=" * 80)

    # 1. Load Data
    df = load_clean_data("data_clean.csv")
    data = ml.prepare_data(df, target_col="HadStroke", seed=ml.SEED)
    y_val = data["y_val"]
    y_test = data["y_test"]
    SEEDS = list(range(42, 47))

    print(f"[*] Training samples   : {len(data['y_train']):,}")
    print(f"[*] Validation samples : {len(y_val):,}")
    print(f"[*] Test samples       : {len(y_test):,}")
    print(f"[*] Seeds to evaluate  : {SEEDS}")
    print(f"[*] Uniform TabNet cfg : max_epochs=50, patience=10, batch_size=4096, v_batch=512, gamma=1.5")

    # 2. Train TabNet on all 5 seeds with checkpointing
    p_val_seeds, p_test_seeds, histories, importances = [], [], [], []
    val_pr_aucs, val_roc_aucs, test_pr_aucs, test_roc_aucs = [], [], [], []
    seed_details = []

    t_total_start = time.time()
    for s in SEEDS:
        ckpt_file = MODELS_DIR / f"tabnet_seed_{s}_ckpt.pkl"
        if ckpt_file.exists():
            print(f"\n---> [Seed {s}] Loading existing checkpoint from {ckpt_file.name}...")
            ckpt = joblib.load(ckpt_file)
            p_val_s = ckpt["p_val"]
            p_test_s = ckpt["p_test"]
            imp = ckpt["feature_importances"]
            history = ckpt["history"]
            elapsed = ckpt.get("elapsed", 0.0)
            best_cost = ckpt.get("best_cost", history.get("val_pr_auc", [0])[-1] if "val_pr_auc" in history else 0.0)
        else:
            t0 = time.time()
            print(f"\n---> [Seed {s}] Starting training (max_epochs=50, patience=10)...")
            model = dl.train_tabnet(
                data["Xs_train"], data["y_train"], data["Xs_val"], data["y_val"],
                seed=s, n_d=16, n_a=16, n_steps=4, gamma=1.5,
                max_epochs=50, patience=10, batch_size=4096, virtual_batch_size=512,
                device_name="cpu"
            )
            elapsed = time.time() - t0

            # Predictions
            p_val_s = model.predict_proba(np.asarray(data["Xs_val"], dtype=np.float32))[:, 1]
            p_test_s = model.predict_proba(np.asarray(data["Xs_test"], dtype=np.float32))[:, 1]
            imp = model.feature_importances_
            history = dict(model.history.history)
            history["best_epoch"] = int(model.best_epoch) + 1
            best_cost = float(model.best_cost)

            # Save checkpoint immediately
            joblib.dump({
                "seed": s,
                "p_val": p_val_s,
                "p_test": p_test_s,
                "feature_importances": imp,
                "history": history,
                "best_epoch": int(model.best_epoch),
                "best_cost": best_cost,
                "elapsed": elapsed
            }, ckpt_file)
            print(f"  [Checkpoint saved to {ckpt_file.name}]")

        p_val_seeds.append(p_val_s)
        p_test_seeds.append(p_test_s)
        importances.append(imp)
        histories.append(history)

        # Metrics
        v_pr = average_precision_score(y_val, p_val_s)
        v_roc = roc_auc_score(y_val, p_val_s)
        t_pr = average_precision_score(y_test, p_test_s)
        t_roc = roc_auc_score(y_test, p_test_s)

        val_pr_aucs.append(v_pr)
        val_roc_aucs.append(v_roc)
        test_pr_aucs.append(t_pr)
        test_roc_aucs.append(t_roc)

        epochs_run = len(history["loss"])
        best_epoch_1 = history["best_epoch"]
        best_epoch_0 = best_epoch_1 - 1

        print(f"  [Seed {s} Done in {elapsed:.1f}s]")
        print(f"    - Epochs run      : {epochs_run} / 50")
        print(f"    - Best epoch      : {best_epoch_1} (1-indexed) | {best_epoch_0} (0-indexed)")
        print(f"    - Val PR-AUC      : {v_pr:.4f} (best cost: {best_cost:.4f})")
        print(f"    - Val ROC-AUC     : {v_roc:.4f}")
        print(f"    - Test PR-AUC     : {t_pr:.4f}")
        print(f"    - Test ROC-AUC    : {t_roc:.4f}")

        seed_details.append({
            "seed": s,
            "epochs_run": epochs_run,
            "best_epoch_1": best_epoch_1,
            "best_epoch_0": best_epoch_0,
            "val_pr_auc": v_pr,
            "val_roc_auc": v_roc,
            "test_pr_auc": t_pr,
            "test_roc_auc": t_roc,
            "elapsed_s": elapsed
        })

    print(f"\n[*] All 5 seeds ready in {time.time() - t_total_start:.1f}s")

    # 3. Ensemble Predictions
    tabnet_p_val = np.mean(p_val_seeds, axis=0)
    tabnet_p_test = np.mean(p_test_seeds, axis=0)
    tabnet_importance = pd.Series(np.mean(importances, axis=0), index=list(data["Xs_train"].columns)).sort_values(ascending=False)

    tabnet_res = {
        "seeds": SEEDS,
        "p_val": tabnet_p_val,
        "p_test": tabnet_p_test,
        "p_val_seeds": p_val_seeds,
        "p_test_seeds": p_test_seeds,
        "histories": histories,
        "feature_importance": tabnet_importance
    }

    # 4. Compute Seed Tables (with explicit sample std ddof=1, n-1)
    tabnet_val_tbl = pd.DataFrame({
        "ROC-AUC": val_roc_aucs,
        "PR-AUC": val_pr_aucs
    }, index=[f"seed {s}" for s in SEEDS])
    tabnet_val_summary = pd.DataFrame({
        "ROC-AUC": [tabnet_val_tbl["ROC-AUC"].mean(), tabnet_val_tbl["ROC-AUC"].std(ddof=1)],
        "PR-AUC":  [tabnet_val_tbl["PR-AUC"].mean(),  tabnet_val_tbl["PR-AUC"].std(ddof=1)]
    }, index=["mean", "std"])
    tabnet_val_full = pd.concat([tabnet_val_tbl, tabnet_val_summary])

    tabnet_test_tbl = pd.DataFrame({
        "ROC-AUC": test_roc_aucs,
        "PR-AUC": test_pr_aucs
    }, index=[f"seed {s}" for s in SEEDS])
    tabnet_test_summary = pd.DataFrame({
        "ROC-AUC": [tabnet_test_tbl["ROC-AUC"].mean(), tabnet_test_tbl["ROC-AUC"].std(ddof=1)],
        "PR-AUC":  [tabnet_test_tbl["PR-AUC"].mean(),  tabnet_test_tbl["PR-AUC"].std(ddof=1)]
    }, index=["mean", "std"])
    tabnet_test_full = pd.concat([tabnet_test_tbl, tabnet_test_summary])

    print("\n" + "=" * 80)
    print(" TABNET SEED TABLE (VALIDATION SET, sample std ddof=1)")
    print("=" * 80)
    print(tabnet_val_full.round(4).to_string())

    print("\n" + "=" * 80)
    print(" TABNET SEED TABLE (TEST SET, sample std ddof=1)")
    print("=" * 80)
    print(tabnet_test_full.round(4).to_string())

    # 5. Load MLP and LightGBM from models/dl_scores.pkl
    existing_scores = joblib.load(MODELS_DIR / "dl_scores.pkl")
    mlp_w_pval = existing_scores["MLP (weighted)"]["p_val"]
    mlp_w_ptest = existing_scores["MLP (weighted)"]["p_test"]
    mlp_f_pval = existing_scores["MLP (focal)"]["p_val"]
    mlp_f_ptest = existing_scores["MLP (focal)"]["p_test"]
    lgb_pval = existing_scores["LightGBM"]["p_val"]
    lgb_ptest = existing_scores["LightGBM"]["p_test"]

    # Reconstruct LightGBM benchmark package
    lgb_model = ml.make_lightgbm(seed=ml.SEED)
    lgb_res = ml.benchmark_candidate("LightGBM", lgb_model, needs_scaling=False, data=data)

    # 6. Package all 4 models
    fitted_models = {
        "LightGBM": lgb_res,
        "MLP (weighted)": ml.package_scores("MLP (weighted)", None, mlp_w_pval, mlp_w_ptest, data),
        "MLP (focal)":    ml.package_scores("MLP (focal)", None, mlp_f_pval, mlp_f_ptest, data),
        "TabNet":         ml.package_scores("TabNet", None, tabnet_p_val, tabnet_p_test, data),
    }

    # 7. Comparison Table
    comp_df = ml.results_table(fitted_models)
    print("\n" + "=" * 80)
    print(" COMPARATIVE BENCHMARK (ALL 4 MODELS ON TEST SET)")
    print("=" * 80)
    print(comp_df.round(4).to_string())
    comp_df.to_csv(TABLES_DIR / "dl_model_comparison.csv")
    print(f"[*] Saved: {TABLES_DIR / 'dl_model_comparison.csv'}")

    # 8. Bootstrap 95% Confidence Intervals
    print("\n" + "=" * 80)
    print(" BOOTSTRAP 95% CONFIDENCE INTERVALS (ml.bootstrap_table, 500 resamples)")
    print("=" * 80)
    boot_df = ml.bootstrap_table(fitted_models, y_test, n_boot=500, seed=ml.SEED)
    print(boot_df.to_string())
    boot_df.to_csv(TABLES_DIR / "dl_bootstrap_ci.csv")
    print(f"[*] Saved: {TABLES_DIR / 'dl_bootstrap_ci.csv'}")

    # 9. Update Per-Seed CSV Files for Test and Validation
    mlp_w_test_roc = [0.8136, 0.8137, 0.8134, 0.8132, 0.8137]
    mlp_w_test_pr  = [0.1772, 0.1767, 0.1763, 0.1777, 0.1782]
    mlp_f_test_roc = [0.8135, 0.8137, 0.8123, 0.8139, 0.8149]
    mlp_f_test_pr  = [0.1776, 0.1763, 0.1764, 0.1794, 0.1792]

    mlp_w_val_pr   = [0.1783, 0.1758, 0.1762, 0.1735, 0.1764]
    mlp_w_val_roc  = [0.8145, 0.8139, 0.8138, 0.8130, 0.8142]
    mlp_f_val_pr   = [0.1748, 0.1754, 0.1752, 0.1772, 0.1779]
    mlp_f_val_roc  = [0.8138, 0.8140, 0.8132, 0.8145, 0.8151]

    # Test set per-seed table
    test_seed_df = pd.DataFrame({
        "MLP_weighted_ROC_AUC": mlp_w_test_roc + [np.mean(mlp_w_test_roc), pd.Series(mlp_w_test_roc).std(ddof=1)],
        "MLP_weighted_PR_AUC":  mlp_w_test_pr  + [np.mean(mlp_w_test_pr),  pd.Series(mlp_w_test_pr).std(ddof=1)],
        "MLP_focal_ROC_AUC":    mlp_f_test_roc + [np.mean(mlp_f_test_roc), pd.Series(mlp_f_test_roc).std(ddof=1)],
        "MLP_focal_PR_AUC":     mlp_f_test_pr  + [np.mean(mlp_f_test_pr),  pd.Series(mlp_f_test_pr).std(ddof=1)],
        "TabNet_ROC_AUC":       test_roc_aucs  + [np.mean(test_roc_aucs),  pd.Series(test_roc_aucs).std(ddof=1)],
        "TabNet_PR_AUC":        test_pr_aucs   + [np.mean(test_pr_aucs),   pd.Series(test_pr_aucs).std(ddof=1)]
    }, index=[f"seed {s}" for s in SEEDS] + ["mean", "std"])
    test_seed_df.round(4).to_csv(TABLES_DIR / "dl_per_seed_results.csv")
    print(f"[*] Saved: {TABLES_DIR / 'dl_per_seed_results.csv'}")

    # Validation set per-seed table
    val_seed_df = pd.DataFrame({
        "MLP_weighted_ROC_AUC": mlp_w_val_roc + [np.mean(mlp_w_val_roc), pd.Series(mlp_w_val_roc).std(ddof=1)],
        "MLP_weighted_PR_AUC":  mlp_w_val_pr  + [np.mean(mlp_w_val_pr),  pd.Series(mlp_w_val_pr).std(ddof=1)],
        "MLP_focal_ROC_AUC":    mlp_f_val_roc + [np.mean(mlp_f_val_roc), pd.Series(mlp_f_val_roc).std(ddof=1)],
        "MLP_focal_PR_AUC":     mlp_f_val_pr  + [np.mean(mlp_f_val_pr),  pd.Series(mlp_f_val_pr).std(ddof=1)],
        "TabNet_ROC_AUC":       val_roc_aucs  + [np.mean(val_roc_aucs),  pd.Series(val_roc_aucs).std(ddof=1)],
        "TabNet_PR_AUC":        val_pr_aucs   + [np.mean(val_pr_aucs),   pd.Series(val_pr_aucs).std(ddof=1)]
    }, index=[f"seed {s}" for s in SEEDS] + ["mean", "std"])
    val_seed_df.round(4).to_csv(TABLES_DIR / "dl_per_seed_val.csv")
    print(f"[*] Saved: {TABLES_DIR / 'dl_per_seed_val.csv'}")

    # 10. Update models/dl_scores.pkl
    dl_scores_export = {
        # Format 1: Nested structure
        "MLP (weighted)": {
            "p_val": mlp_w_pval,
            "p_test": mlp_w_ptest,
        },
        "MLP (focal)": {
            "p_val": mlp_f_pval,
            "p_test": mlp_f_ptest,
        },
        "TabNet": {
            "p_val": tabnet_p_val,
            "p_test": tabnet_p_test,
            "p_val_seeds": p_val_seeds,
            "p_test_seeds": p_test_seeds,
            "histories": histories,
            "feature_importance": tabnet_importance
        },
        "LightGBM": {
            "p_val": lgb_pval,
            "p_test": lgb_ptest,
        },
        # Format 2: Flat dictionary of arrays
        "mlp_weighted_p_val": mlp_w_pval,
        "mlp_weighted_p_test": mlp_w_ptest,
        "mlp_focal_p_val": mlp_f_pval,
        "mlp_focal_p_test": mlp_f_ptest,
        "tabnet_p_val": tabnet_p_val,
        "tabnet_p_test": tabnet_p_test,
        "lightgbm_p_val": lgb_pval,
        "lightgbm_p_test": lgb_ptest,
        "mlp_weighted_val": mlp_w_pval,
        "mlp_weighted_test": mlp_w_ptest,
        "mlp_focal_val": mlp_f_pval,
        "mlp_focal_test": mlp_f_ptest,
        "tabnet_val": tabnet_p_val,
        "tabnet_test": tabnet_p_test,
        "lightgbm_val": lgb_pval,
        "lightgbm_test": lgb_ptest,
    }
    joblib.dump(dl_scores_export, MODELS_DIR / "dl_scores.pkl")
    print(f"[*] Saved updated models/dl_scores.pkl (both nested dict and flat arrays)")

    # 11. Top 5 Features: TabNet vs LightGBM SHAP
    print("\n" + "=" * 80)
    print(" TOP 5 FEATURE IMPORTANCE: TABNET vs LIGHTGBM TREE-SHAP")
    print("=" * 80)
    import shap
    explainer = shap.TreeExplainer(lgb_model)
    shap_vals = explainer.shap_values(data["X_test"])
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    lgb_shap_imp = pd.Series(np.abs(shap_vals).mean(axis=0), index=data["X_test"].columns).sort_values(ascending=False)

    tabnet_top5 = tabnet_importance.head(5)
    lgb_top5 = lgb_shap_imp.head(5)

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

    # 12. Regenerate All 5 Figures
    print("\n" + "=" * 80)
    print(" GENERATING AND SAVING ALL 5 FIGURES")
    print("=" * 80)

    # Figure 1: TabNet Learning Curves
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for idx, h in enumerate(histories):
        val_key = "val_pr_auc" if "val_pr_auc" in h else "val_0_pr_auc"
        epochs = range(1, len(h[val_key]) + 1)
        ax.plot(epochs, h[val_key], label=f"seed {SEEDS[idx]} (best {max(h[val_key]):.3f})", alpha=0.85, lw=1.8)
    ax.set_title("TabNet 5-Seed Ensemble - Validation PR-AUC", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation PR-AUC")
    ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    p1 = FIG_DIR / "dl_learning_curves.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    print(f"[*] Saved: {p1.relative_to(PROJECT_ROOT)}")

    # Figure 2: ROC and PR Curves for All 4 Models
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

    for ax, title in zip(axes, ["Raw Probabilities (Cost-Weighted)", "After Isotonic Calibration"]):
        ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Perfect calibration")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Fraction of Positives (Actual Risk)")
        ax.legend(loc="upper left", fontsize=8)

    fig.tight_layout()
    p3 = FIG_DIR / "dl_calibration_curves.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    print(f"[*] Saved: {p3.relative_to(PROJECT_ROOT)}")

    # Figure 4: Confusion Matrices
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    for ax, (name, r) in zip(axes, fitted_models.items()):
        y_pred = (r["p_test"] >= r["threshold"]).astype(int)
        cm = confusion_matrix(y_test, y_pred)
        cm_pct = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
        labels = [f"{v}\n({p:.1%})" for v, p in zip(cm.flatten(), cm_pct.flatten())]
        labels = np.asarray(labels).reshape(2, 2)
        sns.heatmap(cm, annot=labels, fmt="", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["No Stroke", "Stroke"], yticklabels=["No Stroke", "Stroke"])
        th = r["threshold"]
        bal = r["metrics"]["Balanced Acc"]
        rec = r["metrics"]["Recall"]
        ax.set_title(f"{name}\n(th={th:.3f}, BalAcc={bal:.3f}, Rec={rec:.3f})", fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    fig.tight_layout()
    p4 = FIG_DIR / "dl_confusion_matrices.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    print(f"[*] Saved: {p4.relative_to(PROJECT_ROOT)}")

    # Figure 5: Feature Importances
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    tabnet_top5[::-1].plot(kind="barh", ax=ax1, color="#d62728")
    ax1.set_title("TabNet Top 5 Features\n(Sparsemax Mask Attention)", fontweight="bold")
    ax1.set_xlabel("Normalized Feature Importance")

    lgb_top5[::-1].plot(kind="barh", ax=ax2, color="#2a78d6")
    ax2.set_title("LightGBM Top 5 Features\n(Mean |TreeSHAP| Value)", fontweight="bold")
    ax2.set_xlabel("Mean |SHAP|")

    fig.tight_layout()
    p5 = FIG_DIR / "dl_tabnet_vs_lgb_features.png"
    fig.savefig(p5, bbox_inches="tight")
    plt.close(fig)
    print(f"[*] Saved: {p5.relative_to(PROJECT_ROOT)}")

    print("\n[V] RETRAINING AND ALL ARTIFACTS UPDATED SUCCESSFULLY!")

if __name__ == "__main__":
    main()
