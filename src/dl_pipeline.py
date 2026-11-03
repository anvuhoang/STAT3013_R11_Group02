"""Deep-learning models for the stroke benchmark (PyTorch MLP and TabNet).

Both use a cost weight for the stroke class, early-stop on validation PR-AUC and average
several seeds. Thresholds and calibration live in ml_xai_pipeline.package_scores.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .ml_xai_pipeline import SEED, compute_pos_weight


# ----------------------------------------------------------------------------- MLP
def train_mlp(X_train, y_train, X_val, y_val, seed=SEED, hidden=(128, 64), dropout=0.3,
              lr=1e-3, weight_decay=1e-4, batch_size=1024, max_epochs=40, patience=6,
              loss="weighted", focal_gamma=2.0):
    """MLP with BatchNorm/Dropout and a cost-weighted loss; early-stops on validation PR-AUC.

    loss='weighted' -> BCEWithLogitsLoss(pos_weight); loss='focal' -> focal loss whose
    positive class is scaled by the same pos_weight.
    Returns (network, best validation PR-AUC, history) with per-epoch train loss and validation PR-AUC.
    """
    import torch
    import torch.nn.functional as F
    from torch import nn

    torch.manual_seed(seed)
    Xt = torch.tensor(np.asarray(X_train, dtype=np.float32))
    yt = torch.tensor(np.asarray(y_train, dtype=np.float32))
    Xv = torch.tensor(np.asarray(X_val, dtype=np.float32))
    pos_weight = torch.tensor(compute_pos_weight(y_train), dtype=torch.float32)

    layers, d = [], Xt.shape[1]
    for h in hidden:
        layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
        d = h
    net = nn.Sequential(*layers, nn.Linear(d, 1))

    if loss == "weighted":
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    elif loss == "focal":
        def criterion(logits, targets):
            bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
            p_t = torch.exp(-bce)
            alpha = targets * pos_weight + (1 - targets)
            return (alpha * (1 - p_t) ** focal_gamma * bce).mean()
    else:
        raise ValueError("loss must be 'weighted' or 'focal'")

    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    generator = torch.Generator().manual_seed(seed)
    best_ap, best_epoch, best_state, bad = -1.0, 0, None, 0
    history = {"train_loss": [], "val_pr_auc": []}

    for epoch in range(1, max_epochs + 1):
        net.train()
        order = torch.randperm(len(Xt), generator=generator)
        losses = []
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            if len(idx) < 2:
                continue
            optimizer.zero_grad()
            batch_loss = criterion(net(Xt[idx]).squeeze(1), yt[idx])
            batch_loss.backward()
            optimizer.step()
            losses.append(batch_loss.item())

        ap = average_precision_score(y_val, predict_mlp(net, Xv))
        history["train_loss"].append(float(np.mean(losses)))
        history["val_pr_auc"].append(float(ap))
        if ap > best_ap + 1e-5:
            best_ap, best_epoch, bad = ap, epoch, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break

    net.load_state_dict(best_state)
    net.eval()
    history["best_epoch"] = best_epoch
    return net, best_ap, history


def predict_mlp(net, X, batch_size=8192):
    import torch
    net.eval()
    X = X if isinstance(X, torch.Tensor) else torch.tensor(np.asarray(X, dtype=np.float32))
    with torch.no_grad():
        return torch.cat([torch.sigmoid(net(X[i:i + batch_size]).squeeze(1))
                          for i in range(0, len(X), batch_size)]).numpy()


def train_mlp_ensemble(data, seeds=range(SEED, SEED + 5), verbose=True, **mlp_kwargs):
    """One MLP per seed on the shared split; returns per-seed scores, their mean, and histories."""
    seeds = list(seeds)
    p_val_seeds, p_test_seeds, histories = [], [], []
    for s in seeds:
        net, best_ap, history = train_mlp(data["Xs_train"], data["y_train"], data["Xs_val"],
                                          data["y_val"], seed=s, **mlp_kwargs)
        p_val_seeds.append(predict_mlp(net, data["Xs_val"]))
        p_test_seeds.append(predict_mlp(net, data["Xs_test"]))
        histories.append(history)
        if verbose:
            print(f"  seed {s}: {len(history['train_loss'])} epochs run, best epoch {history['best_epoch']}, "
                  f"best validation PR-AUC {best_ap:.4f}")
    return {"seeds": seeds, "p_val": np.mean(p_val_seeds, axis=0), "p_test": np.mean(p_test_seeds, axis=0),
            "p_val_seeds": p_val_seeds, "p_test_seeds": p_test_seeds, "histories": histories}


# ----------------------------------------------------------------------------- TabNet
def _average_precision_metric():
    from pytorch_tabnet.metrics import Metric

    class AveragePrecision(Metric):
        def __init__(self):
            self._name = "pr_auc"
            self._maximize = True

        def __call__(self, y_true, y_score):
            return average_precision_score(y_true, y_score[:, 1])

    return AveragePrecision


def train_tabnet(X_train, y_train, X_val, y_val, seed=SEED, n_d=16, n_a=16, n_steps=4, gamma=1.5,
                 max_epochs=100, patience=10, batch_size=4096, virtual_batch_size=512, device_name="auto"):
    """TabNet with a class-weighted cross-entropy; early-stops on validation PR-AUC."""
    import torch
    from pytorch_tabnet.tab_model import TabNetClassifier

    use_cuda = device_name == "cuda" or (device_name == "auto" and torch.cuda.is_available())
    weight = torch.tensor([1.0, compute_pos_weight(y_train)], dtype=torch.float32,
                          device="cuda" if use_cuda else "cpu")
    model = TabNetClassifier(n_d=n_d, n_a=n_a, n_steps=n_steps, gamma=gamma, seed=seed,
                             device_name=device_name, verbose=0)
    model.fit(np.asarray(X_train, dtype=np.float32), np.asarray(y_train).astype(int),
              eval_set=[(np.asarray(X_val, dtype=np.float32), np.asarray(y_val).astype(int))],
              eval_name=["val"], eval_metric=[_average_precision_metric()],
              loss_fn=torch.nn.CrossEntropyLoss(weight=weight), max_epochs=max_epochs, patience=patience,
              batch_size=batch_size, virtual_batch_size=virtual_batch_size)
    return model


def train_tabnet_ensemble(data, seeds=range(SEED, SEED + 5), verbose=True, **tabnet_kwargs):
    """One TabNet per seed; returns per-seed scores, their mean, histories and mean feature importance."""
    seeds = list(seeds)
    p_val_seeds, p_test_seeds, histories, importances = [], [], [], []
    for s in seeds:
        model = train_tabnet(data["Xs_train"], data["y_train"], data["Xs_val"], data["y_val"],
                             seed=s, **tabnet_kwargs)
        p_val_seeds.append(model.predict_proba(np.asarray(data["Xs_val"], dtype=np.float32))[:, 1])
        p_test_seeds.append(model.predict_proba(np.asarray(data["Xs_test"], dtype=np.float32))[:, 1])
        history = dict(model.history.history)
        history["best_epoch"] = int(model.best_epoch) + 1
        histories.append(history)
        importances.append(model.feature_importances_)
        if verbose:
            print(f"  seed {s}: {len(history['loss'])} epochs run, best epoch {history['best_epoch']}, "
                  f"best validation PR-AUC {model.best_cost:.4f}")
    importance = pd.Series(np.mean(importances, axis=0), index=list(data["Xs_train"].columns))
    return {"seeds": seeds, "p_val": np.mean(p_val_seeds, axis=0), "p_test": np.mean(p_test_seeds, axis=0),
            "p_val_seeds": p_val_seeds, "p_test_seeds": p_test_seeds, "histories": histories,
            "feature_importance": importance.sort_values(ascending=False)}


# ----------------------------------------------------------------------------- reporting
def seed_table(y_true, p_seeds, seeds):
    """Test ROC-AUC and PR-AUC of every single seed, plus mean and standard deviation."""
    rows = pd.DataFrame({"ROC-AUC": [roc_auc_score(y_true, p) for p in p_seeds],
                         "PR-AUC": [average_precision_score(y_true, p) for p in p_seeds]},
                        index=[f"seed {s}" for s in seeds])
    summary = pd.DataFrame({"ROC-AUC": [rows["ROC-AUC"].mean(), rows["ROC-AUC"].std()],
                            "PR-AUC": [rows["PR-AUC"].mean(), rows["PR-AUC"].std()]}, index=["mean", "std"])
    return pd.concat([rows, summary])


def save_dl_scores(path, results):
    """Store validation and test probabilities {model name: ensemble result} for later comparison."""
    import joblib
    joblib.dump({name: {"p_val": r["p_val"], "p_test": r["p_test"]} for name, r in results.items()}, path)
