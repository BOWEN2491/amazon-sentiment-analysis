"""Train the M4a feedforward network and export an app-ready artifact.

Mirrors train_deep.py (TF-IDF -> 256 -> 64 -> 3, dropout 0.3, Adam lr 1e-3,
weight decay 1e-4, class-weighted cross-entropy, batch 256, 30 epochs, 15%
validation holdout, seed 47) and keeps the epoch with the best validation accuracy but feeds the sparse TF-IDF matrix to the network
in dense mini-batches so it fits in small-memory machines.

Run from the repository root:  python scripts/train_fnn_app.py
"""

import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_pipeline import build_features
from fnn_model import LABELS, LABEL_MAP, SentimentFNN

SEED = 47
ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "outputs" / "models"


def dense(batch):
    return torch.from_numpy(batch.toarray().astype(np.float32))


def predict(model, X, size=1024):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, X.shape[0], size):
            out.append(model(dense(X[i:i + size])).argmax(dim=1).numpy())
    return np.concatenate(out)


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    bundle = build_features()
    y_train = np.array([LABEL_MAP[v] for v in bundle.y_train])
    y_test = np.array([LABEL_MAP[v] for v in bundle.y_test])
    X_tr, X_val, y_tr, y_val = train_test_split(
        bundle.X_train_tfidf, y_train, test_size=0.15, random_state=SEED, stratify=y_train)

    bundle.X_train_bow = bundle.X_test_bow = None
    model = SentimentFNN(X_tr.shape[1], len(LABELS))
    counts = np.bincount(y_tr)
    weights = 1.0 / counts
    weights = weights / weights.sum() * len(counts)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long)
    y_val_t = torch.tensor(y_val, dtype=torch.long)

    best = (-1.0, 0, None)
    start = perf_counter()
    for epoch in range(1, 31):
        model.train()
        order = torch.randperm(X_tr.shape[0]).numpy()
        total = 0.0
        for i in range(0, len(order), 256):
            idx = order[i:i + 256]
            optimizer.zero_grad()
            loss = criterion(model(dense(X_tr[idx])), y_tr_t[idx])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        vp = predict(model, X_val)
        vacc = accuracy_score(y_val, vp)
        if vacc > best[0]:
            best = (vacc, epoch, {k: v.clone() for k, v in model.state_dict().items()})
        if epoch % 5 == 0 or epoch == 1:
            model.eval()
            val = 0.0
            with torch.no_grad():
                for i in range(0, X_val.shape[0], 1024):
                    val += criterion(model(dense(X_val[i:i + 1024])), y_val_t[i:i + 1024]).item() * len(range(i, min(i + 1024, X_val.shape[0])))
            val /= X_val.shape[0]
            print(f"epoch {epoch:2d} train {total / len(order):.4f} val {val:.4f}", flush=True)
    seconds = perf_counter() - start

    print(f"last epoch kept? no: restoring epoch {best[1]} (best validation accuracy {best[0]:.4f})")
    model.load_state_dict(best[2])
    pred = predict(model, bundle.X_test_tfidf)
    acc = accuracy_score(y_test, pred)
    f1 = f1_score(y_test, pred, average="macro", zero_division=0)
    print(f"FNN accuracy={acc:.4f} macro_f1={f1:.4f} train_seconds={seconds:.1f}")
    print(classification_report(y_test, pred, target_names=list(LABELS), zero_division=0))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "vectorizer": bundle.vectorizer_tfidf,
        "weights": {k: v.cpu().numpy() for k, v in model.state_dict().items()},
        "metadata": {
            "name": "feedforward_nn_tfidf",
            "estimator": "Feedforward NN",
            "representation": "tfidf",
            "hyperparameters": {"hidden": [256, 64], "dropout": 0.3, "epochs": 30, "checkpoint": "best validation accuracy",
                                "lr": 1e-3, "weight_decay": 1e-4, "batch_size": 256},
            "test_accuracy": round(float(acc), 4),
            "test_macro_f1": round(float(f1), 4),
            "trained_on": "Official 50,000-review sample, group split fold 0 (seed 47)",
            "sample_sha256": bundle.sample_fingerprint,
            "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    }, MODEL_DIR / "feedforward_nn_tfidf.joblib", compress=3)
    print("saved")


if __name__ == "__main__":
    main()
