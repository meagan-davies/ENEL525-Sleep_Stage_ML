import copy
import itertools
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset

# Configuration
ROOT = Path(__file__).resolve().parents[2]
SPLIT_DIR, OUT_DIR = ROOT / "data" / "splits", ROOT / "results" / "cnn"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CLASSES = ["Wake", "NREM", "REM"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH, TUNE_EPOCHS, FINAL_EPOCHS, PATIENCE = 64, 15, 40, 6
GRID = {"lr": [1e-3, 3e-4], "dropout": [0.3, 0.5]}  # searched on the validation set only
SEEDS = [0, 1, 2]  # repeated final runs for uncertainty

# Load splits; normalize per channel with TRAIN statistics only (no leakage)
load = lambda n: (lambda d: (d["X"], d["y"]))(np.load(SPLIT_DIR / f"{n}.npz"))
(Xtr, ytr), (Xva, yva), (Xte, yte) = load("train"), load("val"), load("test")
mu = torch.tensor(Xtr[::10].mean((0, 2)), device=DEVICE).view(1, -1, 1)  # subsampled for speed
sd = torch.tensor(Xtr[::10].std((0, 2)), device=DEVICE).view(1, -1, 1)
norm = lambda xb: ((xb.to(DEVICE) - mu) / sd).clamp(-10, 10)  # z-score, clip extreme spikes

loader = lambda X, y, shuffle: DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(y)), batch_size=BATCH if shuffle else 256, shuffle=shuffle)
train_dl, val_dl, test_dl = loader(Xtr, ytr, True), loader(Xva, yva, False), loader(Xte, yte, False)

# Class weights counter the NREM-dominated imbalance
weights = torch.tensor(compute_class_weight("balanced", classes=np.arange(3), y=ytr), dtype=torch.float32, device=DEVICE)


# Model: 4 conv blocks (conv -> batchnorm -> ReLU -> pool), global average pooling, linear classifier
def block(i, o, k, p):
    return nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(p))


class SleepCNN(nn.Module):
    def __init__(self, n_ch=6, n_cls=3, dropout=0.5):
        super().__init__()
        self.features = nn.Sequential(block(n_ch, 16, 7, 4), block(16, 32, 7, 4), block(32, 64, 5, 4), block(64, 128, 5, 2),
                                      nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(128, n_cls))

    def forward(self, x):
        return self.head(self.features(x))


def predict(model, dl):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(norm(xb)).argmax(1).cpu() for xb, _ in dl]).numpy()


# Train with early stopping on validation macro-F1; returns best model and history
def train(lr, dropout, epochs, seed):
    torch.manual_seed(seed)
    model = SleepCNN(dropout=dropout).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    best_f1, best_state, wait, hist = -1, None, 0, []

    for ep in range(epochs):
        model.train()
        total = 0
        for xb, yb in train_dl:
            opt.zero_grad()
            loss = loss_fn(model(norm(xb)), yb.to(DEVICE))
            loss.backward()
            opt.step()
            total += loss.item() * len(yb)

        f1 = f1_score(yva, predict(model, val_dl), average="macro")
        hist.append((total / len(ytr), f1))
        print(f"lr={lr} drop={dropout} seed={seed} epoch {ep + 1}: train loss {hist[-1][0]:.4f}, val macro-F1 {f1:.4f}")

        if f1 > best_f1:
            best_f1, best_state, wait = f1, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    model.load_state_dict(best_state)
    return model, best_f1, hist


if __name__ == "__main__":

    # 1. Hyperparameter search (validation macro-F1 only)
    search = {(lr, dr): train(lr, dr, TUNE_EPOCHS, seed=0)[1] for lr, dr in itertools.product(GRID["lr"], GRID["dropout"])}
    lr, dr = max(search, key=search.get)
    print(f"\nBest: lr={lr}, dropout={dr}, val macro-F1={search[(lr, dr)]:.4f}")

    # 2. Final runs on the held-out test set, repeated over seeds
    scores = []
    for seed in SEEDS:
        model, _, hist = train(lr, dr, FINAL_EPOCHS, seed)
        pred = predict(model, test_dl)
        scores.append((accuracy_score(yte, pred), f1_score(yte, pred, average="macro")))

        if seed == SEEDS[0]:  # detailed outputs from the first run
            report = classification_report(yte, pred, target_names=CLASSES, digits=4, output_dict=True)
            print("\n" + classification_report(yte, pred, target_names=CLASSES, digits=4))
            ConfusionMatrixDisplay.from_predictions(yte, pred, display_labels=CLASSES, normalize="true", values_format=".2f")
            plt.title("CNN confusion matrix (test, row-normalized)"); plt.savefig(OUT_DIR / "confusion_matrix.png", dpi=200, bbox_inches="tight"); plt.close()
            cm = confusion_matrix(yte, pred).tolist()

            h = np.array(hist)
            fig, ax = plt.subplots(figsize=(6, 3.5)); ax2 = ax.twinx()
            ax.plot(h[:, 0], "tab:blue"); ax2.plot(h[:, 1], "tab:orange")
            ax.set(xlabel="Epoch", ylabel="Train loss"); ax2.set_ylabel("Val macro-F1")
            plt.title("CNN learning curves"); plt.tight_layout(); plt.savefig(OUT_DIR / "learning_curves.png", dpi=200); plt.close()
            torch.save(model.state_dict(), OUT_DIR / "cnn_best.pt")

    acc, f1 = np.array(scores).T
    print(f"Test accuracy: {acc.mean():.4f} ± {acc.std():.4f} | macro-F1: {f1.mean():.4f} ± {f1.std():.4f} ({len(SEEDS)} seeds)")

    with open(OUT_DIR / "cnn_results.json", "w") as f:
        json.dump({"search_val_f1": {str(k): v for k, v in search.items()}, "best": {"lr": lr, "dropout": dr},
                   "test_accuracy": acc.tolist(), "test_macro_f1": f1.tolist(),
                   "report_seed0": report, "confusion_matrix_seed0": cm}, f, indent=2)