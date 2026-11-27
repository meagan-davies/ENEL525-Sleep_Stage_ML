import copy
import itertools
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, Dataset

# Configuration
ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "data" / "processed"
FOLDS_FILE = ROOT / "data" / "folds.json"
OUT_DIR = ROOT / "results" / "cnn"
EEG_CHANNELS = ["PSG_F3", "PSG_F4", "PSG_C3", "PSG_C4", "PSG_O1", "PSG_O2"]  # order in the processed files
CLASSES = ["Wake", "NREM", "REM"]
SEED = 42

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Experiment: all six EEG channels, causal. The paper's control is one frontal channel: CHANNELS = ["PSG_F3"]
CHANNELS = EEG_CHANNELS
CAUSAL = True
RUN_NAME = ("all_EEG" if CHANNELS == EEG_CHANNELS else "_".join(CHANNELS)) + ("_causal" if CAUSAL else "_noncausal")

# Model and training ("iteration" = one pass over the training data, to avoid confusion with 30 s EEG epochs)
N_SAMPLES = 3000
ENCODER_FILTERS = [(16, 5), (32, 3), (32, 3), (64, 3)]  # (filters, kernel) per block; paper uses 256 in the last block
KERNEL = 3  # temporal kernel -> sees 7 epochs (3.5 min)
CHUNK_EPOCHS = 100  # consecutive epochs per training step
ITERATIONS, PATIENCE = 15, 5
GRID = {"lr": [3e-4], "dropout": [0.01]}  # dropout 0.2 and lr 1e-3 performed worse in an earlier search on fold 0
TUNE_ITERATIONS = 8


# Model: encodes each 30 s epoch separately, then looks at neighbouring epochs
class EpochEncoder(nn.Module):

    def __init__(self, n_channels, dropout):
        super().__init__()

        # Four blocks of: conv, conv, max pooling, spatial dropout
        layers, in_channels = [], n_channels
        for filters, kernel in ENCODER_FILTERS:
            layers += [
                nn.Conv1d(in_channels, filters, kernel, padding="same"), nn.ReLU(),
                nn.Conv1d(filters, filters, kernel, padding="same"), nn.ReLU(),
                nn.MaxPool1d(2),
                nn.Dropout1d(dropout),
            ]
            in_channels = filters

        n_features = in_channels * (N_SAMPLES // 16)  # the 3000 samples are halved four times
        self.layers = nn.Sequential(*layers, nn.Flatten(), nn.Linear(n_features, 64), nn.ReLU())

    def forward(self, x):
        return self.layers(x)  # (n_epochs, channels, 3000) -> (n_epochs, 64)


class TemporalConv(nn.Module):

    def __init__(self, in_channels, out_channels, kernel, causal):
        super().__init__()

        # Causal: only the current and past epochs. Non-causal: past and future epochs
        padding = kernel - 1
        left = padding if causal else padding // 2
        self.padding = (left, padding - left)
        self.conv = nn.Conv1d(in_channels, out_channels, kernel)

    def forward(self, x):
        return self.conv(F.pad(x, self.padding))


class SleepCNN(nn.Module):

    def __init__(self, n_channels, causal, dropout):
        super().__init__()
        self.encoder = EpochEncoder(n_channels, dropout)
        self.temporal = nn.Sequential(
            TemporalConv(64, 128, KERNEL, causal), nn.ReLU(), nn.Dropout1d(dropout),
            TemporalConv(128, 128, KERNEL, causal), nn.ReLU(), nn.Dropout1d(dropout),
            TemporalConv(128, 3, KERNEL, causal),
        )

        # Kaiming initialization suits ReLU networks (PyTorch's default shrinks the signal layer by layer)
        for module in self.modules():
            if isinstance(module, (nn.Conv1d, nn.Linear)):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                nn.init.zeros_(module.bias)

    def forward(self, x):
        # x: consecutive epochs of one recording (n_epochs, channels, 3000); encoded in pieces to save memory
        codes = torch.cat([self.encoder(piece) for piece in x.split(200)])  # (n_epochs, 64)
        return self.temporal(codes.T.unsqueeze(0)).squeeze(0).T  # (n_epochs, 3) class scores


# Data
def find_runs(epoch_index):

    # Removing artifacts leaves gaps, so split each night into stretches of consecutive epochs
    breaks = list(np.where(np.diff(epoch_index) != 1)[0] + 1)
    return list(zip([0] + breaks, breaks + [len(epoch_index)]))


def load_recordings(recording_ids):

    channel_idx = [EEG_CHANNELS.index(c) for c in CHANNELS]
    recordings = {}
    for recording_id in recording_ids:
        data = np.load(PROCESSED_DIR / f"{recording_id}.npz")
        recordings[recording_id] = (data["X"][:, channel_idx].astype(np.float16), data["y"], find_runs(data["epoch_index"]))  # float16 halves the RAM
    return recordings


def get_channel_stats(recordings, train_ids):

    # Mean and std per channel from the training recordings only (no leakage), one recording at a time to save memory
    total, total_squared, count = 0, 0, 0
    for recording_id in train_ids:
        X = recordings[recording_id][0].astype(np.float64)
        total = total + X.sum(axis=(0, 2), keepdims=True)
        total_squared = total_squared + (X ** 2).sum(axis=(0, 2), keepdims=True)
        count += X.shape[0] * X.shape[2]

    mean = total / count
    std = np.sqrt(total_squared / count - mean ** 2)
    return mean.astype(np.float32), std.astype(np.float32)


class SleepDataset(Dataset):
    """Stretches of consecutive epochs, z-scored. chunk_epochs=None gives one item per whole stretch (for evaluation)."""

    def __init__(self, recordings, ids, mean, std, chunk_epochs=None):
        self.recordings, self.mean, self.std = recordings, mean, std
        self.items = []  # (recording_id, start, stop)
        for recording_id in ids:
            for run_start, run_stop in recordings[recording_id][2]:
                step = chunk_epochs or (run_stop - run_start)
                for start in range(run_start, run_stop, step):
                    self.items.append((recording_id, start, min(start + step, run_stop)))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        recording_id, start, stop = self.items[idx]
        X, y, _ = self.recordings[recording_id]
        return torch.from_numpy((X[start:stop].astype(np.float32) - self.mean) / self.std), torch.from_numpy(y[start:stop])


def make_loader(recordings, ids, mean, std, chunk_epochs=None, shuffle=False):
    # batch_size=None: every item is already a batch of consecutive epochs
    return DataLoader(SleepDataset(recordings, ids, mean, std, chunk_epochs), batch_size=None, shuffle=shuffle)


def get_class_weights(recordings, train_ids):

    # Wake and REM are rare, so mistakes on them count more (stops the model predicting NREM everywhere)
    labels = np.concatenate([recordings[i][1] for i in train_ids])
    return torch.tensor(len(labels) / (3 * np.bincount(labels, minlength=3)), dtype=torch.float32)


# Training and evaluation
def train_one_iteration(model, loader, criterion, optimizer):

    model.train()
    total_loss, total = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y)
        total += len(y)
    return total_loss / total


def evaluate(model, loader, criterion):

    model.eval()
    total_loss, total, preds, targets = 0.0, 0, [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            total_loss += criterion(out, y).item() * len(y)
            total += len(y)
            preds.append(out.argmax(dim=1).cpu())
            targets.append(y.cpu())

    preds, targets = torch.cat(preds).numpy(), torch.cat(targets).numpy()
    return total_loss / total, accuracy_score(targets, preds), f1_score(targets, preds, average="macro")


def predict(model, loader):

    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for x, y in loader:
            preds.append(model(x.to(device)).argmax(dim=1).cpu())
            targets.append(y)
    return torch.cat(preds).numpy(), torch.cat(targets).numpy()


def fit(model, train_loader, val_loader, iterations, lr, class_weights):

    model = model.to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = optim.Adam(model.parameters(), lr=lr)
    hist = {"train_loss": [], "val_loss": [], "val_acc": [], "val_f1": []}
    best_f1, best_state, wait = -1.0, None, 0

    for iteration in range(1, iterations + 1):
        t0 = time.time()
        train_loss = train_one_iteration(model, train_loader, criterion, optimizer)
        val_loss, val_acc, val_f1 = evaluate(model, val_loader, criterion)
        for key, value in zip(hist, (train_loss, val_loss, val_acc, val_f1)):
            hist[key].append(value)
        print(f"  Iteration {iteration:2d}/{iterations} | train loss {train_loss:.3f} | val loss {val_loss:.3f} acc {val_acc:.3f} F1 {val_f1:.3f} | {time.time() - t0:.0f}s")

        # Keep the best model (validation macro-F1) and stop early if it stops improving
        if val_f1 > best_f1:
            best_f1, best_state, wait = val_f1, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    model.load_state_dict(best_state)
    return hist


def train_fold(recordings, fold, lr, dropout, iterations):

    torch.manual_seed(SEED)
    mean, std = get_channel_stats(recordings, fold["train"])
    train_loader = make_loader(recordings, fold["train"], mean, std, CHUNK_EPOCHS, shuffle=True)
    val_loader = make_loader(recordings, fold["val"], mean, std)
    model = SleepCNN(len(CHANNELS), CAUSAL, dropout)
    hist = fit(model, train_loader, val_loader, iterations, lr, get_class_weights(recordings, fold["train"]))
    return model, hist, mean, std


def tune(recordings, fold):

    # Grid search on the validation set of fold 0 (test data is never used)
    rows = []
    for lr, dropout in itertools.product(GRID["lr"], GRID["dropout"]):
        print(f"Tuning: lr={lr}, dropout={dropout}")
        _, hist, _, _ = train_fold(recordings, fold, lr, dropout, TUNE_ITERATIONS)
        rows.append({"lr": lr, "dropout": dropout, "best_val_f1": max(hist["val_f1"])})

    print(pd.DataFrame(rows).to_string(index=False))
    best = max(rows, key=lambda row: row["best_val_f1"])
    print(f"Best: lr={best['lr']}, dropout={best['dropout']}\n")
    return best, rows


# Results
def get_metrics(true, pred):

    return {
        "accuracy": accuracy_score(true, pred),
        "precision": precision_score(true, pred, average="macro", zero_division=0),
        "recall": recall_score(true, pred, average="macro", zero_division=0),
        "f1": f1_score(true, pred, average="macro", zero_division=0),
    }


def plot_history(hist, title):

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    ax[0].plot(hist["train_loss"], label="train")
    ax[0].plot(hist["val_loss"], label="validation")
    ax[0].set(xlabel="Iteration", ylabel="Weighted cross-entropy loss", title=f"{title}: loss")
    ax[1].plot(hist["val_acc"], label="val accuracy")
    ax[1].plot(hist["val_f1"], label="val macro-F1")
    ax[1].set(xlabel="Iteration", title=f"{title}: validation scores")
    for a in ax:
        a.legend()
        a.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"{RUN_NAME}_learning_curve.png", dpi=200)
    plt.close()


def save_confusion_matrix(confusion):

    normalized = confusion / confusion.sum(axis=1, keepdims=True)
    ConfusionMatrixDisplay(normalized, display_labels=CLASSES).plot(values_format=".2f", cmap="Blues")
    plt.title(f"{RUN_NAME} (test, row-normalized)")
    plt.savefig(OUT_DIR / f"{RUN_NAME}_confusion_matrix.png", dpi=200, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(FOLDS_FILE) as f:
        folds = json.load(f)
    print(f"Device: {device}, run: {RUN_NAME}, folds: {len(folds)}")

    # Load every recording once (only the selected channels)
    all_ids = sorted({i for fold in folds for split in ("train", "val", "test") for i in fold[split]})
    recordings = load_recordings(all_ids)

    # 1. Hyperparameter search
    best, search = tune(recordings, folds[0])

    # 2. Cross-validation: every test recording is predicted by a model that never saw it
    results, confusion = [], np.zeros((3, 3), dtype=int)

    for fold_number, fold in enumerate(folds):
        print(f"Fold {fold_number + 1}/{len(folds)}")
        model, hist, mean, std = train_fold(recordings, fold, best["lr"], best["dropout"], ITERATIONS)

        if fold_number == 0:
            plot_history(hist, RUN_NAME)

        for recording_id in fold["test"]:
            pred, true = predict(model, make_loader(recordings, [recording_id], mean, std))
            metrics = get_metrics(true, pred)
            metrics["recording"] = recording_id
            results.append(metrics)
            confusion += confusion_matrix(true, pred, labels=[0, 1, 2])

    # 3. Average over recordings (mean ± std) and per-class accuracy
    summary = {}
    for metric in ["accuracy", "precision", "recall", "f1"]:
        values = [r[metric] for r in results]
        summary[metric] = {"mean": float(np.mean(values)), "std": float(np.std(values))}
        print(f"Test {metric}: {summary[metric]['mean']:.4f} ± {summary[metric]['std']:.4f}")

    per_class_acc = confusion.diagonal() / confusion.sum(axis=1)
    print("Per-class accuracy:", dict(zip(CLASSES, per_class_acc.round(3))))

    save_confusion_matrix(confusion)
    with open(OUT_DIR / f"{RUN_NAME}_results.json", "w") as f:
        json.dump({"best_params": best, "search": search, "summary": summary, "per_class_accuracy": per_class_acc.tolist(),
                   "confusion_matrix": confusion.tolist(), "recordings": results}, f, indent=2)