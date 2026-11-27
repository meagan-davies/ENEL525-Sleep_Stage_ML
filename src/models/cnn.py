import copy
import itertools
import json
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# Configuration
ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "data" / "processed"
FOLDS_FILE = ROOT / "data" / "folds.json"
OUT_DIR = ROOT / "results" / "cnn"
EEG_CHANNELS = ["PSG_F3", "PSG_F4", "PSG_C3", "PSG_C4", "PSG_O1", "PSG_O2"]  # order in the processed files
CLASSES = ["Wake", "NREM", "REM"]
SEED = 42

# Experiment: control is one frontal channel + causal; change these for the ablations
CHANNELS = ["PSG_F3"]
CAUSAL = True
RUN_NAME = "_".join(CHANNELS + ["causal" if CAUSAL else "noncausal"])

# Model and training (laptop settings; paper uses 256 filters in the last block and 100 iterations)
N_SAMPLES = 3000
ENCODER_FILTERS = [(16, 5), (32, 3), (32, 3), (64, 3)]  # (filters, kernel) per block
KERNEL = 3  # temporal kernel -> sees 7 epochs (3.5 min)
BATCH_EPOCHS = 100  # consecutive epochs per training step
MAX_ITERATIONS, PATIENCE = 15, 5
GRID = {"lr": [3e-4, 1e-3, 3e-3], "dropout": [0.01]}  # searched on the validation set of fold 0 (higher lr than the paper: far fewer iterations)
TUNE_ITERATIONS = 6


# Model: encodes each 30 s epoch separately, then looks at neighbouring epochs
class EpochEncoder(nn.Module):

    def __init__(self, n_channels, dropout):
        super().__init__()

        # Four blocks of: conv, conv, max pooling, spatial dropout
        layers = []
        in_channels = n_channels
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

    def classify(self, codes):
        # (n_epochs, 64) -> (1, 64, n_epochs) -> class scores (n_epochs, 3)
        return self.temporal(codes.T.unsqueeze(0)).squeeze(0).T

    def forward(self, x):
        return self.classify(self.encoder(x))


# Data
def find_runs(epoch_index):

    # Removing artifacts leaves gaps, so split each night into stretches of consecutive epochs
    breaks = list(np.where(np.diff(epoch_index) != 1)[0] + 1)
    starts = [0] + breaks
    stops = breaks + [len(epoch_index)]
    return list(zip(starts, stops))


def load_recordings(recording_ids):

    channel_idx = [EEG_CHANNELS.index(c) for c in CHANNELS]
    recordings = {}
    for recording_id in recording_ids:
        data = np.load(PROCESSED_DIR / f"{recording_id}.npz")
        recordings[recording_id] = (data["X"][:, channel_idx], data["y"], find_runs(data["epoch_index"]))
    return recordings


def get_channel_stats(recordings, train_ids):

    # Mean and std per channel from the training recordings only (no leakage)
    train_data = np.concatenate([recordings[i][0] for i in train_ids])
    return train_data.mean(axis=(0, 2), keepdims=True), train_data.std(axis=(0, 2), keepdims=True)


def to_tensor(X, mean, std):
    return torch.from_numpy((X - mean) / std)  # z-score


def make_chunks(recordings, train_ids):

    # Each chunk is up to BATCH_EPOCHS consecutive epochs from one recording (one training step)
    chunks = []
    for recording_id in train_ids:
        for start, stop in recordings[recording_id][2]:
            for chunk_start in range(start, stop, BATCH_EPOCHS):
                chunks.append((recording_id, chunk_start, min(chunk_start + BATCH_EPOCHS, stop)))
    return chunks


def predict_recording(model, recording, mean, std):

    X, y, runs = recording
    true_labels, predicted_labels = [], []

    model.eval()
    with torch.no_grad():
        for start, stop in runs:
            x = to_tensor(X[start:stop], mean, std)
            codes = torch.cat([model.encoder(chunk) for chunk in x.split(200)])  # in chunks to save memory
            predicted_labels.append(model.classify(codes).argmax(dim=1).numpy())
            true_labels.append(y[start:stop])

    return np.concatenate(true_labels), np.concatenate(predicted_labels)


# Training
def train_model(recordings, fold, lr, dropout, max_iterations, mean, std):

    torch.manual_seed(SEED)
    random.seed(SEED)
    model = SleepCNN(len(CHANNELS), CAUSAL, dropout)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Class weights: Wake and REM are rare, so mistakes on them count more (stops the model predicting NREM everywhere)
    train_labels = np.concatenate([recordings[i][1] for i in fold["train"]])
    class_counts = np.bincount(train_labels, minlength=3)
    weights = torch.tensor(len(train_labels) / (3 * class_counts), dtype=torch.float32)
    loss_function = nn.CrossEntropyLoss(weight=weights)

    chunks = make_chunks(recordings, fold["train"])
    n_train_epochs = sum(stop - start for _, start, stop in chunks)
    best_f1, best_weights, wait = -1, None, 0
    history = []

    for iteration in range(1, max_iterations + 1):

        # One pass over the training data
        start_time = time.time()
        model.train()
        random.shuffle(chunks)
        total_loss = 0

        for recording_id, start, stop in chunks:
            X, y, _ = recordings[recording_id]
            x_batch = to_tensor(X[start:stop], mean, std)
            y_batch = torch.from_numpy(y[start:stop])

            optimizer.zero_grad()
            loss = loss_function(model(x_batch), y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y_batch)

        # Validation
        results = [predict_recording(model, recordings[i], mean, std) for i in fold["val"]]
        true_labels = np.concatenate([r[0] for r in results])
        predicted_labels = np.concatenate([r[1] for r in results])
        val_accuracy = accuracy_score(true_labels, predicted_labels)
        val_f1 = f1_score(true_labels, predicted_labels, average="macro")

        history.append({"train_loss": total_loss / n_train_epochs, "val_accuracy": val_accuracy, "val_f1": val_f1})
        print(f"  iteration {iteration} ({time.time() - start_time:.0f} s): loss {history[-1]['train_loss']:.4f}, val acc {val_accuracy:.4f}, val F1 {val_f1:.4f}")

        # Keep the best model and stop early if validation F1 stops improving
        if val_f1 > best_f1:
            best_f1, best_weights, wait = val_f1, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    model.load_state_dict(best_weights)
    return model, history, best_f1


def tune_hyperparameters(recordings, fold):

    # Grid search on the validation set of fold 0 (test data is never used)
    mean, std = get_channel_stats(recordings, fold["train"])
    search = []

    for lr, dropout in itertools.product(GRID["lr"], GRID["dropout"]):
        print(f"Tuning: lr={lr}, dropout={dropout}")
        _, _, val_f1 = train_model(recordings, fold, lr, dropout, TUNE_ITERATIONS, mean, std)
        search.append({"lr": lr, "dropout": dropout, "val_f1": val_f1})

    best = max(search, key=lambda result: result["val_f1"])
    print(f"Best: lr={best['lr']}, dropout={best['dropout']}, val F1={best['val_f1']:.4f}\n")
    return best, search


# Evaluation and plots
def subject_metrics(true_labels, predicted_labels):

    return {
        "accuracy": accuracy_score(true_labels, predicted_labels),
        "precision": precision_score(true_labels, predicted_labels, average="macro", zero_division=0),
        "recall": recall_score(true_labels, predicted_labels, average="macro", zero_division=0),
        "f1": f1_score(true_labels, predicted_labels, average="macro", zero_division=0),
    }


def save_confusion_matrix(confusion):

    normalized = confusion / confusion.sum(axis=1, keepdims=True)
    ConfusionMatrixDisplay(normalized, display_labels=CLASSES).plot(values_format=".2f", cmap="Blues")
    plt.title(f"{RUN_NAME} (test, row-normalized)")
    plt.savefig(OUT_DIR / f"{RUN_NAME}_confusion_matrix.png", dpi=200, bbox_inches="tight")
    plt.close()


def save_learning_curve(history):

    plt.plot([h["train_loss"] for h in history], label="Train loss")
    plt.plot([h["val_accuracy"] for h in history], label="Val accuracy")
    plt.plot([h["val_f1"] for h in history], label="Val macro-F1")
    plt.xlabel("Iteration")
    plt.title(f"{RUN_NAME} learning curve (fold 0)")
    plt.legend()
    plt.savefig(OUT_DIR / f"{RUN_NAME}_learning_curve.png", dpi=200, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(FOLDS_FILE) as f:
        folds = json.load(f)

    # Load every recording once (only the selected channels)
    all_ids = sorted({i for fold in folds for split in ("train", "val", "test") for i in fold[split]})
    recordings = load_recordings(all_ids)

    # 1. Hyperparameter search
    best, search = tune_hyperparameters(recordings, folds[0])

    # 2. Cross-validation: every recording is tested once, by a model that never saw it
    subject_results = []
    confusion = np.zeros((3, 3), dtype=int)

    for fold_number, fold in enumerate(folds):
        print(f"Fold {fold_number + 1}/{len(folds)}")
        mean, std = get_channel_stats(recordings, fold["train"])
        model, history, _ = train_model(recordings, fold, best["lr"], best["dropout"], MAX_ITERATIONS, mean, std)

        if fold_number == 0:
            save_learning_curve(history)

        for recording_id in fold["test"]:
            true_labels, predicted_labels = predict_recording(model, recordings[recording_id], mean, std)
            metrics = subject_metrics(true_labels, predicted_labels)
            metrics["subject"] = recording_id
            subject_results.append(metrics)
            confusion += confusion_matrix(true_labels, predicted_labels, labels=[0, 1, 2])

    # 3. Average over subjects
    summary = {}
    for metric in ["accuracy", "precision", "recall", "f1"]:
        values = [result[metric] for result in subject_results]
        summary[metric] = {"mean": float(np.mean(values)), "std": float(np.std(values))}
        print(f"Test {metric}: {summary[metric]['mean']:.4f} ± {summary[metric]['std']:.4f}")

    save_confusion_matrix(confusion)
    with open(OUT_DIR / f"{RUN_NAME}_results.json", "w") as f:
        json.dump({"best_params": best, "search": search, "summary": summary,
                   "confusion_matrix": confusion.tolist(), "subjects": subject_results}, f, indent=2)