from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import welch

# Configuration
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR, FIG_DIR = ROOT / "data", ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)
SFREQ = 100
CLASSES = ["Wake", "NREM", "REM"]
RAW_LABELS = {-2: "Artifact", 0: "Wake", 1: "N1", 2: "N2", 3: "N3", 4: "REM", 8: "Disconn."}

if __name__ == "__main__":

    # Raw human labels (before mapping) show what gets removed
    events = pd.concat(pd.read_csv(p, sep="\t") for p in DATA_DIR.glob("sub-*/eeg/*_acq-psg_events.tsv"))
    raw_counts = events["stage_hum"].value_counts().sort_index()
    print("Raw label counts:\n", raw_counts.rename(index=RAW_LABELS), "\n")

    # Processed class distribution and epochs per recording
    files = sorted((DATA_DIR / "processed").glob("sub-*.npz"))
    ys = [np.load(f)["y"] for f in files]
    counts = np.array([np.bincount(y, minlength=3) for y in ys])
    print(f"Recordings: {len(files)} | epochs per recording (min/mean/max): {counts.sum(1).min()}/{counts.sum(1).mean():.0f}/{counts.sum(1).max()}")
    print("Total per class:", dict(zip(CLASSES, counts.sum(0))), "| %:", (100 * counts.sum(0) / counts.sum()).round(1))

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].bar([RAW_LABELS.get(k, k) for k in raw_counts.index], raw_counts.values)
    ax[0].set(title="Raw labels (human)", ylabel="30 s epochs")
    ax[1].bar(CLASSES, counts.sum(0), color=["tab:orange", "tab:blue", "tab:green"])
    ax[1].set(title="Processed classes")
    plt.tight_layout(); plt.savefig(FIG_DIR / "class_distribution.png", dpi=200); plt.close()

    # One example recording: hypnogram, mean PSD per class, example epoch per class (C3)
    d = np.load(files[0]); X, y = d["X"], d["y"]
    print(f"\nExample {files[0].stem}: X {X.shape}, NaNs: {np.isnan(X).sum()}, amplitude std: {X.std():.1f} µV")
    ch = 2  # PSG_C3

    fig, ax = plt.subplots(1, 3, figsize=(15, 3.5))
    ax[0].step(np.arange(len(y)) * 0.5 / 60, y, where="post")
    ax[0].set(title="Hypnogram", xlabel="Time (h)", yticks=[0, 1, 2], yticklabels=CLASSES)
    for c, name in enumerate(CLASSES):
        f, p = welch(X[y == c, ch], fs=SFREQ, nperseg=2 * SFREQ)
        ax[1].semilogy(f[f <= 35], p.mean(0)[f <= 35], label=name)
        ax[2].plot(np.arange(X.shape[2]) / SFREQ, X[y == c, ch][0] + c * 200, label=name)
    ax[1].set(title="Mean PSD (C3)", xlabel="Frequency (Hz)", ylabel="µV²/Hz"); ax[1].legend()
    ax[2].set(title="Example epochs (C3, offset)", xlabel="Time (s)"); ax[2].legend()
    plt.tight_layout(); plt.savefig(FIG_DIR / "example_recording.png", dpi=200); plt.close()