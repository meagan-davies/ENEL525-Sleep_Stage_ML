import json
from pathlib import Path

import numpy as np

# Configuration
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
PROC_DIR, SPLIT_DIR = DATA_DIR / "processed", DATA_DIR / "splits"
SEED = 42
N_SUBJECTS = 40  # subset of recordings (None = use all); ~2.5 GB in RAM at 100 Hz
SFREQ = 100
TRAIN_FRAC, VAL_FRAC = 0.8, 0.1  # remaining 10% is test

if __name__ == "__main__":

    SPLIT_DIR.mkdir(exist_ok=True)

    # Shuffle whole recordings (never epochs) so no participant appears in two splits
    files = sorted(PROC_DIR.glob("sub-*.npz"))
    files = [files[i] for i in np.random.default_rng(SEED).permutation(len(files))][:N_SUBJECTS]
    n_train, n_val = round(TRAIN_FRAC * len(files)), round(VAL_FRAC * len(files))
    splits = {"train": files[:n_train], "val": files[n_train:n_train + n_val], "test": files[n_train + n_val:]}

    for name, group in splits.items():
        X, y, subj = [], [], []
        for f in group:
            d = np.load(f)
            if len(d["y"]) == 0:
                continue
            X.append(d["X"]); y.append(d["y"]); subj += [f.stem] * len(d["y"])

        X, y, subj = np.concatenate(X), np.concatenate(y), np.array(subj)
        np.savez(SPLIT_DIR / f"{name}.npz", X=X, y=y, subject=subj, sfreq=SFREQ)
        print(f"{name}: {len(group)} recordings, X {X.shape}, class counts {np.bincount(y, minlength=3)}")

    # Record which recordings went where (for the report and reproducibility)
    with open(SPLIT_DIR / "split_subjects.json", "w") as f:
        json.dump({k: [p.stem for p in v] for k, v in splits.items()}, f, indent=2)