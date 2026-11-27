import json
from pathlib import Path

import numpy as np

# Configuration (follows the reference paper: subject-wise K-fold CV, training data split 85/15 into train/val)
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
PROCESSED_DIR = DATA_DIR / "processed"
FOLDS_FILE = DATA_DIR / "folds.json"
SEED = 42
N_SUBJECTS = None  # subset of recordings to use
N_FOLDS = 10      # 10 folds
VAL_FRACTION = 0.1


def create_folds(recording_ids, n_folds, val_fraction, seed):
    """Each recording is in the test set of exactly one fold; the rest is split into train/val by recording."""
    rng = np.random.default_rng(seed)
    shuffled = [recording_ids[i] for i in rng.permutation(len(recording_ids))]
    test_groups = [group.tolist() for group in np.array_split(shuffled, n_folds)]

    folds = []
    for fold_number, test_ids in enumerate(test_groups):
        remaining = [r for r in shuffled if r not in test_ids]
        n_val = round(val_fraction * len(remaining))
        folds.append({"train": remaining[n_val:], "val": remaining[:n_val], "test": test_ids})

    return folds


if __name__ == "__main__":

    # Use only recordings that kept at least one valid epoch
    recording_ids = []
    for path in sorted(PROCESSED_DIR.glob("sub-*.npz")):
        if len(np.load(path)["y"]) > 0:
            recording_ids.append(path.stem)

    # Random subset of recordings
    rng = np.random.default_rng(SEED)
    subset = [recording_ids[i] for i in rng.permutation(len(recording_ids))[:N_SUBJECTS]]

    folds = create_folds(subset, N_FOLDS, VAL_FRACTION, SEED)

    with open(FOLDS_FILE, "w") as f:
        json.dump(folds, f, indent=2)

    print(f"{len(subset)} recordings, {N_FOLDS} folds")
    print(f"Fold 0: train {len(folds[0]['train'])}, val {len(folds[0]['val'])}, test {len(folds[0]['test'])}")
    print(f"Saved to {FOLDS_FILE}")