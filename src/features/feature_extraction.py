from pathlib import Path

import numpy as np
from scipy.signal import welch

# Configuration
ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR, FEATURES_DIR = ROOT / "data" / "processed", ROOT / "data" / "features"
EEG_CHANNELS = ["PSG_F3", "PSG_F4", "PSG_C3", "PSG_C4", "PSG_O1", "PSG_O2"]  # order in the processed files
EPOCH_DURATION = 30  # seconds
FREQ_RANGE = (0.3, 35.0)  # passband of the preprocessing filter
BANDS = {  # Hz; classic sleep EEG bands
    "delta": (0.5, 4),   # deep NREM
    "theta": (4, 8),     # light sleep, REM
    "alpha": (8, 12),    # relaxed wake (strongest at O1/O2)
    "sigma": (12, 15),   # sleep spindles (N2)
    "beta": (15, 30),    # alert wake
}


# Time-domain features, each (n_epochs, n_channels)
def time_features(X):
    diff = np.diff(X, axis=-1)
    var = X.var(axis=-1)
    var_diff = diff.var(axis=-1)
    var_diff2 = np.diff(diff, axis=-1).var(axis=-1)
    mobility = np.sqrt(var_diff / var)
    return {
        "rms": np.sqrt(np.mean(X ** 2, axis=-1)),
        "variance": var,
        "waveform_length": np.abs(diff).sum(axis=-1),
        "hjorth_mobility": mobility,
        "hjorth_complexity": np.sqrt(var_diff2 / var_diff) / mobility,
    }


# Frequency-domain features from the Welch power spectral density
def freq_features(X, sfreq):
    f, psd = welch(X, fs=sfreq, nperseg=int(4 * sfreq), axis=-1)  # 4 s windows -> 0.25 Hz resolution
    in_range = (f >= FREQ_RANGE[0]) & (f <= FREQ_RANGE[1])
    f, psd = f[in_range], psd[..., in_range]

    total_power = psd.sum(axis=-1)
    feats = {"mean_frequency": (psd * f).sum(axis=-1) / total_power}
    for band, (lo, hi) in BANDS.items():
        in_band = (f >= lo) & (f < hi)
        feats[f"rel_{band}"] = psd[..., in_band].sum(axis=-1) / total_power  # relative band power
    feats["theta_delta_ratio"] = feats["rel_theta"] / feats["rel_delta"]
    feats["alpha_theta_ratio"] = feats["rel_alpha"] / feats["rel_theta"]
    return feats


# Feature matrix (n_epochs, n_features) and matching column names ("<feature>_<channel>")
def extract_features(X, sfreq):
    X = X.astype(np.float64)
    feats = {**time_features(X), **freq_features(X, sfreq)}
    names = [f"{feat}_{ch}" for feat in feats for ch in EEG_CHANNELS]
    return np.concatenate(list(feats.values()), axis=1).astype(np.float32), names


if __name__ == "__main__":

    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    paths = sorted(PROCESSED_DIR.glob("sub-*.npz"))

    for i, path in enumerate(paths, 1):
        data = np.load(path)
        X, y, epoch_index = data["X"], data["y"], data["epoch_index"]
        if len(y) == 0:
            print(f"{path.stem}: no valid epochs, skipped")
            continue

        sfreq = X.shape[-1] / EPOCH_DURATION  # 3000 samples per 30 s epoch -> 100 Hz
        F, feature_names = extract_features(X, sfreq)
        assert np.isfinite(F).all(), f"Non-finite features in {path.stem}"

        np.savez(FEATURES_DIR / f"{path.stem}.npz", X=F, y=y, epoch_index=epoch_index,
                 feature_names=feature_names)
        print(f"{i}/{len(paths)} {path.stem}: features {F.shape} at {sfreq:g} Hz")

    print(f"Saved {len(feature_names)} features per epoch to {FEATURES_DIR.relative_to(ROOT)}/")
