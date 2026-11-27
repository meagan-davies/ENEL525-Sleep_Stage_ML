from pathlib import Path

import mne
import numpy as np
import pandas as pd

# Configuration
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
EEG_CHANNELS = ["PSG_F3", "PSG_F4", "PSG_C3", "PSG_C4", "PSG_O1", "PSG_O2"]
LABEL_MAP = {0: 0, 1: 1, 2: 1, 3: 1, 4: 2}  # Wake, N1-N3 -> NREM, REM (-2 artifacts and 8 disconnections are dropped)
EPOCH_DURATION = 30
LOW_FREQ, HIGH_FREQ = 0.3, 35.0
TARGET_SFREQ = 100  # Hz, same as the reference paper -> 3000 samples per 30 s epoch
MAX_RECORDINGS = None  # only process this many recordings (None = all 128, which takes much longer)


# Preprocess one PSG recording
def preprocess_recording(edf_path):

    events_path = edf_path.with_name(edf_path.name.replace("_eeg.edf", "_events.tsv"))
    events = pd.read_csv(events_path, sep="\t")

    # Load and filter EEG
    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
    raw.pick(EEG_CHANNELS)
    raw.notch_filter(freqs=50, verbose=False)
    raw.filter(l_freq=LOW_FREQ, h_freq=HIGH_FREQ, method="fir", verbose=False)

    # Resample to 100 Hz (annotations are in original samples, so keep the original rate for converting)
    original_sfreq = raw.info["sfreq"]
    raw.resample(TARGET_SFREQ, verbose=False)

    eeg_data = raw.get_data() * 1e6  # V to µV
    n_samples = EPOCH_DURATION * TARGET_SFREQ

    X, y, epoch_index = [], [], []

    for epoch_number, event in enumerate(events.itertuples(index=False)):

        # Drop artifacts, disconnections, and unscored epochs
        if event.stage_hum not in LABEL_MAP:
            continue

        start = round((event.begsample - 1) * TARGET_SFREQ / original_sfreq)
        epoch = eeg_data[:, start:start + n_samples]

        # Drop incomplete epochs, missing values, and flat (disconnected) channels
        incomplete = epoch.shape != (len(EEG_CHANNELS), n_samples)
        if incomplete or np.isnan(epoch).any() or (epoch.std(axis=1) < 1e-3).any():
            continue

        X.append(epoch)
        y.append(LABEL_MAP[event.stage_hum])
        epoch_index.append(epoch_number)
        
    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y, dtype=np.int64),
        np.asarray(epoch_index, dtype=np.int64),
    )


# Process and save all recordings
if __name__ == "__main__":

    OUTPUT_DIR = DATA_DIR / "processed"
    OUTPUT_DIR.mkdir(exist_ok=True)

    edf_files = sorted(DATA_DIR.glob("sub-*/eeg/*_acq-psg_eeg.edf"))[:MAX_RECORDINGS]
    class_counts = np.zeros(3, dtype=int)

    for i, edf_path in enumerate(edf_files, 1):

        recording_id = edf_path.parts[-3]
        print(f"Processing {i}/{len(edf_files)}: {recording_id}")

        X, y, epoch_index = preprocess_recording(edf_path)

        np.savez_compressed(
            OUTPUT_DIR / f"{recording_id}.npz",
            X=X,
            y=y,
            epoch_index=epoch_index,
        )

        class_counts += np.bincount(y, minlength=3)

    print("\nProcessing complete.")
    print(f"Recordings processed: {len(edf_files)}")
    print(f"Total epochs: {class_counts.sum()}")
    print("Class distribution:", class_counts)