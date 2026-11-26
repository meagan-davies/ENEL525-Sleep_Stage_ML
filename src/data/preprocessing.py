
from pathlib import Path

import mne
import numpy as np
import pandas as pd

# Configuration
DATA_DIR = Path(r"C:\Users\meaga\Programming\University\ENEL 525\ENEL525-Sleep_Stage_ML\data")
EEG_CHANNELS = ["PSG_F3", "PSG_F4", "PSG_C3", "PSG_C4", "PSG_O1", "PSG_O2"]
LABEL_MAP = {0: 0, 1: 1, 2: 1, 3: 1, 4: 2}
EPOCH_DURATION = 30
LOW_FREQ, HIGH_FREQ = 0.3, 35.0


# Preprocess one PSG recording
def preprocess_recording(edf_path):

    events_path = edf_path.with_name(edf_path.name.replace("_eeg.edf", "_events.tsv"))
    events = pd.read_csv(events_path, sep="\t")

    # Load and filter EEG
    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
    raw.pick(EEG_CHANNELS)
    raw.notch_filter(freqs=50, verbose=False)
    raw.filter(l_freq=LOW_FREQ, h_freq=HIGH_FREQ, method="fir", verbose=False)

    eeg_data = raw.get_data() * 1e6  # V to µV
    sfreq = raw.info["sfreq"]
    n_samples = int(EPOCH_DURATION * sfreq)

    # Extract epochs and labels
    X, y, onsets = [], [], []

    for event in events.itertuples(index=False):
        if event.stage_hum not in LABEL_MAP:
            continue

        start, stop = event.begsample - 1, event.endsample
        epoch = eeg_data[:, start:stop]

        if epoch.shape != (len(EEG_CHANNELS), n_samples):
            continue

        X.append(epoch)
        y.append(LABEL_MAP[event.stage_hum])
        onsets.append(event.onset)

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y, dtype=np.int64),
        np.asarray(onsets)
    )


# Process and save all recordings
OUTPUT_DIR = DATA_DIR / "processed"
OUTPUT_DIR.mkdir(exist_ok=True)

if __name__ == "__main__":

    edf_files = sorted(DATA_DIR.glob("sub-*/eeg/*_acq-psg_eeg.edf"))
    class_counts = np.zeros(3, dtype=int)

    for i, edf_path in enumerate(edf_files, 1):

        recording_id = edf_path.parts[-3]
        print(f"Processing {i}/{len(edf_files)}: {recording_id}")

        X, y, onsets = preprocess_recording(edf_path)

        np.savez_compressed(
            OUTPUT_DIR / f"{recording_id}.npz",
            X=X,
            y=y,
            onsets=onsets
        )

        class_counts += np.bincount(y, minlength=3)

    print("\nProcessing complete.")
    print(f"Recordings processed: {len(edf_files)}")
    print(f"Total epochs: {class_counts.sum()}")
    print("Class distribution:", class_counts)