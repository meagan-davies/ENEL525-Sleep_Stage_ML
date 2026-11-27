# ENEL525-Sleep_Stage_ML

### Setting Up:

**1. Create a virtual environment**
From the project root directory, run:

`python -m venv .venv`

**2. Activate the environment**
| Operating system | Command |
|---|---|
| Windows| `.venv\Scripts\activate` |
| macOS / Linux | `source .venv/bin/activate` |

**3. Install dependencies**

`python -m pip install --upgrade pip`

`python -m pip install -r requirements.txt`

### Data Installation
- The Bitbrain Open Access Sleep (BOAS) dataset: https://openneuro.org/datasets/ds005555/versions/1.1.3 
  - Can be installed using the download instructions, due to dataset size recommend using:
    - `aws s3 sync --no-sign-request s3://openneuro.org/ds005555 ./`
    - Further can speed up the process using:
      - `aws configure set default.s3.max_concurrent_requests 64`
      - `aws configure set default.s3.max_queue_size 10000`
      - `aws configure set default.s3.multipart_chunksize 16MB`

### Data Preprocessing

Raw EEG recordings must be preprocessed before they can be used for model training. Run:

`python src/data/preprocessing.py`

The script processes the PSG recordings by:
- Selecting six EEG channels (F3, F4, C3, C4, O1, O2)
- Applying a 50 Hz notch filter and a 0.3–35 Hz bandpass filter
- Resampling the signals to 100 Hz
- Extracting 30-second epochs (3,000 samples per channel)
- Mapping the original sleep-stage annotations into three classes: Wake, NREM, and REM
- Excluding epochs with unsupported or invalid annotations

Processed recordings are saved as individual `.npz` files in `data/processed/`. Each file contains:
- `X`: EEG signal epochs
- `y`: Corresponding sleep-stage labels
- `epoch_index`: Original epoch indices, used to identify gaps between consecutive epochs

### Train / Validation / Test Split
`split.py` creates participant-level train, validation, and test splits to prevent recordings from the same participant appearing in multiple sets. The splits are saved in `data/folds.json`.

### CNN

`cnn.py` trains a 1D Convolutional Neural Network (CNN) to classify EEG epochs into Wake, NREM, and REM sleep stages.

The model consists of two stages:

**Feature Extraction**
- Four convolutional blocks, each containing two 1D convolution layers, ReLU activations, and max pooling.
- A linear layer converts the extracted features into a 64-dimensional representation for each epoch.

**Temporal Classification**
- Three temporal convolution layers process the sequence of epoch representations.
- Causal convolutions use the current epoch and the six preceding epochs to capture temporal context.
- The final layer outputs predictions for the three sleep stages.

**Training**
- Per-channel z-score normalization using training-set statistics only.
- Class-weighted cross-entropy loss to address class imbalance.
- Adam optimizer with a learning rate of 0.0003.
- Hyperparameter tuning using validation macro-F1.
- Early stopping based on validation macro-F1 (maximum 15 training iterations, patience of 5).

### Pipeline
Run all commands from the project root, in this order:

| Step | Command | Output |
|---|---|---|
| 1. Preprocess | `python src/data/preprocessing.py` | `data/processed/sub-*.npz` |
| 2. Explore | `python src/data/explore.py` | `figures/` |
| 3. Split | `python src/data/split.py` | `data/splits/{train,val,test}.npz`, `split_subjects.json` |
| 4.1 CNN | `python src/models/cnn.py` | `results/cnn/` |