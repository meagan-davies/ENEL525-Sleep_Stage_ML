# ENEL525-Sleep_Stage_ML

## Setting Up:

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

## Data Installation
- The Bitbrain Open Access Sleep (BOAS) dataset: https://openneuro.org/datasets/ds005555/versions/1.1.3 
  - Can be installed using the download instructions, due to dataset size recommend using:
    - `aws s3 sync --no-sign-request s3://openneuro.org/ds005555 ./`
    - Further can speed up the process using:
      - `aws configure set default.s3.max_concurrent_requests 64`
      - `aws configure set default.s3.max_queue_size 10000`
      - `aws configure set default.s3.multipart_chunksize 16MB`

## Data Preprocessing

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

## Train / Validation / Test Split
`split.py` creates ten cross-validation folds using recording-level train, validation, and test splits. Each recording is included in the test set exactly once across the ten folds. The splits are saved in data/folds.json.

## Models

### Logistic Regression & Random Forest

`rf_lr.py` trains and evaluates two feature-based machine learning models:

- **Logistic Regression:** A multinomial classifier trained using the engineered EEG features.
- **Random Forest:** An ensemble of 300 decision trees trained using the same feature set.

Both models use 78 engineered features extracted from the six EEG channels. These include time-domain and frequency-domain characteristics such as RMS, variance, waveform length, Hjorth parameters, and relative frequency-band power.

**Training and evaluation**

- A logarithmic transformation is applied to the input features.
- Logistic regression uses standardization, with scaling parameters fitted using training data only.
- Random forest uses the `balanced_subsample` class-weighting option when balanced weighting is selected.
- Two class-weighting approaches are evaluated: balanced and unweighted.
- Two channel configurations are compared: all six EEG channels and F3 only.
- Hyperparameters are selected using macro-F1 on the validation set of the first fold.
- The selected hyperparameters are kept fixed across all ten cross-validation folds.
- Each fold is trained independently, and its held-out recordings are used for testing.
- Accuracy, macro precision, macro recall, and macro-F1 are calculated for each test recording.

**Hyperparameter tuning**

The script evaluates the following parameter combinations:

| Model | Hyperparameters |
|---|---|
| Logistic Regression | `C`: 0.001, 0.01, 0.1, 1, 10 |
| Random Forest | `max_depth`: None or 20 |
| Random Forest | `min_samples_leaf`: 1 or 5 |
| Random Forest | `max_features`: sqrt or 0.3 |

**Results**

The script saves the following outputs in `results/rf_lr/`:

- `*_results.json`: Selected hyperparameters, validation search results, performance metrics, confusion matrices, and per-recording results.
- `*_confusion_matrix.png`: Pooled confusion matrices showing prediction counts and row-normalized recall.
- `*_feature_importance.png`: Permutation feature importance plots for the balanced random forest models.

Permutation importance is calculated on each fold's validation data by measuring the decrease in macro-F1 when individual features are shuffled. The importance values are then averaged across folds.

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
| 1. Preprocess | `python src/data/preprocessing.py` | `data/processed/` |
| 2. Explore | `python src/data/explore.py` | `figures/` |
| 3. Feature extraction | `python src/features/feature_extraction.py` | `data/features/` |
| 4. Split | `python src/data/split.py` | `data/folds.json` |
| 5.1 LR and RF | `python src/models/rf_lr.py` | `results/rf_lr/` |
| 5.2 CNN | `python src/models/cnn.py` | `results/cnn/` |