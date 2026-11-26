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
Raw EEG recordings must be preprocessed before they can be used for model training. To preform the preprocessing this script can be used:
- `python src/data/preprocessing.py`

The script processes the PSG recordings by:
- Selecting the six EEG channels
- Applying bandpass filtering (0.3-35 Hz) and a 50 Hz notch filter
- Extracting 30-second windows
- Mapping the original sleep-stage annotations into three classes: Wake, NREM, and REM
- Excluding annotations with unsupported or invalid labels

Processed recordings are saved as individual .npz files in data/processed/. Each file contains:
- X: EEG signal epochs.
- y: Corresponding sleep-stage labels.
- onsets: Original annotation onset times.