# ENEL525-Sleep_Stage_ML

### Setting Up Virtual Environment:

**1. Create the environment**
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

### Libraries
- `pip install requirements.txt`

### Data Installation
- The Bitbrain Open Access Sleep (BOAS) dataset: https://openneuro.org/datasets/ds005555/versions/1.1.3 
  - Can be installed using the download instructions, due to dataset size recommend using:
    - `aws s3 sync --no-sign-request s3://openneuro.org/ds005555 ds005555-download/`
    - Further can speed up the process using:
        - `aws configure set default.s3.max_concurrent_requests 64`
        - `aws configure set default.s3.max_queue_size 10000`
        - `aws configure set default.s3.multipart_chunksize 16MB`

