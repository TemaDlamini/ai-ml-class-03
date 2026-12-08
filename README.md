# Evaluation and Feature Engineering

Veenode Learn AI/ML class kit. All learning files are provided individually.

## Start in Google Colab

1. Open Google Colab and upload `Class-03-Guided-Demo.ipynb`.
2. Upload `arete_orders.csv` to the runtime Files panel.
3. Run the notebook cells in order. Uploaded files must be uploaded again after a runtime reset.

## Run locally

### 1. Create a virtual environment

**Windows (PowerShell):**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 3. Run the notebook

Start JupyterLab:

```bash
python -m jupyter lab
```

Open `Class-03-Guided-Demo.ipynb` and run the cells in order.

Keep `arete_orders.csv` in the project folder so the notebook can access the dataset.

The requirements file pins the dependency versions used for this project.

## Reproducibility

The dataset is split into:
- 60% training data
- 20% validation data
- 20% test data

The split uses stratification to preserve the target-class proportions and `random_state=42` for reproducibility.

The test set is kept separate from training and validation. Assertions check that the data splits do not overlap.


The Arete dataset is synthetic practice data. PDF files contain the accompanying lesson resources.
