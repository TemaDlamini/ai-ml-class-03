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

## Model and Research Evidence Review

### Research paper
Müller et al. (2025) – *An analytical review of predictive methods for delivery delays in supply chains.*

### What is the paper about?
The paper looks at how machine learning is being used to predict delivery delays. The authors reviewed existing research to understand which models and types of data are commonly used, and what still needs improvement.

### Data and methods
The authors reviewed 29 relevant publications. They found that researchers commonly use historical company and order data to predict delays. Both classification and regression methods are used.

### Metrics and baseline
The reviewed studies use different datasets and evaluation methods, so their results cannot all be compared using one common score. The paper does not provide a single baseline for our project.

In our own experiment, the Logistic Regression pipeline achieved 66.67% accuracy and 69.23% F1, compared with the DummyClassifier baseline's 52.08% accuracy and 68.49% F1.

### Limitations
One limitation is that the studies do not all use the same data or methods. This makes it difficult to compare their results directly. The paper also highlights the need for more research into using models in real business environments.

### How does this relate to our project?
The paper helped me understand why delivery-delay prediction is useful and why the choice of data matters. Our project uses a synthetic dataset, so we cannot assume that the same results would happen with real delivery orders.

### What do I trust?
Our pipeline performs better than the baseline in validation accuracy and F1 score.

### What am I still uncertain about?
I am not yet sure how well the model will perform on future orders or on data it has never seen before.

### What would I test next?
I would evaluate the model using the untouched test set and investigate the late orders it fails to identify.