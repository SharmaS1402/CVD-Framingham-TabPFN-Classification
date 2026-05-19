# CVD Classification on the Framingham Heart Study Dataset

A binary classification project to predict 10-year risk of Coronary Heart Disease (CHD) using the Framingham Heart Study dataset. The project investigates the effect of two class-imbalance handling strategies — **Random Oversampling** and **SMOTE** — on the performance of five classifiers, with full explainability analysis via SHAP.

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Preprocessing Pipeline](#preprocessing-pipeline)
- [Class Imbalance Handling](#class-imbalance-handling)
- [Models](#models)
- [Evaluation](#evaluation)
- [Explainability](#explainability)
- [Setup & Usage](#setup--usage)
- [Dependencies](#dependencies)

---

## Overview

The Framingham Heart Study dataset suffers from significant class imbalance — the majority of patients did not develop CHD within 10 years. Naive classifiers trained on imbalanced data tend to ignore the minority class entirely. This project compares two oversampling approaches side-by-side:

| Experiment | Notebook | Technique |
|------------|----------|-----------|
| 1 | `framingham-random_oversampling.ipynb` | Random oversampling (with replacement) |
| 2 | `framingham-SMOTE.ipynb` | SMOTE (Synthetic Minority Oversampling Technique) |

Both experiments share an identical preprocessing pipeline and model suite, making results directly comparable.

---

## Dataset

- **Source:** [Framingham Heart Study — Kaggle](https://www.kaggle.com/datasets/framingham-heart-study)
- **File:** `framingham_heart_study.csv`
- **Target:** `TenYearCHD` — binary (0 = no CHD, 1 = CHD within 10 years)

### Features

| Feature | Type | Description |
|---------|------|-------------|
| `age` | Continuous | Age in years |
| `education` | Categorical | Education level |
| `cigsPerDay` | Continuous | Cigarettes smoked per day |
| `BPMeds` | Binary | On blood pressure medication |
| `totChol` | Continuous | Total cholesterol (mg/dL) |
| `sysBP` | Continuous | Systolic blood pressure |
| `diaBP` | Continuous | Diastolic blood pressure |
| `BMI` | Continuous | Body Mass Index |
| `heartRate` | Continuous | Resting heart rate |
| `glucose` | Continuous | Blood glucose level |
| `TenYearCHD` | Binary | **Target** — 10-year CHD risk |

**Columns with missing values:** `education`, `cigsPerDay`, `BPMeds`, `totChol`, `BMI`, `heartRate`, `glucose`

---

## Project Structure

```
├── framingham-random_oversampling.ipynb   # Experiment 1: Random oversampling
├── framingham-SMOTE.ipynb                 # Experiment 2: SMOTE
│
└── shap outputs/
    ├── shap_summary_xgboost.png
    ├── shap_summary_lightgbm.png
    ├── shap_summary_catboost.png
    ├── shap_summary_tabpfn.png
    └── shap_summary_dnn.png
```

---

## Preprocessing Pipeline

Both notebooks apply the same preprocessing steps before oversampling:

**1. Missing value imputation** (sklearn `ColumnTransformer` + `Pipeline`)
- `heartRate` → mean imputation (symmetric distribution)
- `education`, `cigsPerDay`, `BPMeds`, `totChol`, `BMI`, `glucose` → median imputation (skewed / categorical)

**2. Outlier handling** (IQR clipping)
Applied to all continuous columns: `age`, `cigsPerDay`, `totChol`, `sysBP`, `diaBP`, `BMI`, `heartRate`, `glucose`.
Values outside `Q1 − 1.5×IQR` and `Q3 + 1.5×IQR` are clipped to the boundary rather than removed.

**3. Target verification**
If `TenYearCHD` takes values beyond {0, 1}, any value > 0 is mapped to 1.

---

## Class Imbalance Handling

### Experiment 1 — Random Oversampling
```python
from sklearn.utils import resample

data_minority_upsampled = resample(
    data_minority,
    replace=True,                    # sample with replacement
    n_samples=len(data_majority),    # match majority class size
    random_state=123
)
data_upsampled = pd.concat([data_majority, data_minority_upsampled])
```
Duplicates existing minority samples to reach a 1:1 class ratio. Simple and fast, but may cause overfitting on repeated samples.

### Experiment 2 — SMOTE
```python
from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)
X_resampled, Y_resampled = smote.fit_resample(X, Y)
```
Generates **synthetic** minority samples by interpolating between existing minority instances in feature space. Reduces overfitting risk compared to simple duplication.

> **Note:** `scikit-learn==1.5.2` and `imbalanced-learn==0.12.3` are pinned for compatibility in the SMOTE notebook.

---

## Models

Five classifiers are evaluated in each experiment under a shared 5-fold stratified cross-validation scheme:

| Model | Library | Hyperparameter Tuning |
|-------|---------|----------------------|
| **TabPFN** | `tabpfn` | None (zero-shot prior-fitted network) |
| **LightGBM** | `lightgbm` | GridSearchCV (`n_estimators`, `max_depth`, `learning_rate`) |
| **CatBoost** | `catboost` | GridSearchCV (`iterations`, `depth`, `learning_rate`) |
| **XGBoost** | `xgboost` | GridSearchCV (`n_estimators`, `max_depth`, `learning_rate`) |
| **DNN** | `tensorflow.keras` | Early stopping (`patience=10`) |

### DNN Architecture
```
Input → Dense(128, ReLU) → Dropout(0.3)
      → Dense(64,  ReLU) → Dropout(0.3)
      → Dense(32,  ReLU)
      → Dense(1,   Sigmoid)
```
- Optimizer: Adam
- Loss: Binary cross-entropy
- Scaler: `StandardScaler` (fit on train fold only)
- Max epochs: 100 with early stopping on `val_loss`

### ⚠️ TabPFN — Version & Authentication Notice

The notebooks use `tabpfn` v1 (`TabPFNClassifier` from the original `tabpfn` package), which runs **locally with no authentication required**. However, the TabPFN ecosystem has evolved significantly and newer versions require an access token. Here is what changed and how to handle each case:

#### TabPFN v2 / v2.5+ — Local OSS package (`tabpfn`)

Starting with **v2.5**, the open-source `tabpfn` package requires you to accept a per-version model license and set an authentication token before use.

**Step 1 — Get your token:**
1. Go to [https://ux.priorlabs.ai](https://ux.priorlabs.ai)
2. Navigate to the **Licenses** tab
3. Accept the license for the model version you intend to use (each version — v2.5, v2.6, etc. — has its own license)
4. Copy the token shown in your account

**Step 2 — Set the token:**

On first interactive use, TabPFN opens a browser window automatically for login. For headless or Kaggle/Colab environments where a browser is not available, set the token as an environment variable:

```python
import os
os.environ["TABPFN_TOKEN"] = "your_token_here"
```

Or permanently in your shell:
```bash
export TABPFN_TOKEN="your_token_here"
```

The token is cached locally after the first successful login, so you only need to set it once per machine.

**Usage (v2.5+):**
```python
from tabpfn import TabPFNClassifier

# Use the default (latest) model
model = TabPFNClassifier()

# Or pin to a specific version
from tabpfn.constants import ModelVersion
model = TabPFNClassifier.create_default_for_version(ModelVersion.V2_6)
```

#### TabPFN Cloud API — `tabpfn-client` package

For production use or when GPUs are unavailable, PriorLabs offers a hosted API via the separate `tabpfn-client` package. This also requires authentication:

```bash
pip install tabpfn-client
```

```python
import tabpfn_client

# Interactive login (opens browser)
tabpfn_client.init()

# OR: retrieve and set token programmatically
token = tabpfn_client.get_access_token()

# OR: set token directly to skip interactive flow
tabpfn_client.init(use_server=True, token="your_token_here")
```

```python
from tabpfn_client import TabPFNClassifier

model = TabPFNClassifier()  # cloud-backed, no local GPU needed
model.fit(X_train, y_train)
preds = model.predict(X_test)
```

> **Note:** The cloud API sends your data to PriorLabs servers. Do not use it with sensitive, confidential, or personally identifiable data.

#### Summary — Which package to use?

| Scenario | Package | Auth needed |
|----------|---------|------------|
| Original notebooks (v1) | `tabpfn` (pinned to v1) | ❌ None |
| Local inference with GPU (v2+) | `tabpfn` (latest) | ✅ `TABPFN_TOKEN` env var |
| Cloud inference / no GPU | `tabpfn-client` | ✅ API token via `tabpfn_client.init()` |

To reproduce the original notebooks exactly without authentication, pin the version:
```bash
pip install tabpfn==0.1.9
```

---

## Evaluation

All metrics are averaged over 5 stratified folds:

| Metric | Description |
|--------|-------------|
| Accuracy | Overall correct predictions |
| AUC-ROC | Area under the ROC curve |
| F1 Score | Harmonic mean of precision and recall |
| Precision | True positives / (true + false positives) |
| Recall | True positives / (true + false negatives) |
| Train time | Average training time per fold (seconds) |
| Pred time | Average inference time per fold (seconds) |

### Visualizations produced

- Grouped bar chart: all metrics across models
- Per-metric bar charts (sorted by score)
- Training & prediction time bar charts
- ROC–AUC curve comparison (aggregated over all folds)
- Calibration curves (reliability diagrams)
- Training time vs. AUC scatter plot (log scale)
- Confidence vs. cumulative accuracy curves

---

## Explainability

SHAP (SHapley Additive exPlanations) is used to explain all trained models globally:

| Model | Explainer used |
|-------|---------------|
| XGBoost, LightGBM, CatBoost | `shap.Explainer` (TreeExplainer) |
| TabPFN | `shap.KernelExplainer` (model-agnostic) |
| DNN | `shap.Explainer` on scaled test set |

Each model produces a **beeswarm summary plot** showing feature impact direction and magnitude across the test set, saved as both `.png` (400 dpi).

---

## Setup & Usage

### Install dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost lightgbm catboost tensorflow shap lime tabpfn
pip install scikit-learn==1.5.2 imbalanced-learn==0.12.3   # for SMOTE notebook
```

### Kaggle dataset path

```python
df = pd.read_csv("/kaggle/input/framingham-heart-study/framingham_heart_study.csv")
```

### Run

```bash
# Experiment 1
jupyter notebook framingham-random_oversampling.ipynb

# Experiment 2
jupyter notebook framingham-SMOTE.ipynb
```

Both notebooks are self-contained and run top-to-bottom.

---

## Dependencies

| Library | Purpose |
|---------|---------|
| `pandas`, `numpy` | Data loading and manipulation |
| `matplotlib`, `seaborn` | Visualization |
| `scikit-learn` | Imputation, scaling, cross-validation, metrics |
| `imbalanced-learn` | SMOTE oversampling |
| `xgboost` | XGBoost classifier |
| `lightgbm` | LightGBM classifier |
| `catboost` | CatBoost classifier |
| `tabpfn` | TabPFN zero-shot classifier |
| `tensorflow` / `keras` | Deep Neural Network |
| `shap` | Global & local model explainability |
| `lime` | (imported, available for local explanations) |

---

## References

- Framingham Heart Study: [https://www.framinghamheartstudy.org/](https://www.framinghamheartstudy.org/)
- Chawla, N. V. et al. *"SMOTE: Synthetic Minority Over-sampling Technique."* JAIR, 2002.
- Lundberg, S. M. & Lee, S. I. *"A Unified Approach to Interpreting Model Predictions."* NeurIPS, 2017.
- Hollmann, N. et al. *"TabPFN: A Transformer That Solves Small Tabular Classification Problems in a Second."* ICLR, 2023.