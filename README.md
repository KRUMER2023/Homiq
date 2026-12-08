---
title: Homiq
emoji: 🏠
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
short_description: House price predictor trained on Ames, Iowa sales
---

<div align="center">

  # Homiq

  ### *End-to-end residential price estimation powered by Gradient Boosting and FastAPI*

  <p align="center">
    <strong>Homiq predicts house sale prices in Ames, Iowa from nine everyday property attributes—combining a leakage-free scikit-learn pipeline, strict Pydantic validation, batch CSV inference, and a zero-build web interface in a single Docker-ready service.</strong>
  </p>

  <p>
    <img src="https://img.shields.io/badge/Python-3.14-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.14" />
    <img src="https://img.shields.io/badge/FastAPI-0.165-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" />
    <img src="https://img.shields.io/badge/scikit--learn-1.7.2-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="scikit-learn 1.7.2" />
    <img src="https://img.shields.io/badge/Pydantic-2.14-E92063?style=for-the-badge&logo=pydantic&logoColor=white" alt="Pydantic" />
    <img src="https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white" alt="Docker" />
  </p>

  <br />

  <img src="assets/screenshot.png" alt="Homiq Web Interface Screenshot" width="760" />

  <p><sub><i>Fig 1.0: Homiq web interface featuring single-house estimation, one-click presets, and batch CSV prediction</i></sub></p>

</div>

---

## 🧭 Table of Contents

- [💡 The Problem & The Solution](#-the-problem--the-solution)
- [✨ Key Features](#-key-features)
- [🧩 Architecture & Design Decisions](#-architecture--design-decisions)
- [🛠️ Technical Challenges & Creative Solutions](#️-technical-challenges--creative-solutions)
- [📁 Project Directory Structure](#-project-directory-structure)
- [📡 API Reference & Usage](#-api-reference--usage)
- [🚀 Quickstart & Installation](#-quickstart--installation)
- [📄 License](#-license)
- [🔮 Roadmap](#-roadmap)

---

## 💡 The Problem & The Solution

### The Problem

Raw real estate datasets—such as the classic 80-column Ames Housing dataset—are difficult to use directly in production applications. Asking end users for dozens of obscure zoning codes or basement finish ratings creates friction, while naive ML prototypes often suffer from preprocessing leakage, unscaled dollar-error bias on skewed prices, and silent failures when served over an API.

```text
[80+ Raw Columns] ──▶ [Ad-Hoc Notebook] ──▶ [Leaked Scaling / Skewed Errors] ──▶ [Fragile Script]
```

### The Homiq Experience

Homiq distills the Ames Housing dataset down to **nine intuitive property inputs** (`area`, `bedrooms`, `bathrooms`, `age`, `quality`, `basement_area`, `garage_cars`, `lot_area`, and `neighborhood`) and packages the entire preprocessing and inference workflow into a single serialized `TransformedTargetRegressor` + `Pipeline` artifact served by **FastAPI**.

```text
[9 Property Inputs / CSV] ──▶ [Pydantic Validation] ──▶ [Serialized sklearn Pipeline] ──▶ [Price + Likely Range + OOD Warnings]
```

Users can estimate a single home via the browser form (or four one-click presets), upload a CSV of up to **500 homes** for bulk valuation, or integrate directly against the OpenAPI-documented REST endpoints.

---

## ✨ Key Features

| Feature | Description |
| :--- | :--- |
| **Single-House Price Estimation** | Predicts USD sale price from 9 property attributes via `POST /predict`, returning a point estimate and a typical error band (`±7.3%` based on held-out test median percentage error). |
| **Batch JSON & CSV Inference** | Supports programmatic batch requests (`POST /predict/batch`) and browser CSV uploads (`POST /predict/csv`) for up to **500 rows** (1 MB max), complete with a downloadable sample template at `/sample.csv`. |
| **Two-Tier Input Guardrails** | Enforces hard domain constraints via Pydantic (`HouseFeatures`)—such as rejecting listings with `< 100 sq ft` per bedroom—while issuing non-blocking out-of-distribution warnings when values fall outside training ranges. |
| **One-Click Interactive Presets** | Includes four pre-configured Ames home profiles (*Small starter home*, *Average family home*, *Newer comfortable home*, and *Large luxury house*) with human-readable neighborhood names in the UI. |
| **Leakage-Free Training Pipeline** | Performs an 80/20 train-test split prior to imputation, scaling, and encoding, with log-target transformation (`np.log1p` / `np.expm1`) and 5-fold cross-validated model selection in `notebooks/Trainer.ipynb`. |
| **Zero-Build Frontend & Container** | Ships a lightweight vanilla HTML/CSS/JS frontend mounted directly by FastAPI and a non-root `DockerFile` configured for port `7860` (compatible with Hugging Face Spaces). |

---

## 🧩 Architecture & Design Decisions

### 1. System Architecture

Homiq follows a **single-container, monolithic ML service** pattern. FastAPI serves both the static vanilla JS frontend and the JSON/multipart inference endpoints, while loading the trained `joblib` pipeline and `metadata.json` once during application startup via an `asynccontextmanager` lifespan hook.

```mermaid
flowchart LR
    UI["Browser UI (index.html + script.js)"] -->|GET /metadata| API["FastAPI (app/main.py)"]
    UI -->|POST /predict| API
    UI -->|POST /predict/csv| API
    Client["REST / cURL Client"] -->|POST /predict/batch| API
    API -->|Validate| Schema["Pydantic Schemas (app/schemas.py)"]
    Schema -->|DataFrame| Model["homiq_pipeline.joblib"]
    API -->|Ranges & Metrics| Meta["metadata.json"]
```

### 2. Model Selection & Evaluation

In `notebooks/Trainer.ipynb`, five candidate models were benchmarked on the **1,168-house training set** using 5-fold cross-validation (`KFold(5, shuffle=True, random_state=42)`). Every model was wrapped in a `TransformedTargetRegressor` (`np.log1p` / `np.expm1`) with median imputation, standard scaling for numeric features, and one-hot encoding (`handle_unknown="ignore"`) for `neighborhood`.

| Model | CV R² | CV MAE | CV RMSE |
| :--- | :---: | :---: | :---: |
| **Gradient Boosting Regressor** | **0.853** | **$18,791** | **$29,499** |
| Random Forest Regressor | 0.817 | $20,484 | $32,728 |
| Linear Regression | 0.610 | $20,643 | $43,863 |
| Ridge (`alpha=10`) | 0.539 | $20,847 | $46,605 |
| Baseline (`DummyRegressor` median) | -0.046 | $54,586 | $78,860 |

Hyperparameter tuning of `GradientBoostingRegressor` via `RandomizedSearchCV` (15 iterations, 5-fold CV optimizing `neg_root_mean_squared_error`) selected `n_estimators=600`, `max_depth=2`, `learning_rate=0.05`, and `subsample=1.0`.

#### Held-Out Test Set Performance (292 Houses)

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **R² Score** | `0.899` | Explains ~89.9% of variance on unseen sales |
| **MAE** | `$17,840` | Mean absolute dollar error |
| **RMSE** | `$27,897` | Root mean squared error |
| **Median % Error** | `7.3%` | Used to compute `typical_range_usd` in API responses |

<div align="center">
  <img src="assets/eval_plots.png" alt="Predicted vs Actual and Residual Plots" width="760" />
  <p><sub><i>Fig 2.0: Held-out test set predicted vs. actual sale prices and residual distribution</i></sub></p>
  <br />
  <img src="assets/feature_importance.png" alt="Feature Importance Plot" width="680" />
  <p><sub><i>Fig 2.1: Relative feature importance across the nine property attributes</i></sub></p>
</div>

---

## 🛠️ Technical Challenges & Creative Solutions

#### 1. Preventing Data Leakage & Skewed-Target Bias

- **The Problem:** House sale prices in Ames, Iowa are strongly right-skewed ($34,900 to $755,000), causing standard squared-error regression models to over-index on luxury outliers. Furthermore, computing medians or scaling statistics across the full dataset before splitting leaks test-set distribution information.
- **The Solution:** The training notebook enforces an 80/20 `train_test_split` **before** any transformation. Preprocessing (`SimpleImputer` + `StandardScaler` for numeric columns, `OneHotEncoder` for `neighborhood`) is encapsulated inside a scikit-learn `ColumnTransformer`, and the target is wrapped in `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)` so training optimizes relative log-space errors while `predict()` automatically returns USD.

#### 2. Two-Tier Input Validation: Hard Domain Rules vs. Soft Range Warnings

- **The Problem:** Rejecting every slightly unusual house (e.g., a large lot) makes an estimator frustrating to use, yet accepting physically nonsensical inputs (such as a 300 sq ft home with 5 bedrooms) produces meaningless predictions.
- **The Solution:** `app/schemas.py` enforces hard physical sanity limits via Pydantic `Field` constraints and a `@model_validator(mode="after")` (`check_area_per_bedroom`) that rejects listings with fewer than `100` sq ft per bedroom. Meanwhile, `range_warnings()` in `app/main.py` checks incoming values against training min/max bounds from `metadata.json` and attaches non-blocking caution messages to the prediction payload.

#### 3. Safe, Non-Blocking CSV Batch Inference

- **The Problem:** Accepting arbitrary CSV uploads in an async FastAPI endpoint risks memory exhaustion from oversized files, `NaN` serialization errors when passing pandas rows into Pydantic, and event-loop blocking during CPU-bound `model.predict()` calls.
- **The Solution:** `POST /predict/csv` caps uploads at `1_000_000` bytes (`413`) and `500` rows (`422`), strips column whitespace, and converts the DataFrame via `df[meta["features"]].to_json(orient="records")` so `NaN` values become JSON `null` for clean Pydantic validation. Up to 10 row-level errors are reported with exact 1-based CSV line numbers, and valid batches execute inside `run_in_threadpool(predict_many, houses)` to keep the async event loop responsive.

#### 4. Serialization Stability & Version Guardrails

- **The Problem:** Serialized `scikit-learn` pipelines (`joblib`) can fail or behave unpredictably if loaded under a different `scikit-learn` minor version than the one used during training.
- **The Solution:** `models/metadata.json` stores the training environment metadata, and the FastAPI `lifespan` handler compares `meta.get("sklearn_version")` against `sklearn.__version__` at startup, logging an explicit warning if a mismatch is detected. Dependencies in `requirements.txt` pin `scikit-learn==1.7.2` to keep training and serving environments aligned.

---

## 📁 Project Directory Structure

```text
Homiq/
├── 📁 app/
│   ├── 📄 __init__.py             # Package marker
│   ├── 📄 main.py                 # FastAPI app, lifespan model loader, and API routes
│   ├── 📄 schemas.py              # Pydantic v2 input models and domain validators
│   └── 📁 static/                 # Frontend assets served at / and /static
│       ├── 📄 index.html          # Main single-page web interface
│       ├── 📄 index_ai.html       # Alternative UI layout prototype
│       ├── 📄 script.js           # Client-side API calls, presets, and CSV upload logic
│       └── 📄 style.css           # Application stylesheet
├── 📁 assets/                     # Evaluation plots and UI screenshot for documentation
│   ├── 📄 eval_plots.png          # Predicted vs. actual and residual plots
│   ├── 📄 feature_importance.png  # Feature importance chart
│   └── 📄 screenshot.png          # Web UI preview
├── 📁 data/                       # Cached OpenML Ames Housing datasets
│   ├── 📄 ames_raw.csv            # Raw 1,460-row Ames Housing dataset
│   └── 📄 filtered_ames.csv       # Curated 9-feature + price dataset
├── 📁 models/                     # Trained model artifacts and metadata
│   ├── 📄 homiq_model.pkl         # Legacy standalone pickle bundle
│   ├── 📄 homiq_pipeline.joblib   # Production scikit-learn Pipeline artifact
│   └── 📄 metadata.json           # Feature list, neighborhoods, metrics, and CV table
├── 📁 notebooks/
│   └── 📄 Trainer.ipynb           # End-to-end EDA, CV benchmarking, tuning, and export
├── 📁 pickle_file_loader/
│   └── 📄 run_pickle.py           # Minimal standalone script demonstrating pickle inference
├── ⚙️ DockerFile                  # Non-root container definition (port 7860)
├── 📋 requirements.txt            # Pinned Python dependencies
├── ⚙️ local_runner.bat            # Windows one-click local server launcher
└── 📄 README.md                   # Project documentation
```

---

## 📡 API Reference & Usage

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the interactive web interface (`app/static/index.html`). |
| `GET` | `/docs` | Interactive Swagger / OpenAPI documentation. |
| `GET` | `/health` | Returns `{"status": "ok"}` when the model is loaded, or `"model_unavailable"`. |
| `GET` | `/metadata` | Returns valid feature names, 25 neighborhood codes, metrics, and CV results. |
| `POST` | `/predict` | Predicts the USD price and typical range for a single house. |
| `POST` | `/predict/batch` | Predicts prices for a JSON list of 1–500 houses (`BatchHouseFeatures`). |
| `POST` | `/predict/csv` | Accepts a `.csv` file (≤ 1 MB, 1–500 rows) and returns row-by-row predictions. |
| `GET` | `/sample.csv` | Downloads `homiq_sample.csv` formatted for `/predict/csv`. |

### Example Request

```bash
curl -X POST http://127.0.0.1:7860/predict \
  -H "Content-Type: application/json" \
  -d '{
    "area": 1500,
    "bedrooms": 3,
    "bathrooms": 2,
    "age": 30,
    "quality": 6,
    "basement_area": 1000,
    "garage_cars": 2,
    "lot_area": 9500,
    "neighborhood": "NAmes"
  }'
```

### Model Scope & Limitations

- **Historical & Geographic Scope:** Trained exclusively on 1,460 sales in Ames, Iowa from 2006 to 2010 (USD). Predictions should not be used for other cities or current market appraisals.
- **Feature Scope:** Evaluates 9 structural and neighborhood attributes only; it does not account for interior renovations, property condition nuances, or lot views.
- **Price Band Variance:** Held-out test median error is lowest in the mid-price band (`4.1%`) and higher at the tails (`8.1%` low, `7.0%` upper-mid, `9.2%` high).

---

## 🚀 Quickstart & Installation

### Prerequisites

- **Python** `3.14` (or compatible environment matching `requirements.txt`)
- **Docker** (optional, for containerized execution)

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Homiq.git
cd Homiq
```

### 2. Create a Virtual Environment & Install Dependencies

**Windows (PowerShell / CMD):**

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Run Locally

Start the FastAPI server from the repository root (the directory containing `app/`):

```bash
uvicorn app.main:app --reload --port 7860
```

> **Windows Shortcut:** Double-click `local_runner.bat` to activate `.venv`, open the browser automatically, and start `uvicorn` on port `7860`.

### 4. Run with Docker

Build and run the container using the included `DockerFile`:

```bash
docker build -f DockerFile -t homiq:latest .
docker run -p 7860:7860 homiq:latest
```

### 5. Access the Application

- **Web Interface:** `http://127.0.0.1:7860`
- **Interactive API Docs:** `http://127.0.0.1:7860/docs`

### 6. Retrain the Model (Optional)

Open and execute all cells in `notebooks/Trainer.ipynb`. The notebook fetches the Ames Housing dataset (`OpenML ID 42165`), runs 5-fold cross-validation and `RandomizedSearchCV`, regenerates plots in `assets/`, and writes `models/homiq_pipeline.joblib` and `models/metadata.json`.

---