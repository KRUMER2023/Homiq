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

# Homiq: House Price Predictor

Homiq predicts the sale price of a house from nine simple details. It is an end-to-end machine learning project: data, model training, evaluation, a FastAPI service, and a web page you can use in the browser.

<!-- **Live demo:** https://huggingface.co/spaces/YOUR_USERNAME/homiq -->
<!-- (The free server sleeps when nobody uses it, so the first load can take about 30-60 seconds.) -->

<img src="assets/screenshot.png" alt="Homiq screenshot" width="400" height="300"/>

## What it does

- Predicts the price of **one house** from a form, with a likely price range.
- Predicts prices for **many houses** by uploading a CSV (up to 500 rows).
- Includes four ready-made example houses to try with one click.
- Warns you when an input is outside the range the model was trained on.
- Exposes a documented REST API at `/docs`.

## The data

[Ames Housing](https://www.openml.org/d/42165): 1,460 real house sales in Ames, Iowa, from 2006 to 2010 (the dataset behind the Kaggle "House Prices" competition). The notebook downloads it with scikit-learn, so no manual download is needed.

The model uses nine inputs:

| Input | Meaning |
|---|---|
| `area` | Above-ground living area (sq ft) |
| `bedrooms` | Bedrooms above ground |
| `bathrooms` | Full bathrooms |
| `age` | Years between the year built and the year sold |
| `quality` | Overall quality, 1 (poor) to 10 (excellent) |
| `basement_area` | Total basement area (sq ft) |
| `garage_cars` | Garage size in cars |
| `lot_area` | Lot size (sq ft) |
| `neighborhood` | Neighborhood code (25 in the data) |

## The model

A scikit-learn `Pipeline` saved as one file, so the web app only calls `predict()`:

1. Numeric columns: fill missing values with the median, then scale.
2. `neighborhood`: one-hot encoding.
3. Gradient Boosting Regressor, trained on the **log of the price** (so errors are relative) and converted back to dollars.
4. Tuned with `RandomizedSearchCV` (15 tries, 5-fold CV). Best settings: 600 trees, depth 2, learning rate 0.05.

The data was split 80/20 **before** any preprocessing (1,168 training houses, 292 test houses) to avoid data leakage. The test set was used once, at the end.

## Results

### Final test set (292 houses the model never saw)

| Metric | Value |
|---|---|
| R² | 0.899 |
| MAE (average miss) | $17,840 |
| RMSE | $27,897 |
| Median error | 7.3% |

### Models compared (5-fold cross-validation on the training set)

| Model | R² | MAE | RMSE |
|---|---|---|---|
| **Gradient Boosting** | **0.853** | **$18,791** | **$29,499** |
| Random Forest | 0.817 | $20,484 | $32,728 |
| Linear Regression | 0.610 | $20,643 | $43,863 |
| Ridge | 0.539 | $20,847 | $46,605 |
| Baseline (always guess the median) | -0.046 | $54,586 | $78,860 |

Gradient Boosting cut the error by about 33% compared with Linear Regression. The linear models struggle with a few very large or unusual houses in the data.

### Where the model is weaker

Median error by price band (test set):

| Price band | Median error |
|---|---|
| Low | 8.1% |
| Mid | 4.1% |
| Upper-mid | 7.0% |
| High | 9.2% |

![Predicted vs actual, and residuals](assets/eval_plots.png)

![Which inputs matter most](assets/feature_importance.png)

## Limitations

- Trained only on Ames, Iowa sales from 2006 to 2010, in US dollars. Do not use it for other cities or today's market.
- Less accurate for unusually cheap and unusually expensive houses.
- It sees nine details only. It does not know about condition, renovations, or the view.
- This is a learning project, not a real appraisal.

## API

| Method | Path | What it does |
|---|---|---|
| GET | `/` | The web page |
| GET | `/docs` | Interactive API documentation |
| GET | `/health` | Is the model loaded? |
| GET | `/metadata` | Neighborhoods, input ranges, model metrics |
| POST | `/predict` | Predict one house |
| POST | `/predict/batch` | Predict a list of houses (JSON) |
| POST | `/predict/csv` | Predict houses from an uploaded CSV |
| GET | `/sample.csv` | A sample CSV to try |

Example:

```bash
curl -X POST http://127.0.0.1:7860/predict \
  -H "Content-Type: application/json" \
  -d '{"area":1500,"bedrooms":3,"bathrooms":2,"age":30,"quality":6,"basement_area":1000,"garage_cars":2,"lot_area":9500,"neighborhood":"NAmes"}'
```

Inputs are validated with Pydantic (for example, a house with less than 100 sq ft per bedroom is rejected), and unknown neighborhoods return a clear error.

## Run it on your computer

```bash
git clone https://github.com/YOUR_USERNAME/homiq.git
cd homiq
python -m venv .venv
.venv\Scripts\activate          # Windows (on Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
uvicorn app.main:app --reload --port 7860
```

Then open http://127.0.0.1:7860. On Windows you can also double-click `local_runner.bat`.

Always run `uvicorn` from the project root (the folder that contains `app/`).

## Retrain the model

Open `notebooks/Trainer.ipynb` and run all cells. It downloads the data, compares models, tunes the best one, prints the test results, saves the plots to `assets/`, and writes the model to `models/`.

Use the same scikit-learn version for training and serving. A model saved with one version may not load in another.

## Project structure

```
homiq/
├── app/
│   ├── main.py            # FastAPI routes and model loading
│   ├── schemas.py         # Input validation
│   └── static/            # Web page: index.html, style.css, script.js
├── models/
│   ├── homiq_pipeline.joblib
│   └── metadata.json      # Neighborhoods, ranges, metrics
├── notebooks/Trainer.ipynb
├── data/
│   ├── ames_raw.csv       # The Ames Houses Dataset
│   └── filtered_ames.csv      # The Filtered data set from original Dataset
├── assets/                # Plots and screenshot used in this README
├── Dockerfile             # For Hugging Face Spaces
├── requirements.txt
└── run.bat                # Run locally on Windows
```

## Built with

Python, pandas, scikit-learn, FastAPI, Pydantic, Uvicorn, plain HTML/CSS/JavaScript, and Docker on Hugging Face Spaces.
