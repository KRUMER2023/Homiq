import io
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from app.schemas import BatchHouseFeatures, HouseFeatures

log = logging.getLogger("homiq")
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "homiq_pipeline.joblib"
META_PATH = BASE_DIR / "models" / "metadata.json"
STATIC_DIR = Path(__file__).resolve().parent / "static"

MAX_CSV_BYTES = 1_000_000
MAX_CSV_ROWS = 500

# Loaded once at startup, shared by all routes
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        state["model"] = joblib.load(MODEL_PATH)
        state["meta"] = json.loads(META_PATH.read_text())
        log.info("Model and metadata loaded.")

        trained_with = state["meta"].get("sklearn_version")
        if trained_with and trained_with != sklearn.__version__:
            log.warning(
                "scikit-learn mismatch: trained on %s, running %s. Pin the version in requirements.txt.",
                trained_with, sklearn.__version__,
            )
    except FileNotFoundError as e:
        log.error("Model file missing: %s", e)
    except Exception as e:
        log.error("Failed to load model: %s", e)

    yield
    state.clear()


app = FastAPI(
    title="Homiq: House Price Prediction API",
    description="Predicts house prices (USD) from the Ames, Iowa housing data.",
    lifespan=lifespan,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# ---------- helpers ----------

def require_model():
    if "model" not in state or "meta" not in state:
        raise HTTPException(status_code=503, detail="Model is currently unavailable.")
    return state["model"], state["meta"]


def range_warnings(h: HouseFeatures, meta: dict) -> list[str]:
    """Flag inputs outside the range the model was trained on (predictions less reliable)."""
    out = []
    for col, (lo, hi) in meta.get("ranges", {}).items():
        val = getattr(h, col, None)
        if val is not None and not (lo <= val <= hi):
            out.append(f"{col}={val} is outside the training range ({lo:g} to {hi:g}); treat this estimate with caution.")
    return out


def predict_many(houses: list[HouseFeatures]) -> list[dict]:
    model, meta = require_model()

    valid = set(meta["neighborhoods"])
    unknown = sorted({h.neighborhood for h in houses} - valid)
    if unknown:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown neighborhood(s): {unknown}. See GET /metadata for valid codes.",
        )

    try:
        df = pd.DataFrame([h.model_dump() for h in houses], columns=meta["features"])
        preds = model.predict(df)
    except Exception as e:
        log.exception("Inference failed")
        raise HTTPException(status_code=500, detail=f"Inference error: {e}")

    # Typical error from the held-out test set, shown as an approximate range
    pct = meta["metrics"]["median_pct_error"] / 100

    results = []
    for h, p in zip(houses, preds):
        price = float(p)
        results.append({
            "features": h.model_dump(),
            "predicted_price_usd": round(price),
            "typical_range_usd": [round(price * (1 - pct)), round(price * (1 + pct))],
            "warnings": range_warnings(h, meta),
        })
    return results


# ---------- routes ----------

@app.get("/", include_in_schema=False)
def home():
    index = STATIC_DIR / "index.html"
    if index.exists():
        return FileResponse(index)
    return {"message": "Homiq is running. Try the API at /docs."}


@app.get("/health")
def health():
    return {"status": "ok" if "model" in state else "model_unavailable"}


@app.get("/metadata")
def metadata():
    """Everything the UI needs: dropdown values, ranges, example house, model metrics."""
    _, meta = require_model()
    return {
        "features": meta["features"],
        "neighborhoods": meta["neighborhoods"],
        "ranges": meta.get("ranges", {}),
        "example": meta.get("example"),
        "metrics": meta["metrics"],
        "cv_table": meta.get("cv_table", []),
    }


# Plain `def` routes run in FastAPI's threadpool, so CPU-bound predict() won't block other requests.
@app.post("/predict")
def predict_price(house: HouseFeatures):
    return predict_many([house])[0]


@app.post("/predict/batch")
def batch_predict_price(batch: BatchHouseFeatures):
    results = predict_many(batch.houses)
    return {"count": len(results), "results": results}


@app.post("/predict/csv")
async def csv_predict_price(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a .csv file.")

    _, meta = require_model()
    raw = await file.read()
    if len(raw) > MAX_CSV_BYTES:
        raise HTTPException(status_code=413, detail="CSV too large (max 1 MB).")

    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read the file as a CSV.")

    df.columns = df.columns.str.strip()
    missing = [c for c in meta["features"] if c not in df.columns]
    if missing:
        raise HTTPException(status_code=422, detail=f"CSV is missing column(s): {missing}")
    if df.empty or len(df) > MAX_CSV_ROWS:
        raise HTTPException(status_code=422, detail=f"CSV must have between 1 and {MAX_CSV_ROWS} rows.")

    # to_json gives plain Python types (NaN becomes null), which Pydantic validates cleanly
    records = json.loads(df[meta["features"]].to_json(orient="records"))

    houses, errors = [], []
    for i, rec in enumerate(records):
        try:
            houses.append(HouseFeatures(**rec))
        except ValidationError as e:
            msg = "; ".join(
                f"{'.'.join(map(str, err['loc'])) or 'row'}: {err['msg']}" for err in e.errors()
            )
            errors.append({"row": i + 2, "error": msg})  # +2 = header line + 1-based
            if len(errors) >= 10:
                break
    if errors:
        raise HTTPException(
            status_code=422,
            detail={"message": "Some rows are invalid (showing up to 10).", "errors": errors},
        )

    results = await run_in_threadpool(predict_many, houses)
    return {"count": len(results), "results": results}


@app.get("/sample.csv", include_in_schema=False)
def sample_csv():
    """A ready-to-upload example so visitors can try batch mode instantly."""
    csv = (
        "area,bedrooms,bathrooms,age,quality,basement_area,garage_cars,lot_area,neighborhood\n"
        "1710,3,2,15,7,856,2,8450,CollgCr\n"
        "1262,3,2,30,6,1262,2,9600,NAmes\n"
        "2198,4,2,5,8,920,3,11250,NridgHt\n"
    )
    return Response(
        csv, media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=homiq_sample.csv"},
    )