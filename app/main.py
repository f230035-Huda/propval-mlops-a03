
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import boto3
from botocore.exceptions import BotoCoreError, ClientError

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from app.schemas import (
    HouseFeatures,
    BatchPredictionRequest,
    PredictionResponse,
    BatchPredictionResponse,
    HealthResponse,
    ModelInfoResponse,
)

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "artifacts/champion/model.joblib"
METRICS_PATH = ROOT / "artifacts/champion/metrics.json"
STATS_DIR = ROOT / "artifacts/scoring"
AUDIT_PATH = ROOT / "artifacts/audit/predictions.jsonl"

INFERENCE_MODE = os.getenv("INFERENCE_MODE", "local").lower()
AWS_REGION = os.getenv("AWS_REGION", "ap-southeast-2")
SAGEMAKER_ENDPOINT_NAME = os.getenv("SAGEMAKER_ENDPOINT_NAME", "")

model = None
model_metrics = None


def load_champion():
    global model, model_metrics

    if not MODEL_PATH.exists():
        raise FileNotFoundError("Champion model not found")

    if not METRICS_PATH.exists():
        raise FileNotFoundError("Champion metrics not found")

    model = joblib.load(MODEL_PATH)

    with open(METRICS_PATH) as file:
        model_metrics = json.load(file)


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_champion()
    yield


app = FastAPI(
    title="PropVal Analytics API",
    description="California Housing price prediction service",
    version="1.0.0",
    lifespan=lifespan,
)


def features_to_dataframe(records):
    return pd.DataFrame(
        [record.model_dump() for record in records]
    )


def run_inference(records):
    if INFERENCE_MODE == "local":
        return model.predict(features_to_dataframe(records))

    if INFERENCE_MODE != "sagemaker":
        raise HTTPException(500, "Invalid inference mode")

    if not SAGEMAKER_ENDPOINT_NAME:
        raise HTTPException(503, "SageMaker endpoint not configured")

    try:
        client = boto3.client(
            "sagemaker-runtime",
            region_name=AWS_REGION
        )

        predictions = []

        for record in records:
            response = client.invoke_endpoint(
                EndpointName=SAGEMAKER_ENDPOINT_NAME,
                ContentType="application/json",
                Body=json.dumps(record.model_dump())
            )

            result = json.loads(response["Body"].read())
            predictions.append(float(result["prediction"]))

        return predictions

    except (BotoCoreError, ClientError, ValueError, KeyError) as error:
        print(f"SageMaker inference error: {error}")
        raise HTTPException(
            status_code=502,
            detail="SageMaker inference failed"
        )


def write_audit(records, predictions, endpoint):
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)

    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "endpoint": endpoint,
        "inference_source": INFERENCE_MODE,
        "record_count": len(records),
        "model_version": model_metrics["model_version"],
        "predictions": [float(value) for value in predictions],
    }

    with open(AUDIT_PATH, "a") as file:
        file.write(json.dumps(entry) + "\n")


def ensure_model():
    if model is None or model_metrics is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded"
        )


@app.get("/health", response_model=HealthResponse)
def health():
    return {
        "status": "healthy" if model is not None else "unavailable",
        "model_loaded": model is not None,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(features: HouseFeatures):
    ensure_model()

    records = [features]
    prediction = run_inference(records)[0]

    write_audit(records, [prediction], "/predict")

    return {
        "prediction": float(prediction),
        "inference_source": INFERENCE_MODE,
        "model_version": model_metrics["model_version"],
    }


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(request: BatchPredictionRequest):
    ensure_model()

    records = request.records
    predictions = run_inference(records)

    write_audit(records, predictions, "/predict/batch")

    return {
        "predictions": [
            {
                "prediction": float(value),
                "inference_source": INFERENCE_MODE,
                "model_version": model_metrics["model_version"],
            }
            for value in predictions
        ],
        "record_count": len(predictions),
        "model_version": model_metrics["model_version"],
    }


@app.get("/model/info", response_model=ModelInfoResponse)
def model_info():
    ensure_model()

    return {
        "model_version": model_metrics["model_version"],
        "model_family": model_metrics["model_family"],
        "rmse": model_metrics["rmse"],
        "mae": model_metrics["mae"],
        "r2": model_metrics["r2"],
        "trained_at": model_metrics["trained_at"],
    }


@app.get("/stats")
def get_stats():
    files = sorted(STATS_DIR.glob("batch_stats_*.json"))

    if not files:
        raise HTTPException(
            status_code=404,
            detail="No batch statistics available"
        )

    with open(files[-1]) as file:
        return json.load(file)


@app.post("/model/reload")
def reload_model():
    try:
        load_champion()
        return {
            "message": "Champion model reloaded successfully",
            "model_version": model_metrics["model_version"],
        }
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
