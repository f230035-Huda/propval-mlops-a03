
from datetime import datetime, timezone
from pathlib import Path
import json

import joblib
import pandas as pd

from airflow.sdk import dag, task

ROOT = Path(__file__).resolve().parents[1]


@dag(
    dag_id="batch_scoring_pipeline",
    schedule="0 */6 * * *",
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    catchup=False,
    tags=["propval", "batch-scoring", "mlops"],
)
def batch_scoring_pipeline():

    @task(retries=2)
    def preflight():
        model_path = ROOT / "artifacts/champion/model.joblib"
        metrics_path = ROOT / "artifacts/champion/metrics.json"
        input_path = ROOT / "data/incoming_scoring.csv"

        for path in [model_path, metrics_path, input_path]:
            if not path.exists():
                raise FileNotFoundError(
                    f"Required file missing: {path}"
                )

        df = pd.read_csv(input_path)

        if df.empty:
            raise ValueError("Incoming scoring dataset is empty")

        expected = [
            "MedInc", "HouseAge", "AveRooms", "AveBedrms",
            "Population", "AveOccup", "Latitude", "Longitude",
        ]

        if list(df.columns) != expected:
            raise ValueError("Incoming feature schema is invalid")

        with open(metrics_path) as f:
            metrics = json.load(f)

        return {
            "rows": len(df),
            "model_version": metrics["model_version"],
        }

    @task(retries=2)
    def generate_predictions(check):
        model_path = ROOT / "artifacts/champion/model.joblib"
        input_path = ROOT / "data/incoming_scoring.csv"

        model = joblib.load(model_path)
        df = pd.read_csv(input_path)

        predictions = model.predict(df)

        result = df.copy()
        result["PredictedMedHouseVal"] = predictions
        result["ModelVersion"] = check["model_version"]
        result["GeneratedAt"] = datetime.now(
            timezone.utc
        ).isoformat()

        return result.to_json(orient="records")

    @task(retries=2)
    def save_predictions(records):
        output_dir = ROOT / "artifacts/scoring"
        output_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now(
            timezone.utc
        ).strftime("%Y%m%d_%H%M%S")

        df = pd.read_json(records)

        output_file = (
            output_dir / f"predictions_{timestamp}.csv"
        )

        df.to_csv(output_file, index=False)

        print(f"Saved {len(df)} predictions to {output_file}")

        return str(output_file)

    @task(retries=2)
    def save_batch_stats(records):
        df = pd.read_json(records)
        predictions = df["PredictedMedHouseVal"]

        with open(ROOT / "artifacts/champion/metrics.json") as f:
            metrics = json.load(f)

        stats = {
            "record_count": int(len(df)),
            "mean_prediction": float(predictions.mean()),
            "min_prediction": float(predictions.min()),
            "max_prediction": float(predictions.max()),
            "extreme_prediction_count": int(
                ((predictions < 0.5) | (predictions > 5)).sum()
            ),
            "model_version": metrics["model_version"],
            "generated_at": datetime.now(
                timezone.utc
            ).isoformat(),
        }

        stats_dir = ROOT / "artifacts/scoring"
        stats_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now(
            timezone.utc
        ).strftime("%Y%m%d_%H%M%S")

        stats_file = (
            stats_dir / f"batch_stats_{timestamp}.json"
        )

        with open(stats_file, "w") as f:
            json.dump(stats, f, indent=2)

        print(f"Batch statistics saved to {stats_file}")

        return str(stats_file)

    check = preflight()
    records = generate_predictions(check)

    # Fan-out: both tasks run independently in parallel.
    save_predictions(records)
    save_batch_stats(records)


batch_scoring_pipeline()

