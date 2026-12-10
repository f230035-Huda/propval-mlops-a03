
from datetime import datetime, timezone
from pathlib import Path
import json
import shutil
import sys

import pandas as pd

from airflow.sdk import dag, task, TriggerRule


ROOT = Path(__file__).resolve().parents[1]


def setup_imports():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))


@dag(
    dag_id="retrain_and_promote_pipeline",
    schedule="0 0 * * *",
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    catchup=False,
    tags=["propval", "retraining", "mlops"],
)
def retrain_and_promote_pipeline():

    @task
    def merge_and_validate():
        setup_imports()
        from include.ml.preprocess import validate_dataframe

        baseline = pd.read_csv(ROOT / "data/baseline_train.csv")
        new_batch = pd.read_csv(ROOT / "data/new_batch.csv")

        merged = pd.concat(
            [baseline, new_batch],
            ignore_index=True
        )

        validate_dataframe(merged, require_target=True)

        output = ROOT / "data/merged_train.csv"
        merged.to_csv(output, index=False)

        print(f"Merged training rows: {len(merged)}")
        return str(output)

    @task
    def train_random_forest(data_path):
        setup_imports()
        from include.ml.train import train_model

        output = ROOT / "artifacts/candidates/random_forest/model.joblib"

        train_model(
            data_path=data_path,
            output_path=output,
            model_name="random_forest",
            random_state=42,
        )

        return str(output)

    @task
    def train_hist_gb(data_path):
        setup_imports()
        from include.ml.train import train_model

        output = ROOT / "artifacts/candidates/hist_gb/model.joblib"

        train_model(
            data_path=data_path,
            output_path=output,
            model_name="hist_gb",
            random_state=42,
        )

        return str(output)

    @task
    def evaluate_random_forest(model_path):
        setup_imports()
        from include.ml.evaluate import evaluate_model

        metrics_path = ROOT / "artifacts/candidates/random_forest/metrics.json"

        return evaluate_model(
            model_path=model_path,
            eval_path=ROOT / "data/eval_holdout.csv",
            metrics_path=metrics_path,
            model_version="candidate",
            model_family="RandomForestRegressor",
        )

    @task
    def evaluate_hist_gb(model_path):
        setup_imports()
        from include.ml.evaluate import evaluate_model

        metrics_path = ROOT / "artifacts/candidates/hist_gb/metrics.json"

        return evaluate_model(
            model_path=model_path,
            eval_path=ROOT / "data/eval_holdout.csv",
            metrics_path=metrics_path,
            model_version="candidate",
            model_family="HistGradientBoostingRegressor",
        )

    @task.branch
    def choose_promotion(rf_metrics, hist_metrics):
        champion_file = ROOT / "artifacts/champion/metrics.json"

        with open(champion_file) as f:
            champion = json.load(f)

        candidates = [
            ("random_forest", rf_metrics),
            ("hist_gb", hist_metrics),
        ]

        best_name, best = max(
            candidates,
            key=lambda item: item[1]["r2"]
        )

        improvement = best["r2"] - champion["r2"]

        print(f"Champion R2: {champion['r2']}")
        print(f"Best candidate: {best_name}")
        print(f"Candidate R2: {best['r2']}")
        print(f"Improvement: {improvement}")

        if best["r2"] >= 0.78 and improvement >= 0.005:
            return "promote_model"

        return "keep_champion"

    @task
    def promote_model(rf_metrics, hist_metrics, rf_path, hist_path):
        candidates = [
            ("random_forest", rf_metrics, rf_path),
            ("hist_gb", hist_metrics, hist_path),
        ]

        name, metrics, model_path = max(
            candidates,
            key=lambda item: item[1]["r2"]
        )

        champion_dir = ROOT / "artifacts/champion"
        archive_root = ROOT / "artifacts/archive"

        with open(champion_dir / "metrics.json") as f:
            old_metrics = json.load(f)

        old_version = old_metrics["model_version"]
        major, minor, patch = map(int, old_version.split("."))
        new_version = f"{major}.{minor + 1}.0"

        archive_dir = archive_root / old_version
        if archive_dir.exists():
            archive_dir = archive_root / (
                old_version + "_" +
                datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
            )

        archive_dir.mkdir(parents=True, exist_ok=True)

        shutil.copy2(
            champion_dir / "model.joblib",
            archive_dir / "model.joblib"
        )
        shutil.copy2(
            champion_dir / "metrics.json",
            archive_dir / "metrics.json"
        )

        shutil.copy2(model_path, champion_dir / "model.joblib")

        metrics["model_version"] = new_version

        with open(champion_dir / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)

        print(f"Promoted {name} as Champion v{new_version}")
        return f"Promoted {name}, version {new_version}"

    @task
    def keep_champion():
        print("Promotion conditions not met. Champion unchanged.")
        return "Existing champion retained."

    @task(trigger_rule=TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS)
    def finalize(promoted, kept):
        result = promoted or kept
        print(f"Pipeline completed: {result}")
        return result

    merged = merge_and_validate()

    rf_model = train_random_forest(merged)
    hist_model = train_hist_gb(merged)

    rf_eval = evaluate_random_forest(rf_model)
    hist_eval = evaluate_hist_gb(hist_model)

    decision = choose_promotion(rf_eval, hist_eval)

    promotion = promote_model(
        rf_eval, hist_eval, rf_model, hist_model
    )
    retention = keep_champion()

    decision >> [promotion, retention]

    finalize(promotion, retention)


retrain_and_promote_pipeline()
