import os
import json
import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor

FEATURE_COLUMNS = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]

TARGET_COLUMN = "MedHouseVal"


def train(args):
    data_path = Path(args.train) / "merged_train.csv"
    df = pd.read_csv(data_path)

    required = FEATURE_COLUMNS + [TARGET_COLUMN]

    if df.empty or not set(required).issubset(df.columns):
        raise ValueError("Invalid training dataset")

    if df[required].isnull().any().any():
        raise ValueError("Missing values in training dataset")

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    preprocessor = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", HistGradientBoostingRegressor(
            max_iter=150,
            learning_rate=0.08,
            max_depth=8,
            random_state=42,
        )),
    ])

    pipeline.fit(X, y)

    os.makedirs(args.model_dir, exist_ok=True)

    model_path = os.path.join(
        args.model_dir, "model.joblib"
    )

    joblib.dump(pipeline, model_path)

    print(f"Training rows: {len(X)}")
    print(f"Model saved: {model_path}")
    print("Training completed successfully")


def model_fn(model_dir):
    return joblib.load(
        os.path.join(model_dir, "model.joblib")
    )


def input_fn(request_body, content_type):
    if content_type.split(";")[0].strip() != "application/json":
        raise ValueError("Only application/json is supported")

    payload = json.loads(request_body)

    if isinstance(payload, dict):
        records = [payload]
    elif isinstance(payload, list) and payload:
        records = payload
    else:
        raise ValueError("Invalid JSON payload")

    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Each record must be an object")

        missing = [
            col for col in FEATURE_COLUMNS
            if col not in record
        ]

        if missing:
            raise ValueError(f"Missing features: {missing}")

    return pd.DataFrame(records)[FEATURE_COLUMNS].astype(float)


def predict_fn(input_data, model):
    predictions = model.predict(input_data)
    return predictions.tolist()


def output_fn(prediction, accept):
    if accept not in ("application/json", "*/*", None):
        raise ValueError("Unsupported response format")

    result = {
        "predictions": prediction,
        "inference_source": "sagemaker"
    }

    if len(prediction) == 1:
        result["prediction"] = prediction[0]

    return json.dumps(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train",
        default=os.environ.get(
            "SM_CHANNEL_TRAIN", "data"
        )
    )

    parser.add_argument(
        "--model-dir",
        default=os.environ.get(
            "SM_MODEL_DIR", "artifacts/sagemaker"
        )
    )

    args = parser.parse_args()
    train(args)
