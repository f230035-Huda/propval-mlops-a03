import requests

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--base-url", default="http://127.0.0.1:8000")
args = parser.parse_args()
BASE_URL = args.base_url.rstrip("/")

sample_record = {
    "MedInc": 8.3252,
    "HouseAge": 41,
    "AveRooms": 6.984,
    "AveBedrms": 1.024,
    "Population": 322,
    "AveOccup": 2.555,
    "Latitude": 37.88,
    "Longitude": -122.23
}


def test_health():
    response = requests.get(f"{BASE_URL}/health")
    print("Health:", response.status_code, response.json())


def test_predict():
    response = requests.post(
        f"{BASE_URL}/predict",
        json=sample_record
    )
    print("Predict:", response.status_code, response.json())


def test_batch_predict():
    response = requests.post(
        f"{BASE_URL}/predict/batch",
        json={"records": [sample_record, sample_record]}
    )
    print("Batch:", response.status_code, response.json())


def test_model_info():
    response = requests.get(f"{BASE_URL}/model/info")
    print("Model Info:", response.status_code, response.json())


def test_stats():
    response = requests.get(f"{BASE_URL}/stats")
    print("Stats:", response.status_code, response.json())


def test_model_reload():
    response = requests.post(f"{BASE_URL}/model/reload")
    print("Reload:", response.status_code, response.json())


if __name__ == "__main__":
    test_health()
    test_predict()
    test_batch_predict()
    test_model_info()
    test_stats()
    test_model_reload()
