import json
import os
import time
import base64
import urllib.request
import urllib.error

REQUIRED_FIELDS = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude"
]

def response(status, data, start):
    latency = round((time.perf_counter() - start) * 1000, 2)
    data["lambda_latency_ms"] = latency
    print(json.dumps({
        "status": status,
        "latency_ms": latency
    }))
    return {
        "statusCode": status,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(data)
    }

def lambda_handler(event, context):
    start = time.perf_counter()

    try:
        body = event.get("body", event)

        if event.get("isBase64Encoded"):
            body = base64.b64decode(body).decode()

        data = json.loads(body) if isinstance(body, str) else body

        if not isinstance(data, dict):
            return response(400, {"error": "Expected JSON object"}, start)

        missing = [f for f in REQUIRED_FIELDS if f not in data]

        if missing:
            return response(400, {
                "error": "Missing required fields",
                "missing_fields": missing
            }, start)

        url = os.environ["EC2_API_URL"].rstrip("/") + "/predict"

        req = urllib.request.Request(
            url,
            data=json.dumps(data).encode(),
            headers={"Content-Type": "application/json"},
            method="POST"
        )

        with urllib.request.urlopen(req, timeout=25) as res:
            result = json.loads(res.read().decode())
            result["proxy"] = "aws-lambda"
            return response(res.status, result, start)

    except (ValueError, TypeError):
        return response(400, {"error": "Invalid JSON"}, start)

    except urllib.error.HTTPError as e:
        return response(e.code, {
            "error": "EC2 API rejected request"
        }, start)

    except Exception as e:
        print(str(e))
        return response(502, {
            "error": "Upstream API unavailable"
        }, start)
