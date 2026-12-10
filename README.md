# PropVal Analytics — End-to-End MLOps Pipeline

**Student:** Noor ul Huda  
**Roll Number:** 23F-0035  
**University:** FAST-NUCES, Faisalabad  
**Course:** MLOps — Assignment 03

## 1. Project Overview

An end-to-end machine learning system for California housing
price prediction using automated retraining, batch scoring,
REST API serving, containerization and AWS deployment.

## 2. System Architecture

```mermaid
flowchart TD
    A[California Housing Dataset] --> B[Data Validation]
    B --> C[Airflow Retraining DAG]
    C --> D[Random Forest]
    C --> E[HistGradientBoosting]
    D --> F[Model Evaluation]
    E --> F
    F --> G[Champion Model Registry]
    G --> H[Batch Scoring DAG]
    G --> I[FastAPI]
    J[Streamlit Frontend] --> I
    K[Client Application] --> I
    L[AWS Lambda] --> M[EC2 FastAPI Container]
    M --> N[SageMaker Serverless Endpoint]
    L --> O[CloudWatch Logs]
    P[SageMaker Notebook Training] --> Q[S3 Model Artifact]
    Q --> N
```

## 3. Repository Structure

```text
propval-mlops-a03/
├── app/
│   ├── main.py
│   └── schemas.py
├── aws/
│   ├── sagemaker_train.py
│   └── lambda_function.py
├── client/
│   └── test_client.py
├── dags/
│   ├── retrain_and_promote_pipeline.py
│   └── batch_scoring_pipeline.py
├── frontend/
│   └── app.py
├── include/ml/
│   ├── load_data.py
│   ├── preprocess.py
│   ├── train.py
│   └── evaluate.py
├── data/                 # Generated locally
├── artifacts/            # Generated locally
├── Dockerfile
├── Dockerfile.api
├── requirements.txt
├── requirements-api.txt
└── README.md
```

## 4. Prerequisites and Local Setup

- Python 3.12
- Docker and Docker Compose
- Astronomer CLI
- Git
- AWS CLI and AWS account for cloud deployment

```bash
git clone https://github.com/f230035-Huda/propval-mlops-a03.git
cd propval-mlops-a03

python3.12 -m venv .venv312
source .venv312/bin/activate

python -m pip install --upgrade pip
pip install -r requirements-api.txt
pip install streamlit requests

mkdir -p data artifacts/{champion,candidates,archive,scoring,audit}
```

## 5. Dataset Preparation

The project uses the California Housing dataset containing
20,640 observations and eight numerical input features.

Target variable: MedHouseVal.

| Dataset | Records | Percentage |
|---|---:|---:|
| Baseline training | 12384 | 60% |
| New training batch | 4128 | 20% |
| Evaluation holdout | 2064 | 10% |
| Incoming scoring | 2064 | 10% |

The merged training dataset contains 16,512 observations.
The incoming scoring dataset excludes the target variable.

Data loading, preprocessing, training and evaluation
utilities are provided under include/ml/.

Inspect the starter utility command-line interfaces:

```bash
python -m include.ml.load_data --help
python -m include.ml.train --help
python -m include.ml.evaluate --help
```

Generate the dataset partitions and initial champion before
triggering the Airflow pipelines. Raw datasets and trained
model binaries are intentionally excluded from Git.

## 6. Milestone 1 — Airflow Orchestration

Verify the Docker and Astro installations:

```bash
docker --version
docker compose version
astro version
```

Start Airflow:

```bash
astro config set webserver.port 8089
astro dev start
astro dev ps
```

Open:

http://localhost:8089

### Retraining and Promotion DAG

DAG: retrain_and_promote_pipeline

- Validate and merge training data.
- Train Random Forest and HistGradientBoosting candidates.
- Evaluate candidates against the fixed holdout dataset.
- Compare candidate performance with the current champion.
- Apply the R2 threshold and improvement requirement.
- Archive the previous champion and promote the winner.
- Preserve model version and evaluation metadata.

The retraining pipeline is scheduled daily.

### Batch Scoring DAG

DAG: batch_scoring_pipeline

- Load incoming scoring records.
- Load the current champion model.
- Generate housing price predictions.
- Export timestamped prediction CSV files.
- Generate batch statistics JSON files.

The batch scoring pipeline is scheduled every six hours.

Trigger both DAGs manually from the Airflow UI for testing.

```bash
ls -lh artifacts/champion/
ls -lh artifacts/scoring/
astro dev logs
```

Stop Airflow when no longer required:

```bash
astro dev stop
```

### Observed Model Results

| Model | RMSE | MAE | R2 |
|---|---:|---:|---:|
| Baseline Ridge | 0.7222 | 0.5281 | 0.6165 |
| Promoted HistGradientBoosting | 0.4608 | 0.3090 | 0.8439 |

Promoted local model version: 1.2.0.

## 7. Milestone 2 — FastAPI Model Serving

Ensure that artifacts/champion/model.joblib and its
metrics.json exist before starting the API.

```bash
source .venv312/bin/activate

INFERENCE_MODE=local python -m uvicorn app.main:app \
  --host 0.0.0.0 --port 8000
```

Swagger documentation:

http://localhost:8000/docs

### API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | /health | Service health |
| POST | /predict | Single prediction |
| POST | /predict/batch | Batch predictions |
| GET | /model/info | Model metadata |
| GET | /stats | Batch scoring statistics |
| POST | /model/reload | Reload champion model |

The API uses Pydantic validation and JSONL audit logging.

### Sample Prediction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"MedInc":8.3252,"HouseAge":41,"AveRooms":6.9841,"AveBedrms":1.0238,"Population":322,"AveOccup":2.5556,"Latitude":37.88,"Longitude":-122.23}'
```

### Streamlit Frontend

Open a separate terminal:

```bash
source .venv312/bin/activate
streamlit run frontend/app.py --server.port 8501
```

Open http://localhost:8501.

The frontend communicates with FastAPI over HTTP and
supports prediction, model information, batch statistics
and model reload operations.

### Client Testing

```bash
python client/test_client.py \
  --base-url http://127.0.0.1:8000
```

### Docker Deployment

The root Dockerfile is reserved for Astro Airflow.
Dockerfile.api is used for the FastAPI application.

Generate champion and scoring artifacts before building.

```bash
docker build -f Dockerfile.api -t propval-api:2.0 .

docker run -d --name propval-api \
  -p 8000:8000 \
  -e INFERENCE_MODE=local \
  propval-api:2.0

docker ps
curl http://localhost:8000/health
docker logs propval-api
```

The API container uses Python 3.12 and a non-root user.

## 8. Milestone 3 — AWS Deployment

Deployment region: ap-southeast-2 (Sydney).

Cloud architecture:

Client -> Lambda Function URL -> EC2 FastAPI ->
SageMaker Serverless Endpoint

### Task 6 — SageMaker Training and Deployment

Create an IAM execution role with appropriate S3,
SageMaker and CloudWatch permissions.

Create a SageMaker notebook instance:

- Instance type: ml.t3.medium
- Storage: 5 GB
- Python environment compatible with inference container

Configure AWS CLI authentication using an authorized
IAM identity. Never hardcode credentials.

```bash
export AWS_DEFAULT_REGION=ap-southeast-2

ACCOUNT_ID=$(aws sts get-caller-identity \
  --query Account --output text)

BUCKET="sagemaker-ap-southeast-2-$ACCOUNT_ID"

aws s3 mb "s3://$BUCKET" --region ap-southeast-2

aws s3 cp data/merged_train.csv \
  "s3://$BUCKET/propval/train/merged_train.csv"

aws s3 cp aws/sagemaker_train.py \
  "s3://$BUCKET/propval/code/sagemaker_train.py"
```

In the SageMaker notebook terminal, set BUCKET to the
bucket created above and run:

```bash
mkdir -p ~/SageMaker/propval/data
cd ~/SageMaker/propval

aws s3 cp "s3://$BUCKET/propval/train/merged_train.csv" data/
aws s3 cp "s3://$BUCKET/propval/code/sagemaker_train.py" .

python3.10 -m venv ~/propval-env
source ~/propval-env/bin/activate

pip install scikit-learn==1.2.1 numpy==1.24.2 \
  pandas==1.5.3 scipy==1.10.1 joblib==1.2.0

python sagemaker_train.py \
  --train data --model-dir artifacts/model

mkdir -p artifacts/model/code
cp sagemaker_train.py artifacts/model/code/inference.py

tar -czf model.tar.gz -C artifacts/model .

aws s3 cp model.tar.gz \
  "s3://$BUCKET/propval/output/model.tar.gz"
```

The training script implements model_fn, input_fn,
predict_fn and output_fn for inference.

Register the model using the compatible SageMaker
scikit-learn 1.2-1 CPU inference container.

In CloudShell, configure ROLE_ARN with the ARN of the
SageMaker execution role created for this project.

```bash
aws sagemaker create-model \
  --model-name propval-serverless-model \
  --execution-role-arn "$ROLE_ARN" \
  --primary-container "{\"Image\":\"783357654285.dkr.ecr.ap-southeast-2.amazonaws.com/sagemaker-scikit-learn:1.2-1-cpu-py3\",\"ModelDataUrl\":\"s3://$BUCKET/propval/output/model.tar.gz\",\"Environment\":{\"SAGEMAKER_PROGRAM\":\"inference.py\",\"SAGEMAKER_SUBMIT_DIRECTORY\":\"/opt/ml/model/code\"}}"

aws sagemaker create-endpoint-config \
  --endpoint-config-name propval-serverless-config \
  --production-variants '[{"VariantName":"AllTraffic","ModelName":"propval-serverless-model","ServerlessConfig":{"MemorySizeInMB":2048,"MaxConcurrency":2}}]'

aws sagemaker create-endpoint \
  --endpoint-name propval-serverless-endpoint \
  --endpoint-config-name propval-serverless-config

aws sagemaker wait endpoint-in-service \
  --endpoint-name propval-serverless-endpoint
```

Test using boto3:

```python
import boto3
import json

runtime = boto3.client(
    "sagemaker-runtime",
    region_name="ap-southeast-2"
)

payload = {
    "MedInc": 8.3252,
    "HouseAge": 41,
    "AveRooms": 6.9841,
    "AveBedrms": 1.0238,
    "Population": 322,
    "AveOccup": 2.5556,
    "Latitude": 37.88,
    "Longitude": -122.23
}

response = runtime.invoke_endpoint(
    EndpointName="propval-serverless-endpoint",
    ContentType="application/json",
    Body=json.dumps(payload)
)

print(response["Body"].read().decode())
```

### Task 7 — EC2 Deployment

Launch an Ubuntu 24.04 LTS t3.micro instance.

Configure:

- SSH port 22 restricted to the administrator IP.
- TCP port 8000 restricted to the testing client IP.
- IAM instance role allowing sagemaker:InvokeEndpoint
  on the project endpoint.
- IMDSv2 enabled with hop limit 2 for Docker access.

Connect to EC2 using the downloaded SSH key.

```bash
ssh -i ~/.ssh/propval-key.pem ubuntu@EC2_PUBLIC_IP
```

On EC2:

```bash
sudo apt-get update
sudo apt-get install -y docker.io
sudo systemctl enable --now docker
```

On the local machine:

```bash
docker save propval-api:2.0 | gzip > /tmp/propval-api.tar.gz

scp -i ~/.ssh/propval-key.pem \
  /tmp/propval-api.tar.gz \
  ubuntu@EC2_PUBLIC_IP:~/
```

On EC2:

```bash
sudo docker load -i ~/propval-api.tar.gz

sudo docker run -d --name propval-api \
  -p 8000:8000 \
  -e INFERENCE_MODE=sagemaker \
  -e SAGEMAKER_ENDPOINT_NAME=propval-serverless-endpoint \
  -e AWS_REGION=ap-southeast-2 \
  propval-api:2.0

sudo docker ps
curl http://localhost:8000/health
```

The local inference fallback is available by restarting
the container with INFERENCE_MODE=local.

From the laptop:

```bash
python client/test_client.py \
  --base-url http://EC2_PUBLIC_IP:8000
```

Swagger documentation:

http://EC2_PUBLIC_IP:8000/docs

Successful cloud predictions return
"inference_source": "sagemaker".

### Task 8 — AWS Lambda Prediction Proxy

Create a Lambda execution role with
AWSLambdaVPCAccessExecutionRole permissions.

Create a Lambda security group in the EC2 VPC.
Allow TCP port 8000 on the EC2 security group from
the Lambda security group.

Package the function:

```bash
cd aws
zip function.zip lambda_function.py
cd ..
```

Create the Lambda function using the AWS Console:

- Function name: propval-prediction-proxy
- Runtime: Python 3.12
- Handler: lambda_function.lambda_handler
- Memory: 128 MB
- Timeout: 30 seconds
- VPC: Same VPC as EC2
- Subnet: Appropriate subnet in that VPC
- Security group: Lambda security group
- Environment variable:
  EC2_API_URL=http://EC2_PRIVATE_IP:8000

Upload function.zip.

Create a temporary Function URL with authentication NONE
for assignment testing only.

```bash
aws lambda create-function-url-config \
  --function-name propval-prediction-proxy \
  --auth-type NONE

aws lambda add-permission \
  --function-name propval-prediction-proxy \
  --statement-id AllowPublicFunctionURL \
  --action lambda:InvokeFunctionUrl \
  --principal "*" \
  --function-url-auth-type NONE

aws lambda add-permission \
  --function-name propval-prediction-proxy \
  --statement-id AllowInvokeViaURL \
  --action lambda:InvokeFunction \
  --principal "*" \
  --invoked-via-function-url

FUNCTION_URL=$(aws lambda get-function-url-config \
  --function-name propval-prediction-proxy \
  --query FunctionUrl --output text)
```

Valid request:

```bash
curl -X POST "$FUNCTION_URL" \
  -H "Content-Type: application/json" \
  -d '{"MedInc":8.3252,"HouseAge":41,"AveRooms":6.9841,"AveBedrms":1.0238,"Population":322,"AveOccup":2.5556,"Latitude":37.88,"Longitude":-122.23}'
```

Invalid request:

```bash
curl -X POST "$FUNCTION_URL" \
  -H "Content-Type: application/json" \
  -d '{"MedInc":8.3252}'
```

Expected HTTP status codes: 200 and 400 respectively.

View CloudWatch logs:

```bash
aws logs tail /aws/lambda/propval-prediction-proxy \
  --since 30m
```

## 9. Observed Latency Results

| Deployment | First request (ms) | Warm average (ms) |
|---|---:|---:|
| Local FastAPI | 344.10 | 32.32 |
| EC2 local inference | 663.43 | 506.64 |
| EC2 to SageMaker | 8852.82 | 500.68 |
| Lambda to EC2 to SageMaker | 832.31 | 95.73 |

Lambda cold initialization: 135.34 ms.

Lambda tests originated from AWS CloudShell, while local
and EC2 tests originated from a laptop in Pakistan.
Network conditions therefore differ across measurements.

First request latency is not necessarily a confirmed
SageMaker cold start.

The independently trained SageMaker model produced a
prediction of 4.330223, compared with 4.146719 for the
local champion on the same sample.

Local model metadata should not be interpreted as
independent evaluation metrics for the SageMaker model.

## 10. Mandatory AWS Teardown

Save all assignment screenshots before deleting resources.

```bash
aws lambda delete-function-url-config \
  --function-name propval-prediction-proxy

aws lambda delete-function \
  --function-name propval-prediction-proxy

aws sagemaker delete-endpoint \
  --endpoint-name propval-serverless-endpoint

aws ec2 terminate-instances \
  --instance-ids EC2_INSTANCE_ID

aws sagemaker stop-notebook-instance \
  --notebook-instance-name propval-training-notebook

aws sagemaker wait notebook-instance-stopped \
  --notebook-instance-name propval-training-notebook

aws sagemaker delete-notebook-instance \
  --notebook-instance-name propval-training-notebook

aws sagemaker wait endpoint-deleted \
  --endpoint-name propval-serverless-endpoint

aws sagemaker delete-endpoint-config \
  --endpoint-config-name propval-serverless-config

aws sagemaker delete-model \
  --model-name propval-serverless-model
```

If the notebook is already stopped, skip its stop command.

Remove only project-owned S3 objects and unused storage
after confirming that they are no longer required.

Verify resources:

```bash
aws lambda list-functions
aws sagemaker list-endpoints
aws sagemaker list-notebook-instances
aws ec2 describe-instances
aws ec2 describe-volumes
aws ec2 describe-addresses
aws s3 ls
```

Check CloudWatch log storage and the AWS billing dashboard.
Billing information may be delayed.

## 11. Security and Reproducibility

- Credentials are provided through IAM roles.
- SSH private keys and secrets are excluded from Git.
- Raw datasets and model binaries are generated locally.
- API requests are validated before inference.
- Lambda accesses EC2 through the private VPC address.
- Public Function URLs are temporary testing resources.
- Cloud deployment must be recreated after teardown.
- Batch statistics reflect the model version used when
  the corresponding scoring job was executed.

## 12. Technologies

Python, scikit-learn, pandas, NumPy, Apache Airflow,
Astronomer, FastAPI, Pydantic, Streamlit, Docker,
AWS SageMaker, EC2, Lambda, S3, IAM and CloudWatch.

