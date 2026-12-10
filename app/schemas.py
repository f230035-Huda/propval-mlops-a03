
from pydantic import BaseModel, Field, ConfigDict
from typing import List


class HouseFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    MedInc: float = Field(gt=0)
    HouseAge: float = Field(ge=0)
    AveRooms: float = Field(gt=0)
    AveBedrms: float = Field(gt=0)
    Population: float = Field(gt=0)
    AveOccup: float = Field(gt=0)
    Latitude: float = Field(ge=32, le=42.5)
    Longitude: float = Field(ge=-125, le=-114)


class PredictionResponse(BaseModel):
    prediction: float
    model_version: str
    inference_source: str = 'local'


class BatchPredictionRequest(BaseModel):
    records: List[HouseFeatures] = Field(min_length=1)


class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]
    record_count: int
    model_version: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


class ModelInfoResponse(BaseModel):
    model_version: str
    model_family: str
    rmse: float
    mae: float
    r2: float
    trained_at: str
