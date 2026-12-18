from typing import Literal

from pydantic import BaseModel


class HomeResponse(BaseModel):
    name: str
    version: str
    message: str


class HealthResponse(BaseModel):
    status: Literal["ok"]


class ModelInfo(BaseModel):
    key: str
    name: str
    input_shape: list[int]
    output_classes: int
    preprocessing: str
    notebook_reported_accuracy: float | None
    independently_verified: bool


class ModelListResponse(BaseModel):
    default_model: str
    models: list[ModelInfo]


class ClassProbability(BaseModel):
    index: int
    disease: str
    probability: float


class PredictionResponse(BaseModel):
    prediction_id: str
    predicted_class_index: int
    predicted_class: str
    crop: str
    disease: str
    healthy: bool
    confidence: float
    model: str
    probabilities: list[ClassProbability]
    top_predictions: list[ClassProbability]


class ExplainResponse(BaseModel):
    prediction: PredictionResponse
    original_image_base64: str
    heatmap_base64: str
    overlay_base64: str
    gradcam_layer: str


class AdvisoryRequest(BaseModel):
    prediction_id: str


class AdvisoryResponse(BaseModel):
    prediction_id: str | None
    crop: str
    disease: str
    predicted_class: str
    confidence: float | None
    model: str
    healthy: bool
    provider: str
    disclaimer: str
    overview: str
    symptoms: list[str]
    causes: list[str]
    environment: list[str]
    prevention: list[str]
    management: list[str]
    monitoring: list[str]
    expert_help: str


class ReportGenerateRequest(BaseModel):
    prediction_id: str
    include_pdf: bool = True
    include_csv: bool = True
    original_image_base64: str | None = None
    gradcam_base64: str | None = None


class ReportRecordResponse(BaseModel):
    id: str
    created_at: str
    crop: str
    predicted_disease: str
    model: str
    confidence: float
    pdf_available: bool
    csv_available: bool


class ReportGenerateResponse(BaseModel):
    report_id: str
    pdf_download_url: str | None
    csv_download_url: str | None