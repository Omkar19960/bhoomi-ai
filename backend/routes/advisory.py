from fastapi import APIRouter, HTTPException, status

from backend.schemas import AdvisoryRequest, AdvisoryResponse
from deep_learning.prediction import PREDICTION_CACHE
from genai.advisory import generate_advisory

router = APIRouter(prefix="/api/v1/advisory", tags=["advisory"])


@router.post("/generate", response_model=AdvisoryResponse)
def generate_advice(request: AdvisoryRequest) -> AdvisoryResponse:
    prediction = PREDICTION_CACHE.get(request.prediction_id)
    if prediction is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Prediction not found. Generate a Crop Health prediction first.",
        )
    try:
        return AdvisoryResponse(**generate_advisory(prediction))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc


@router.get("/{prediction_id}", response_model=AdvisoryResponse)
def get_advice(prediction_id: str) -> AdvisoryResponse:
    prediction = PREDICTION_CACHE.get(prediction_id)
    if prediction is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Prediction not found.",
        )
    return AdvisoryResponse(**generate_advisory(prediction))
