from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from backend.schemas import ExplainResponse, ModelListResponse, PredictionResponse
from deep_learning.prediction import (
    GradCAMError,
    ModelLoadError,
    ModelInferenceError,
    PredictionError,
    TensorFlowUnavailableError,
    explain_image,
    get_model_info,
    get_model_status,
    predict_image,
)

router = APIRouter(prefix="/api/v1", tags=["crop-health"])


@router.get("/health")
def crop_health_health() -> dict[str, str]:
    return {"status": "ok", "module": "crop-health"}


@router.get("/models", response_model=ModelListResponse)
def available_models() -> ModelListResponse:
    models = [get_model_info("cnn"), get_model_info("efficientnet")]
    return ModelListResponse(default_model="efficientnet", models=models)


@router.get("/crop-health/status")
def crop_health_status() -> dict:
    return get_model_status()


@router.post("/crop-health/predict", response_model=PredictionResponse)
async def crop_health_predict(
    file: UploadFile = File(...),
    model: str = Form(default="efficientnet"),
) -> PredictionResponse:
    content = await file.read()
    try:
        result = predict_image(content, model)
        result.pop("_image", None)
        result.pop("_model_key", None)
        return PredictionResponse(**result)
    except TensorFlowUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except ModelLoadError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except ModelInferenceError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc
    except PredictionError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc


@router.post("/predict", response_model=PredictionResponse)
async def predict(
    file: UploadFile = File(...),
    model: str = Form(default="efficientnet"),
) -> PredictionResponse:
    content = await file.read()
    try:
        result = predict_image(content, model)
        result.pop("_image", None)
        result.pop("_model_key", None)
        return PredictionResponse(**result)
    except TensorFlowUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except ModelLoadError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except ModelInferenceError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc
    except PredictionError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc


@router.post("/explain", response_model=ExplainResponse)
async def explain(
    file: UploadFile = File(...),
    model: str = Form(default="efficientnet"),
) -> ExplainResponse:
    content = await file.read()
    try:
        result = explain_image(content, model)
        return ExplainResponse(**result)
    except TensorFlowUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except ModelLoadError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except GradCAMError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc
    except ModelInferenceError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc
    except PredictionError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc


@router.post("/crop-health/explain", response_model=ExplainResponse)
async def crop_health_explain(
    file: UploadFile = File(...),
    model: str = Form(default="efficientnet"),
) -> ExplainResponse:
    content = await file.read()
    try:
        return ExplainResponse(**explain_image(content, model))
    except TensorFlowUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except ModelLoadError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except GradCAMError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc
    except ModelInferenceError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc
    except PredictionError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
