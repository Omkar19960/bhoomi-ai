from fastapi import APIRouter

from backend.schemas import HealthResponse, HomeResponse
from config.settings import get_settings

router = APIRouter()


@router.get("/", response_model=HomeResponse, tags=["system"])
def home() -> HomeResponse:
    settings = get_settings()
    return HomeResponse(
        name=settings.app_name,
        version=settings.app_version,
        message="BHOOMI AI API is running.",
    )


@router.get("/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    return HealthResponse(status="ok")
