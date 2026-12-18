from fastapi.testclient import TestClient

from backend.main import app
from config.settings import get_settings

client = TestClient(app)


def test_home_endpoint_returns_service_details() -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "name": get_settings().app_name,
        "version": get_settings().app_version,
        "message": "BHOOMI AI API is running.",
    }


def test_health_endpoint_returns_ok_status() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_unknown_endpoint_returns_not_found() -> None:
    response = client.get("/missing")

    assert response.status_code == 404
    assert response.json()["detail"] == "Not Found"


def test_crop_health_health_endpoint() -> None:
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "module": "crop-health"}


def test_crop_model_information_endpoint() -> None:
    response = client.get("/api/v1/models")

    assert response.status_code == 200
    payload = response.json()
    assert payload["default_model"] == "efficientnet"
    assert len(payload["models"]) == 2
    assert payload["models"][0]["output_classes"] == 18


def test_invalid_image_returns_unprocessable() -> None:
    response = client.post(
        "/api/v1/predict",
        files={"file": ("leaf.txt", b"not an image", "text/plain")},
        data={"model": "cnn"},
    )

    assert response.status_code == 422


def test_crop_health_status_reports_models() -> None:
    response = client.get("/api/v1/crop-health/status")

    assert response.status_code == 200
    payload = response.json()
    assert "tensorflow_available" in payload
    assert "models" in payload
    assert set(payload["models"]) == {"cnn", "efficientnet"}


def test_reports_history_endpoint() -> None:
    response = client.get("/api/v1/reports")

    assert response.status_code == 200
    payload = response.json()
    assert "total" in payload
    assert "reports" in payload


def test_missing_report_returns_404() -> None:
    response = client.get("/api/v1/reports/not-a-real-report")

    assert response.status_code == 404