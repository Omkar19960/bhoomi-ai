import io

import numpy as np
import pytest
from PIL import Image
from fastapi.testclient import TestClient
from pathlib import Path

from deep_learning.class_mapping import CLASS_NAMES, CLASS_TO_INDEX
from deep_learning.prediction import (
    IMAGE_SIZE,
    PredictionError,
    preprocess_image,
    validate_and_decode_image,
    validate_model_name,
)
from genai.advisory import generate_advisory
from reports.report_service import generate_report
from backend.main import app


def make_image_bytes(image_format: str = "PNG") -> bytes:
    image = Image.new("RGB", (400, 300), color=(80, 140, 70))
    buffer = io.BytesIO()
    image.save(buffer, format=image_format)
    return buffer.getvalue()


def test_class_mapping_contains_18_verified_names() -> None:
    assert len(CLASS_NAMES) == 18
    assert CLASS_TO_INDEX["Corn_(maize)___healthy"] == 3
    assert CLASS_TO_INDEX["Tomato___healthy"] == 17


@pytest.mark.parametrize("model_name,expected", [("cnn", "cnn"), ("efficientnet", "efficientnet")])
def test_model_selection(model_name: str, expected: str) -> None:
    assert validate_model_name(model_name) == expected


def test_invalid_model_selection() -> None:
    with pytest.raises(PredictionError):
        validate_model_name("unknown")


def test_image_validation_accepts_png_and_rgb_conversion() -> None:
    image = validate_and_decode_image(make_image_bytes("PNG"))
    assert image.mode == "RGB"


def test_image_validation_rejects_empty_file() -> None:
    with pytest.raises(PredictionError):
        validate_and_decode_image(b"")


def test_image_validation_rejects_invalid_format() -> None:
    with pytest.raises(PredictionError):
        validate_and_decode_image(b"not an image")


def test_cnn_preprocessing_normalizes_pixels() -> None:
    image = Image.new("RGB", (400, 300), color=(255, 255, 255))
    batch = preprocess_image(image, "cnn")
    assert batch.shape == (1, *IMAGE_SIZE, 3)
    assert float(batch.max()) == 1.0
    assert float(batch.min()) == 1.0


def test_efficientnet_preprocessing_preserves_raw_pixels() -> None:
    image = Image.new("RGB", (400, 300), color=(255, 255, 255))
    batch = preprocess_image(image, "efficientnet")
    assert batch.shape == (1, *IMAGE_SIZE, 3)
    assert float(batch.max()) == 255.0


@pytest.mark.parametrize("class_name", CLASS_NAMES)
def test_advisory_supports_every_supported_class(class_name: str) -> None:
    parts = class_name.split("___", 1)
    disease = parts[1] if len(parts) == 2 else class_name
    prediction = {
        "prediction_id": "test-prediction",
        "crop": parts[0].replace("_", " "),
        "disease": disease.replace("_", " "),
        "predicted_class": class_name,
        "confidence": 0.75,
        "model": "EfficientNetB0",
        "healthy": class_name.endswith("healthy"),
    }
    advisory = generate_advisory(prediction)
    assert advisory["provider"] == "knowledge-based"
    assert advisory["disclaimer"]
    assert advisory["prevention"]
    assert advisory["management"]
    assert advisory["monitoring"]


def test_missing_prediction_advisory_returns_404() -> None:
    client = TestClient(app)
    response = client.post(
        "/api/v1/advisory/generate",
        json={"prediction_id": "missing-prediction-id"},
    )
    assert response.status_code == 404


def test_pdf_and_csv_report_generation(tmp_path: Path) -> None:
    prediction = {
        "prediction_id": "test-prediction",
        "crop": "Tomato",
        "disease": "Early blight",
        "predicted_class": "Tomato___Early_blight",
        "confidence": 0.75,
        "model": "EfficientNetB0",
        "healthy": False,
        "top_predictions": [
            {"disease": "Early blight", "probability": 0.75},
            {"disease": "Late blight", "probability": 0.15},
            {"disease": "Healthy", "probability": 0.10},
        ],
    }
    advisory = generate_advisory(prediction)
    report = generate_report(prediction, advisory, include_pdf=True, include_csv=True)
    assert Path(report["pdf_path"]).read_bytes().startswith(b"%PDF")
    assert Path(report["csv_path"]).read_text(encoding="utf-8").startswith("report_id")
