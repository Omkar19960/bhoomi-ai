import io
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from deep_learning import prediction
from deep_learning.class_mapping import CLASS_NAMES


class FakeModel:
    input_shape = (None, 256, 256, 3)
    output_shape = (None, 18)

    def __init__(self, output: np.ndarray | None = None) -> None:
        self.output = output
        self.calls: list[tuple[np.ndarray, int]] = []

    def get_layer(self, name: str) -> object:
        if name not in ("conv2d_2", "top_activation"):
            raise ValueError(name)
        return object()

    def predict(self, batch: np.ndarray, verbose: int = 0) -> np.ndarray:
        self.calls.append((batch, verbose))
        if self.output is None:
            raise AssertionError("This fake model is only used for loading.")
        return self.output


@pytest.fixture(autouse=True)
def clear_model_runtime_state():
    with prediction.MODEL_LOCK:
        prediction.MODEL_CACHE.clear()
        prediction.MODEL_LOAD_ERRORS.clear()
    yield
    with prediction.MODEL_LOCK:
        prediction.MODEL_CACHE.clear()
        prediction.MODEL_LOAD_ERRORS.clear()


def install_tensorflow_stub(
    monkeypatch: pytest.MonkeyPatch,
    load_model: Any,
) -> SimpleNamespace:
    tensorflow = ModuleType("tensorflow")
    tensorflow.__version__ = "test"
    clear_session_calls: list[bool] = []
    backend = SimpleNamespace(
        clear_session=lambda: clear_session_calls.append(True),
        clear_session_calls=clear_session_calls,
    )
    tensorflow.keras = SimpleNamespace(
        models=SimpleNamespace(load_model=load_model),
        backend=backend,
    )
    monkeypatch.setitem(sys.modules, "tensorflow", tensorflow)
    return backend


def make_png_bytes() -> bytes:
    image = Image.new("RGB", (4, 4), color=(100, 150, 200))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_model_load_validates_contract_and_caches(monkeypatch) -> None:
    model = FakeModel()
    calls: list[tuple[Any, bool]] = []

    def fake_load_model(path: Any, compile: bool) -> FakeModel:
        calls.append((path, compile))
        return model

    install_tensorflow_stub(monkeypatch, fake_load_model)

    assert prediction.load_model("cnn") is model
    assert prediction.load_model("cnn") is model
    assert len(calls) == 1
    assert calls[0][1] is False
    assert prediction.get_model_status()["models"]["cnn"]["loaded"] is True


def test_loading_another_model_releases_the_previous_cached_model(
    monkeypatch,
) -> None:
    backend = install_tensorflow_stub(
        monkeypatch,
        lambda path, compile: FakeModel(),
    )

    prediction.load_model("cnn")
    prediction.load_model("efficientnet")

    status = prediction.get_model_status()["models"]
    assert status["cnn"]["loaded"] is False
    assert status["efficientnet"]["loaded"] is True
    assert backend.clear_session_calls == [True]


def test_model_load_failure_is_logged_in_status(monkeypatch) -> None:
    def fail_load(path: Any, compile: bool) -> None:
        raise OSError("corrupt model archive")

    install_tensorflow_stub(monkeypatch, fail_load)

    with pytest.raises(prediction.ModelLoadError, match="Unable to load Custom CNN"):
        prediction.load_model("cnn")

    status = prediction.get_model_status()["models"]["cnn"]
    assert status["loaded"] is False
    assert status["error"] == (
        "Unable to load Custom CNN. Check backend logs for details."
    )


def test_model_load_rejects_unexpected_output_shape(monkeypatch) -> None:
    model = FakeModel()
    model.output_shape = (None, 17)
    install_tensorflow_stub(monkeypatch, lambda path, compile: model)

    with pytest.raises(prediction.ModelLoadError, match="Unexpected output shape"):
        prediction.load_model("cnn")

    assert "cnn" not in prediction.MODEL_CACHE


@pytest.mark.parametrize("model_name", ["cnn", "efficientnet"])
def test_preprocessing_matches_nearest_resize_training_pipeline(
    model_name: str,
) -> None:
    source = np.zeros((2, 2, 3), dtype=np.uint8)
    source[0, 0] = (255, 0, 0)
    source[0, 1] = (0, 255, 0)
    source[1, 0] = (0, 0, 255)
    source[1, 1] = (255, 255, 255)
    image = Image.fromarray(source)

    batch = prediction.preprocess_image(image, model_name)
    expected = np.asarray(
        image.resize((256, 256), Image.Resampling.NEAREST),
        dtype=np.float32,
    )
    if model_name == "cnn":
        expected /= 255.0

    np.testing.assert_array_equal(batch[0], expected)


def test_prediction_returns_model_probabilities_and_top_three(monkeypatch) -> None:
    probabilities = np.zeros((1, len(CLASS_NAMES)), dtype=np.float32)
    probabilities[0, [4, 5, 6]] = [0.6, 0.3, 0.1]
    model = FakeModel(probabilities)
    monkeypatch.setattr(prediction, "load_model", lambda model_name: model)

    result = prediction.predict_image(make_png_bytes(), "cnn")

    assert result["predicted_class"] == CLASS_NAMES[4]
    assert result["confidence"] == pytest.approx(0.6)
    assert [row["index"] for row in result["top_predictions"]] == [4, 5, 6]
    assert model.calls[0][0].shape == (1, 256, 256, 3)
    assert model.calls[0][1] == 0


def test_prediction_rejects_invalid_probability_distribution(monkeypatch) -> None:
    model = FakeModel(np.zeros((1, len(CLASS_NAMES)), dtype=np.float32))
    monkeypatch.setattr(prediction, "load_model", lambda model_name: model)

    with pytest.raises(
        prediction.PredictionError,
        match="valid probability distribution",
    ):
        prediction.predict_image(make_png_bytes(), "efficientnet")


def test_prediction_wraps_inference_exceptions(monkeypatch) -> None:
    model = FakeModel()
    monkeypatch.setattr(prediction, "load_model", lambda model_name: model)

    with pytest.raises(prediction.ModelInferenceError, match="Inference failed"):
        prediction.predict_image(make_png_bytes(), "cnn")
