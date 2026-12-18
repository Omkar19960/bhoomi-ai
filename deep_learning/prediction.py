import base64
import io
import logging
import threading
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

from deep_learning.class_mapping import CLASS_NAMES

logger = logging.getLogger(__name__)
MODEL_LOCK = threading.Lock()
INFERENCE_LOCK = threading.RLock()
MODEL_CACHE: dict[str, Any] = {}
MODEL_LOAD_ERRORS: dict[str, str] = {}
PREDICTION_CACHE: dict[str, dict[str, Any]] = {}

IMAGE_SIZE = (256, 256)
ALLOWED_FORMATS = {"JPEG", "PNG"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

MODEL_SPECS = {
    "cnn": {
        "name": "Custom CNN",
        "filename": "cnn_improved.keras",
        "preprocessing": "Resize 256x256 RGB and rescale pixel values to 0-1.",
        "accuracy": 92.37,
        "layer": "conv2d_2",
    },
    "efficientnet": {
        "name": "EfficientNetB0",
        "filename": "efficientnetb0_model.keras",
        "preprocessing": "Resize 256x256 RGB and preserve raw 0-255 pixels.",
        "accuracy": 97.86,
        "layer": "top_activation",
    },
}


class PredictionError(RuntimeError):
    """Raised when an image or prediction request cannot be processed."""


class TensorFlowUnavailableError(PredictionError):
    """Raised when TensorFlow/Keras is not available."""


class ModelLoadError(PredictionError):
    """Raised when a saved model cannot be loaded safely."""


class ModelInferenceError(PredictionError):
    """Raised when a loaded model cannot produce a valid prediction."""


class GradCAMError(PredictionError):
    """Raised when Grad-CAM cannot be generated for a prediction."""


def validate_model_name(model_name: str) -> str:
    normalized = model_name.strip().lower()
    aliases = {"cnn": "cnn", "custom_cnn": "cnn", "efficientnet": "efficientnet", "efficientnetb0": "efficientnet"}
    if normalized not in aliases:
        raise PredictionError("Unsupported model selection.")
    return aliases[normalized]


def validate_and_decode_image(content: bytes) -> Image.Image:
    if not content:
        raise PredictionError("The uploaded image is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise PredictionError("The uploaded image exceeds 10 MB.")
    try:
        with Image.open(io.BytesIO(content)) as source:
            source.load()
            if source.format not in ALLOWED_FORMATS:
                raise PredictionError("Only JPG, JPEG, and PNG images are supported.")
            rgb = source.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise PredictionError("The uploaded file is not a readable JPG or PNG image.") from exc
    return rgb


def preprocess_image(image: Image.Image, model_name: str) -> np.ndarray:
    model_key = validate_model_name(model_name)
    resized = image.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.NEAREST)
    array = np.asarray(resized, dtype=np.float32)
    if model_key == "cnn":
        array = array / 255.0
    return np.expand_dims(array, axis=0)


def split_class_name(class_name: str) -> tuple[str, str]:
    parts = class_name.split("___", 1)
    crop = parts[0].replace("_", " ")
    disease = parts[1].replace("_", " ") if len(parts) == 2 else "Unknown"
    return crop, disease


def _validate_loaded_model(model: Any, model_key: str) -> None:
    expected_input = (None, *IMAGE_SIZE, 3)
    expected_output = (None, len(CLASS_NAMES))
    if model.input_shape != expected_input:
        raise ModelLoadError(
            f"Unexpected input shape for {MODEL_SPECS[model_key]['name']}: "
            f"{model.input_shape}; expected {expected_input}."
        )
    if model.output_shape != expected_output:
        raise ModelLoadError(
            f"Unexpected output shape for {MODEL_SPECS[model_key]['name']}: "
            f"{model.output_shape}; expected {expected_output}."
        )
    try:
        find_layer(model, MODEL_SPECS[model_key]["layer"])
    except LookupError as exc:
        raise ModelLoadError(
            f"Grad-CAM layer '{MODEL_SPECS[model_key]['layer']}' is missing "
            f"from {MODEL_SPECS[model_key]['name']}."
        ) from exc


def load_model(model_name: str) -> Any:
    model_key = validate_model_name(model_name)
    spec = MODEL_SPECS[model_key]
    try:
        import tensorflow as tf
    except Exception as exc:
        raise TensorFlowUnavailableError(
            "TensorFlow is unavailable. Install and select the approved Python 3.11 environment."
        ) from exc

    model_path = Path(spec["filename"])
    if not model_path.is_absolute():
        model_path = Path(__file__).resolve().parents[1] / "models" / spec["filename"]

    with MODEL_LOCK:
        if model_key in MODEL_CACHE:
            return MODEL_CACHE[model_key]

        if not model_path.is_file():
            message = f"Model file is unavailable: {spec['filename']}"
            MODEL_LOAD_ERRORS[model_key] = message
            logger.error("%s", message)
            raise ModelLoadError(message)

        try:
            if MODEL_CACHE:
                MODEL_CACHE.clear()
                tf.keras.backend.clear_session()
            model = tf.keras.models.load_model(model_path, compile=False)
            _validate_loaded_model(model, model_key)
        except Exception as exc:
            MODEL_LOAD_ERRORS[model_key] = (
                f"Unable to load {spec['name']}. Check backend logs for details."
            )
            logger.exception("Unable to load model %s", spec["filename"])
            if isinstance(exc, ModelLoadError):
                raise
            raise ModelLoadError(f"Unable to load {spec['name']}.") from exc
        MODEL_CACHE[model_key] = model
        MODEL_LOAD_ERRORS.pop(model_key, None)
        return model


def get_model_status() -> dict[str, Any]:
    try:
        import tensorflow as tf
        tensorflow_available = True
        tensorflow_version = getattr(tf, "__version__", "unknown")
    except Exception as exc:
        tensorflow_available = False
        tensorflow_version = None

    models: dict[str, dict[str, Any]] = {}
    with MODEL_LOCK:
        loaded_models = set(MODEL_CACHE)
        load_errors = dict(MODEL_LOAD_ERRORS)

    for model_key, spec in MODEL_SPECS.items():
        model_path = Path(__file__).resolve().parents[1] / "models" / spec["filename"]
        loaded = model_key in loaded_models
        error = None
        if not tensorflow_available:
            error = "TensorFlow/Keras is unavailable in the current environment."
        elif not model_path.is_file():
            error = f"Model file is unavailable: {spec['filename']}"
        else:
            error = load_errors.get(model_key)
        models[model_key] = {
            "name": spec["name"],
            "available": model_path.is_file(),
            "loaded": loaded,
            "file": spec["filename"],
            "error": error,
        }

    return {
        "tensorflow_available": tensorflow_available,
        "tensorflow_version": tensorflow_version,
        "models": models,
    }


def get_model_info(model_name: str) -> dict[str, Any]:
    model_key = validate_model_name(model_name)
    spec = MODEL_SPECS[model_key]
    return {
        "key": model_key,
        "name": spec["name"],
        "input_shape": [1, 256, 256, 3],
        "output_classes": len(CLASS_NAMES),
        "preprocessing": spec["preprocessing"],
        "notebook_reported_accuracy": float(spec["accuracy"]),
        "independently_verified": False,
    }


def predict_image(content: bytes, model_name: str) -> dict[str, Any]:
    model_key = validate_model_name(model_name)
    image = validate_and_decode_image(content)
    try:
        with INFERENCE_LOCK:
            model = load_model(model_key)
            batch = preprocess_image(image, model_key)
            probabilities = np.asarray(
                model.predict(batch, verbose=0),
                dtype=np.float32,
            )
    except PredictionError:
        raise
    except Exception as exc:
        logger.exception("Inference failed for model %s", model_key)
        raise ModelInferenceError(
            f"Inference failed for {MODEL_SPECS[model_key]['name']}."
        ) from exc

    if probabilities.shape != (1, len(CLASS_NAMES)):
        message = (
            f"Unexpected model output shape {probabilities.shape}; expected "
            f"(1, {len(CLASS_NAMES)})."
        )
        logger.error("Inference failed for %s: %s", model_key, message)
        raise ModelInferenceError(message)

    row = probabilities[0]
    if not np.isfinite(row).all():
        message = "The model returned invalid probability values."
        logger.error("Inference failed for %s: %s", model_key, message)
        raise ModelInferenceError(message)
    probability_sum = float(row.sum())
    if (
        np.any(row < 0)
        or np.any(row > 1)
        or probability_sum <= 0
        or not np.isclose(probability_sum, 1.0, atol=1e-3)
    ):
        message = "The model did not return a valid probability distribution."
        logger.error("Inference failed for %s: %s", model_key, message)
        raise ModelInferenceError(message)
    row = row / probability_sum
    predicted_index = int(np.argmax(row))
    predicted_class = CLASS_NAMES[predicted_index]
    crop, disease = split_class_name(predicted_class)
    healthy = predicted_class.endswith("healthy")

    probability_rows = [
        {
            "index": index,
            "disease": name,
            "probability": float(row[index]),
        }
        for index, name in sorted(
            enumerate(CLASS_NAMES),
            key=lambda item: row[item[0]],
            reverse=True,
        )
    ]
    top_predictions = probability_rows[:3]
    prediction_id = str(uuid.uuid4())
    result = {
        "prediction_id": prediction_id,
        "predicted_class_index": predicted_index,
        "predicted_class": predicted_class,
        "crop": crop,
        "disease": disease,
        "healthy": healthy,
        "confidence": float(row[predicted_index]),
        "model": MODEL_SPECS[model_key]["name"],
        "probabilities": probability_rows,
        "top_predictions": top_predictions,
        "_image": image,
        "_model_key": model_key,
    }
    PREDICTION_CACHE[prediction_id] = result.copy()
    return result


def _jet_colormap(normalized: np.ndarray) -> np.ndarray:
    heatmap = np.zeros((*normalized.shape, 3), dtype=np.uint8)
    heatmap[..., 0] = np.clip(1.5 - np.abs(4.0 * normalized - 3.0), 0, 1) * 255
    heatmap[..., 1] = np.clip(1.5 - np.abs(4.0 * normalized - 2.0), 0, 1) * 255
    heatmap[..., 2] = np.clip(1.5 - np.abs(4.0 * normalized - 1.0), 0, 1) * 255
    return heatmap


def image_to_base64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def find_layer(model: Any, layer_name: str) -> Any:
    try:
        return model.get_layer(layer_name)
    except Exception:
        pass
    for layer in getattr(model, "layers", []):
        if getattr(layer, "name", None) == layer_name:
            return layer
        nested = getattr(layer, "layers", None)
        if nested:
            try:
                return find_layer(layer, layer_name)
            except LookupError:
                continue
    raise LookupError(layer_name)


def _contains_layer(container: Any, target_layer: Any) -> bool:
    if container is target_layer:
        return True
    return any(
        _contains_layer(layer, target_layer)
        for layer in getattr(container, "layers", [])
    )


def _build_gradcam_model(tf: Any, model: Any, target_layer: Any) -> Any:
    inputs = tf.keras.Input(shape=tuple(model.input_shape[1:]))
    activations = None
    values = inputs

    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.InputLayer):
            continue
        if layer is target_layer:
            values = layer(values, training=False)
            activations = values
        elif _contains_layer(layer, target_layer):
            feature_model = tf.keras.Model(
                inputs=layer.inputs,
                outputs=[target_layer.output, layer.output],
            )
            activations, values = feature_model(values, training=False)
        else:
            values = layer(values, training=False)

    if activations is None:
        raise LookupError(f"Unable to connect Grad-CAM layer '{target_layer.name}'.")
    return tf.keras.Model(inputs=inputs, outputs=[activations, values])


def explain_image(content: bytes, model_name: str) -> dict[str, Any]:
    with INFERENCE_LOCK:
        return _explain_image(content, model_name)


def _explain_image(content: bytes, model_name: str) -> dict[str, Any]:
    prediction = predict_image(content, model_name)
    model_key = prediction["_model_key"]
    original: Image.Image = prediction["_image"]
    model = load_model(model_key)

    try:
        import tensorflow as tf
    except Exception as exc:
        raise TensorFlowUnavailableError(
            "TensorFlow is unavailable, so Grad-CAM cannot be generated."
        ) from exc

    layer_name = MODEL_SPECS[model_key]["layer"]
    try:
        target_layer = find_layer(model, layer_name)
    except LookupError as exc:
        raise GradCAMError(
            f"Grad-CAM layer '{layer_name}' was not found in the loaded model."
        ) from exc

    try:
        grad_model = _build_gradcam_model(tf, model, target_layer)
        batch = preprocess_image(original, model_key)
        with tf.GradientTape() as tape:
            conv_output, predictions = grad_model(batch, training=False)
            class_index = prediction["predicted_class_index"]
            class_score = predictions[:, class_index]
        gradients = tape.gradient(class_score, conv_output)
        pooled_gradients = tf.reduce_mean(gradients, axis=(0, 1, 2))
        conv_output = conv_output[0]
        heatmap = conv_output @ pooled_gradients[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0)
        maximum = tf.reduce_max(heatmap)
        heatmap = heatmap / (maximum + tf.keras.backend.epsilon())
        heatmap_array = heatmap.numpy()
    except Exception as exc:
        logger.exception("Grad-CAM generation failed")
        raise GradCAMError(
            "Grad-CAM generation failed for the selected model."
        ) from exc

    heatmap_min = float(np.min(heatmap_array))
    heatmap_max = float(np.max(heatmap_array))
    if heatmap_max > heatmap_min:
        normalized = (heatmap_array - heatmap_min) / (heatmap_max - heatmap_min)
    else:
        normalized = np.zeros_like(heatmap_array)
    heatmap_resized = Image.fromarray(np.uint8(normalized * 255), mode="L").resize(
        original.size, Image.Resampling.BILINEAR
    )
    heatmap_uint8 = np.asarray(heatmap_resized)
    heatmap_rgba = np.asarray(_jet_colormap(heatmap_uint8 / 255.0), dtype=np.uint8)
    heatmap_image = Image.fromarray(heatmap_rgba, mode="RGB")

    original_array = np.asarray(original, dtype=np.uint8)
    overlay_array = np.clip(original_array * 0.6 + heatmap_rgba * 0.4, 0, 255).astype(np.uint8)
    overlay_image = Image.fromarray(overlay_array, mode="RGB")

    prediction.pop("_image")
    prediction.pop("_model_key")
    return {
        "prediction": prediction,
        "original_image_base64": image_to_base64(original),
        "heatmap_base64": image_to_base64(heatmap_image),
        "overlay_base64": image_to_base64(overlay_image),
        "gradcam_layer": layer_name,
    }
