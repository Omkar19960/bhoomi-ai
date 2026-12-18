from typing import Any

import requests


def _get_json(api_base_url: str, path: str) -> dict[str, Any]:
    response = requests.get(
        f"{api_base_url.rstrip('/')}{path}",
        timeout=5,
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError(f"{path} returned an invalid response.")
    return payload


def get_backend_health(
    api_base_url: str,
) -> tuple[dict[str, Any] | None, str | None]:
    try:
        payload = _get_json(api_base_url, "/health")
    except (requests.RequestException, ValueError) as exc:
        return None, str(exc)

    if payload.get("status") != "ok":
        return None, "The backend health response did not report status 'ok'."
    return payload, None


def get_model_status(
    api_base_url: str,
) -> tuple[dict[str, Any] | None, str | None]:
    try:
        payload = _get_json(api_base_url, "/api/v1/crop-health/status")
    except (requests.RequestException, ValueError) as exc:
        return None, str(exc)

    if not isinstance(payload.get("tensorflow_available"), bool):
        return None, "The model status response is missing TensorFlow availability."

    models = payload.get("models")
    if not isinstance(models, dict):
        return None, "The model status response is missing model details."

    for model_key in ("cnn", "efficientnet"):
        model = models.get(model_key)
        if (
            not isinstance(model, dict)
            or not isinstance(model.get("available"), bool)
            or not isinstance(model.get("loaded"), bool)
        ):
            return None, f"The model status response for '{model_key}' is invalid."

    return payload, None
