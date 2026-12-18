from typing import Any

from frontend import backend_status


class FakeResponse:
    def __init__(self, payload: Any) -> None:
        self.payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> Any:
        return self.payload


def test_backend_health_uses_health_endpoint(monkeypatch) -> None:
    calls: list[tuple[str, int]] = []

    def fake_get(url: str, timeout: int) -> FakeResponse:
        calls.append((url, timeout))
        return FakeResponse({"status": "ok"})

    monkeypatch.setattr(backend_status.requests, "get", fake_get)

    health, error = backend_status.get_backend_health("http://127.0.0.1:8000/")

    assert health == {"status": "ok"}
    assert error is None
    assert calls == [("http://127.0.0.1:8000/health", 5)]


def test_model_status_validates_loaded_separately_from_file_availability(
    monkeypatch,
) -> None:
    payload = {
        "tensorflow_available": True,
        "tensorflow_version": "2.21.0",
        "models": {
            "cnn": {"available": True, "loaded": False},
            "efficientnet": {"available": True, "loaded": True},
        },
    }
    monkeypatch.setattr(
        backend_status.requests,
        "get",
        lambda url, timeout: FakeResponse(payload),
    )

    status, error = backend_status.get_model_status("http://127.0.0.1:8000")

    assert error is None
    assert status is not None
    assert status["models"]["cnn"]["available"] is True
    assert status["models"]["cnn"]["loaded"] is False
    assert status["models"]["efficientnet"]["loaded"] is True


def test_model_status_rejects_missing_model_state(monkeypatch) -> None:
    monkeypatch.setattr(
        backend_status.requests,
        "get",
        lambda url, timeout: FakeResponse(
            {
                "tensorflow_available": True,
                "models": {"cnn": {"available": True}},
            }
        ),
    )

    status, error = backend_status.get_model_status("http://127.0.0.1:8000")

    assert status is None
    assert error == "The model status response for 'cnn' is invalid."


def test_health_failure_does_not_change_model_status(monkeypatch) -> None:
    def fake_get(url: str, timeout: int) -> FakeResponse:
        if url.endswith("/health"):
            raise backend_status.requests.ConnectionError("backend unavailable")
        return FakeResponse(
            {
                "tensorflow_available": False,
                "models": {
                    "cnn": {"available": True, "loaded": False},
                    "efficientnet": {"available": True, "loaded": False},
                },
            }
        )

    monkeypatch.setattr(backend_status.requests, "get", fake_get)

    health, health_error = backend_status.get_backend_health(
        "http://127.0.0.1:8000"
    )
    status, status_error = backend_status.get_model_status(
        "http://127.0.0.1:8000"
    )

    assert health is None
    assert health_error == "backend unavailable"
    assert status is not None
    assert status_error is None
