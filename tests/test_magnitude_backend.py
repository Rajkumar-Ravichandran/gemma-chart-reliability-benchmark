from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Self

import pytest

from chartscope.inference import (
    MAGNITUDE_API_URL,
    MagnitudeBackend,
    _LocalOnlyRedirectHandler,
    _make_backend,
)


class FakeResponse:
    def __init__(self, payload: dict) -> None:
        self.payload = json.dumps(payload).encode()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def read(self) -> bytes:
        return self.payload


class FakeOpener:
    def __init__(self, response: FakeResponse, captured: dict[str, object]) -> None:
        self.response = response
        self.captured = captured

    def open(self, request, timeout):
        self.captured["url"] = request.full_url
        self.captured["timeout"] = timeout
        self.captured["body"] = json.loads(request.data)
        return self.response


def test_magnitude_sends_png_as_data_url_and_returns_text(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    image = tmp_path / "chart.png"
    image.write_bytes(b"png-fixture-bytes")
    captured: dict[str, object] = {}

    response = FakeResponse({"choices": [{"message": {"content": "{\"answers\": []}"}}]})
    monkeypatch.setattr(
        "urllib.request.build_opener",
        lambda *_handlers: FakeOpener(response, captured),
    )
    backend = MagnitudeBackend("local-gemma-vision")

    result = backend.generate(image, [{"id": "q1", "text": "Read the bar value."}])

    assert result == '{"answers": []}'
    assert captured["url"] == MAGNITUDE_API_URL
    body = captured["body"]
    assert body["model"] == "local-gemma-vision"
    assert body["stream"] is False
    assert body["messages"][0]["content"][1] == {
        "type": "image_url",
        "image_url": {
            "url": "data:image/png;base64," + base64.b64encode(image.read_bytes()).decode()
        },
    }


def test_magnitude_accepts_text_only_control(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = {}

    response = FakeResponse({
        "choices": [{"message": {"content": [{"type": "text", "text": "ok"}]}}]
    })
    monkeypatch.setattr(
        "urllib.request.build_opener",
        lambda *_handlers: FakeOpener(response, captured),
    )
    backend = MagnitudeBackend("local-model")

    assert backend.generate(None, [{"id": "q1", "text": "Question"}]) == "ok"
    content = captured["body"]["messages"][0]["content"]
    assert len(content) == 1
    assert content[0]["type"] == "text"
    assert "No chart image is provided" in content[0]["text"]


def test_magnitude_requires_an_exact_model_id(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CHARTSCOPE_MAGNITUDE_MODEL", raising=False)
    with pytest.raises(RuntimeError, match="CHARTSCOPE_MAGNITUDE_MODEL"):
        _make_backend("magnitude")


def test_magnitude_rejects_malformed_response(monkeypatch: pytest.MonkeyPatch) -> None:
    response = FakeResponse({"choices": []})
    monkeypatch.setattr(
        "urllib.request.build_opener",
        lambda *_handlers: FakeOpener(response, {}),
    )
    with pytest.raises(RuntimeError, match="invalid chat-completion response"):
        MagnitudeBackend("local-model").generate(None, [])


def test_local_server_redirects_are_rejected() -> None:
    handler = _LocalOnlyRedirectHandler()
    assert handler.redirect_request(None, None, 302, "Found", {}, "https://example.com") is None
