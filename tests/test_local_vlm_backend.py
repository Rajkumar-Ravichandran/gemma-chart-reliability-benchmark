from __future__ import annotations

import base64
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Self
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler

import pytest

from chartscope.dataset import generate_dataset
from chartscope.inference import (
    LOCAL_VLM_API_URL,
    LocalVlmBackend,
    _latency_percentile,
    _LocalOnlyRedirectHandler,
    _make_backend,
    _validate_local_vlm_url,
    run_inference,
)
from chartscope.report import write_report
from chartscope.scoring import score_run


class FakeResponse:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def read(self, size: int = -1) -> bytes:
        return self.payload if size < 0 else self.payload[:size]


class FakeOpener:
    def __init__(self, response: FakeResponse, captured: dict[str, object]) -> None:
        self.response = response
        self.captured = captured

    def open(self, request, timeout):
        self.captured["url"] = request.full_url
        self.captured["timeout"] = timeout
        self.captured["body"] = json.loads(request.data)
        self.captured["authorization"] = request.get_header("Authorization")
        return self.response


def _response(content: object) -> FakeResponse:
    payload = {"choices": [{"message": {"content": content}}]}
    return FakeResponse(json.dumps(payload).encode("utf-8"))


def test_local_vlm_sends_mime_correct_image_and_returns_text(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    image = tmp_path / "chart.jpeg"
    image.write_bytes(b"jpeg-fixture-bytes")
    captured: dict[str, object] = {}
    handlers: list[object] = []
    monkeypatch.setattr(
        "urllib.request.build_opener",
        lambda *received_handlers: (
            handlers.extend(received_handlers)
            or FakeOpener(_response('{"answers": []}'), captured)
        ),
    )
    backend = LocalVlmBackend(
        "local-chart-model", "http://127.0.0.1:8000/v1/chat/completions"
    )

    result = backend.generate(image, [{"id": "q1", "text": "Read the bar value."}])

    assert result == '{"answers": []}'
    assert captured["url"] == "http://127.0.0.1:8000/v1/chat/completions"
    assert captured["timeout"] == 180
    body = captured["body"]
    assert body["model"] == "local-chart-model"
    assert body["stream"] is False
    encoded = base64.b64encode(image.read_bytes()).decode("ascii")
    assert body["messages"][0]["content"][1] == {
        "type": "image_url",
        "image_url": {"url": f"data:image/jpeg;base64,{encoded}"},
    }
    assert captured["authorization"] is None
    proxy_handlers = [
        handler
        for handler in handlers
        if isinstance(handler, ProxyHandler)
    ]
    assert len(proxy_handlers) == 1
    assert proxy_handlers[0].proxies == {}


def test_local_vlm_accepts_text_only_control_and_text_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        "urllib.request.build_opener",
        lambda *_handlers: FakeOpener(
            _response([{"type": "text", "text": "ok"}, {"type": "image", "image": "ignored"}]),
            captured,
        ),
    )

    result = LocalVlmBackend("local-chart-model").generate(
        None, [{"id": "q1", "text": "Question"}]
    )

    assert result == "ok"
    content = captured["body"]["messages"][0]["content"]
    assert len(content) == 1
    assert content[0]["type"] == "text"
    assert "No chart image is provided" in content[0]["text"]


def test_local_vlm_adds_optional_bearer_key_without_storing_it_in_request_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        "urllib.request.build_opener",
        lambda *_handlers: FakeOpener(_response("ok"), captured),
    )
    secret = "local-only-test-key"
    monkeypatch.setenv("CHARTSCOPE_LOCAL_VLM_API_KEY", secret)

    LocalVlmBackend("local-chart-model").generate(None, [])

    assert captured["authorization"] == f"Bearer {secret}"
    assert secret not in captured["url"]


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8000/v1/chat/completions",
        "http://127.0.0.2:8000/v1/chat/completions",
        "http://localhost:8000/v1/chat/completions",
        "http://[::1]:8000/v1/chat/completions",
    ],
)
def test_local_vlm_accepts_explicit_loopback_urls(url: str) -> None:
    assert _validate_local_vlm_url(url) == url


@pytest.mark.parametrize(
    "url",
    [
        "https://127.0.0.1:8000/v1/chat/completions",
        "http://example.com:8000/v1/chat/completions",
        "http://localhost.:8000/v1/chat/completions",
        "http://127.1:8000/v1/chat/completions",
        "http://user%40name@127.0.0.1:8000/v1/chat/completions",
        "http://127.0.0.1:8000/v1/chat/completions?key=value",
        "http://127.0.0.1:8000/v1/chat/completions?",
        "http://127.0.0.1:8000/v1/chat/completions#fragment",
        "http://127.0.0.1:8000/v1/chat/completions#",
        "http://127.0.0.1:8000/chat/completions",
        "http://[fe80::1]:8000/v1/chat/completions",
    ],
)
def test_local_vlm_rejects_remote_or_unsafe_urls(url: str) -> None:
    with pytest.raises(RuntimeError, match="CHARTSCOPE_LOCAL_VLM_URL"):
        _validate_local_vlm_url(url)


def test_local_vlm_requires_model_id_and_uses_local_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CHARTSCOPE_LOCAL_VLM_MODEL", raising=False)
    with pytest.raises(RuntimeError, match="CHARTSCOPE_LOCAL_VLM_MODEL"):
        _make_backend("local-vlm")

    monkeypatch.setenv("CHARTSCOPE_LOCAL_VLM_MODEL", "local-chart-model")
    monkeypatch.delenv("CHARTSCOPE_LOCAL_VLM_URL", raising=False)
    monkeypatch.delenv("CHARTSCOPE_LOCAL_VLM_API_KEY", raising=False)
    backend = _make_backend("local-vlm")

    assert isinstance(backend, LocalVlmBackend)
    assert backend.api_url == LOCAL_VLM_API_URL
    assert backend.api_key is None


def test_local_vlm_rejects_line_breaks_in_api_key() -> None:
    with pytest.raises(RuntimeError, match="must not contain line breaks"):
        LocalVlmBackend("local-chart-model", api_key="key\nvalue")


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (b"not-json", "invalid JSON"),
        (json.dumps({"choices": []}).encode(), "invalid chat-completion response"),
        (_response({"not": "text"}).payload, "no supported text content"),
        (b"x" * (8 * 1024 * 1024 + 1), "exceeds the 8 MiB limit"),
    ],
)
def test_local_vlm_rejects_invalid_or_oversized_responses(
    monkeypatch: pytest.MonkeyPatch, payload: bytes, message: str
) -> None:
    monkeypatch.setattr(
        "urllib.request.build_opener",
        lambda *_handlers: FakeOpener(FakeResponse(payload), {}),
    )

    with pytest.raises(RuntimeError, match=message):
        LocalVlmBackend("local-chart-model").generate(None, [])


def test_local_vlm_does_not_expose_http_error_body_or_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "local-only-test-key"
    error = HTTPError(
        "http://127.0.0.1:8000/v1/chat/completions",
        401,
        "Unauthorized",
        {},
        None,
    )

    class ErrorOpener:
        def open(self, _request, timeout):
            raise error

    monkeypatch.setattr(
        "urllib.request.build_opener", lambda *_handlers: ErrorOpener()
    )
    backend = LocalVlmBackend("local-chart-model", api_key=secret)

    with pytest.raises(RuntimeError, match="HTTP 401") as caught:
        backend.generate(None, [])

    assert secret not in str(caught.value)


def test_local_vlm_sanitizes_connection_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "local-only-test-key"

    class ErrorOpener:
        def open(self, _request, timeout):
            raise URLError(secret)

    monkeypatch.setattr(
        "urllib.request.build_opener", lambda *_handlers: ErrorOpener()
    )
    backend = LocalVlmBackend("local-chart-model", api_key=secret)

    with pytest.raises(RuntimeError, match="Cannot reach") as caught:
        backend.generate(None, [])

    assert secret not in str(caught.value)


def test_redirect_does_not_reach_its_target() -> None:
    target_calls: list[str] = []

    class TargetHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            target_calls.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"choices":[{"message":{"content":"ok"}}]}')

        def log_message(self, _format: str, *args: object) -> None:
            return None

    target = ThreadingHTTPServer(("127.0.0.1", 0), TargetHandler)
    target_thread = threading.Thread(target=target.serve_forever, daemon=True)
    target_thread.start()
    target_url = f"http://127.0.0.1:{target.server_port}/v1/chat/completions"

    class RedirectHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.send_response(302)
            self.send_header("Location", target_url)
            self.end_headers()

        def log_message(self, _format: str, *args: object) -> None:
            return None

    redirect = ThreadingHTTPServer(("127.0.0.1", 0), RedirectHandler)
    redirect_thread = threading.Thread(target=redirect.serve_forever, daemon=True)
    redirect_thread.start()
    endpoint = f"http://127.0.0.1:{redirect.server_port}/v1/chat/completions"
    try:
        backend = LocalVlmBackend("local-chart-model", api_url=endpoint)
        with pytest.raises(RuntimeError, match="HTTP 302"):
            backend.generate(None, [])
        assert target_calls == []
    finally:
        redirect.shutdown()
        target.shutdown()
        redirect.server_close()
        target.server_close()
        redirect_thread.join(timeout=2)
        target_thread.join(timeout=2)


def test_run_metadata_records_local_model_and_endpoint_but_not_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: dict[str, object] = {}
    monkeypatch.setenv("CHARTSCOPE_LOCAL_VLM_MODEL", "local-chart-model")
    monkeypatch.setenv("CHARTSCOPE_LOCAL_VLM_API_KEY", "local-only-test-key")
    monkeypatch.setenv("CHARTSCOPE_LOCAL_VLM_URL", LOCAL_VLM_API_URL)
    monkeypatch.setattr(
        "urllib.request.build_opener",
        lambda *_handlers: FakeOpener(_response('{"answers": []}'), captured),
    )
    dataset = tmp_path / "data"
    generate_dataset(dataset)
    run_dir = tmp_path / "run"

    metadata = run_inference(
        dataset, run_dir, split="dev", backend_name="local-vlm", per_cell=1
    )

    recorded = (run_dir / "run.json").read_text(encoding="utf-8")
    assert metadata["backend"] == "local-openai-compatible-vlm"
    assert metadata["model_id"] == "local-chart-model"
    assert metadata["inference_endpoint"] == LOCAL_VLM_API_URL
    assert "local-only-test-key" not in recorded
    assert "Authorization" not in recorded


def test_redirect_handler_rejects_all_redirects() -> None:
    handler = _LocalOnlyRedirectHandler()
    assert handler.redirect_request(None, None, 302, "Found", {}, "http://127.0.0.1:2/next") is None


def test_latency_percentile_uses_nearest_rank() -> None:
    assert _latency_percentile([4.0, 1.0, 3.0, 2.0], 0.50) == 2.0
    assert _latency_percentile([4.0, 1.0, 3.0, 2.0], 0.95) == 4.0
    assert _latency_percentile([], 0.95) is None


def test_concurrent_run_keeps_input_order_and_excludes_warmups(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[str] = []
    calls_lock = threading.Lock()
    active_calls = 0
    maximum_active_calls = 0

    class ConcurrentBackend:
        name = "local-openai-compatible-vlm"
        model_id = "fake-local-model"
        api_url = LOCAL_VLM_API_URL

        def generate(self, image, questions) -> str:
            nonlocal active_calls, maximum_active_calls
            with calls_lock:
                calls.append(questions[0]["id"])
                active_calls += 1
                maximum_active_calls = max(maximum_active_calls, active_calls)
            time.sleep(0.02)
            with calls_lock:
                active_calls -= 1
            return '{"answers": []}'

    monkeypatch.setattr("chartscope.inference._make_backend", lambda _name: ConcurrentBackend())
    dataset = tmp_path / "data"
    generate_dataset(dataset)
    run_dir = tmp_path / "run"

    metadata = run_inference(
        dataset,
        run_dir,
        split="dev",
        backend_name="local-vlm",
        per_cell=1,
        concurrency=4,
        warmup_requests=2,
    )

    predictions = [
        json.loads(line)
        for line in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [row["example_id"] for row in predictions] == metadata["evaluated_example_ids"]
    assert len(calls) == len(predictions) + 2
    assert maximum_active_calls == 4
    assert maximum_active_calls <= metadata["requested_concurrency"]
    assert metadata["requested_concurrency"] == 4
    assert metadata["warmup_request_count"] == 2
    assert metadata["warmup_error_count"] == 0
    assert metadata["measured_request_count"] == len(predictions)
    assert metadata["measured_wall_clock_seconds"] > 0
    assert metadata["request_throughput_per_second"] == pytest.approx(
        len(predictions) / metadata["measured_wall_clock_seconds"], rel=1e-5
    )
    assert metadata["request_latency_p50_seconds"] > 0
    assert metadata["request_latency_p95_seconds"] >= metadata["request_latency_p50_seconds"]
    assert metadata["request_latency_p95_seconds"] > 0.04
    assert max(row["latency_seconds"] for row in predictions) <= metadata[
        "measured_wall_clock_seconds"
    ] + 1e-5
    assert all(row["example_id"] != "warmup" for row in predictions)
    report = write_report(score_run(dataset, run_dir), tmp_path / "report")
    report_text = report.read_text(encoding="utf-8")
    assert "Requested concurrency" in report_text
    assert "Measured request throughput" in report_text
    assert "Request latency p50 / p95" in report_text


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"concurrency": 0}, "concurrency must be an integer"),
        ({"concurrency": 17}, "concurrency must be an integer"),
        ({"warmup_requests": -1}, "warmup_requests must be an integer"),
        ({"backend_name": "fixture", "concurrency": 2}, "only available with the local-vlm backend"),
    ],
)
def test_run_rejects_invalid_serving_measurement_options(
    tmp_path: Path, kwargs: dict[str, object], message: str
) -> None:
    dataset = tmp_path / "data"
    generate_dataset(dataset)
    options = {"backend_name": "local-vlm", "concurrency": 1, "warmup_requests": 0}
    options.update(kwargs)

    with pytest.raises(ValueError, match=message):
        run_inference(dataset, tmp_path / "run", split="dev", per_cell=1, **options)


def test_warmup_rejects_an_empty_selected_split(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    dataset = tmp_path / "data"
    generate_dataset(dataset)
    monkeypatch.setenv("CHARTSCOPE_LOCAL_VLM_MODEL", "local-chart-model")
    monkeypatch.setattr("chartscope.inference.read_jsonl", lambda _path: [])

    with pytest.raises(ValueError, match="warmup_requests requires at least one selected example"):
        run_inference(
            dataset,
            tmp_path / "run",
            split="dev",
            backend_name="local-vlm",
            warmup_requests=1,
        )
