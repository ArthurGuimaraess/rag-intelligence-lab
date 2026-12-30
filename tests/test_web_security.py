"""Exercise the local FastAPI app through ASGI without a network or httpx."""

import asyncio
import json
from http import HTTPStatus
from unittest.mock import patch

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("jinja2")

from raglab.interface.web import app


def request(path, *, host="localhost", payload=None):
    body = json.dumps(payload).encode() if payload is not None else b""
    messages = []
    delivered = False

    async def receive():
        nonlocal delivered
        if not delivered:
            delivered = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message):
        messages.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "scheme": "http",
        "method": "POST" if payload is not None else "GET",
        "path": path,
        "raw_path": path.encode(),
        "root_path": "",
        "query_string": b"",
        "headers": [
            (b"host", host.encode()),
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
        ],
        "client": ("127.0.0.1", 12345),
        "server": (host, 80),
    }
    asyncio.run(app(scope, receive, send))
    start = next(m for m in messages if m["type"] == "http.response.start")
    content = b"".join(m.get("body", b"") for m in messages if m["type"] == "http.response.body")
    return start["status"], content


def test_api_rejects_invalid_requests_before_pipeline():
    with patch("raglab.interface.web.get_pipeline") as pipeline:
        for endpoint, payload in (
            ("/api/query", {"question": "q", "top_k": -1}),
            ("/api/query", {"question": "q", "method": "alien"}),
            ("/api/compare", {"query": "", "top_k": 2}),
        ):
            status, _ = request(endpoint, payload=payload)
            assert status == HTTPStatus.UNPROCESSABLE_ENTITY
        pipeline.assert_not_called()


def test_web_template_is_served():
    status, content = request("/")
    assert status == HTTPStatus.OK
    assert b"RAG Intelligence Lab" in content


def test_untrusted_host_is_rejected():
    status, _ = request("/health", host="example.invalid")
    assert status == HTTPStatus.BAD_REQUEST


def test_query_route_preserves_literal_evidence_text():
    literal = "<img src=x onerror=alert(1)>"
    with patch("raglab.interface.web.get_pipeline") as pipeline:
        pipeline.return_value.query.return_value = {"answer": literal, "citations": []}
        status, content = request("/api/query", payload={"question": "example"})
    assert status == HTTPStatus.OK
    assert json.loads(content)["answer"] == literal
