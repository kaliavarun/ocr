"""Unit tests for the OpenAI-compatible API backend."""

import io
from typing import ClassVar

from PIL import Image

from src.llm.openai_backend import DEFAULT_BASE_URL, APIConfig, OpenAICompatBackend


def test_api_config_defaults_and_validation():
    cfg = APIConfig()
    assert cfg.base_url == DEFAULT_BASE_URL
    assert cfg.model == "gpt-4o-mini"
    assert cfg.is_configured()

    empty = APIConfig(base_url="", model="")
    assert not empty.is_configured()


def test_unconfigured_backend_raises():
    backend = OpenAICompatBackend(APIConfig(base_url="", model=""))
    try:
        backend.process_text("hello", "format as json")
        assert False, "expected RuntimeError"
    except RuntimeError as exc:
        assert "not configured" in str(exc)


def test_process_text_builds_request_with_mocked_client(monkeypatch):
    calls = {}

    class FakeMessage:
        content = "formatted output"

    class FakeChoice:
        message = FakeMessage()

    class FakeResponse:
        choices: ClassVar = [FakeChoice()]

    class FakeCompletions:
        def create(self, **kwargs):
            calls.update(kwargs)
            return FakeResponse()

    class FakeChat:
        completions = FakeCompletions()

    class FakeClient:
        def __init__(self, **kwargs):
            calls["client_kwargs"] = kwargs
            self.chat = FakeChat()

    monkeypatch.setattr("openai.OpenAI", FakeClient)

    backend = OpenAICompatBackend()
    result = backend.process_text("invoice text", "extract total as JSON")

    assert result == "formatted output"
    assert calls["model"] == "gpt-4o-mini"
    assert calls["messages"][1]["content"].startswith("## OCR Text")
    assert calls["messages"][0]["role"] == "system"


def test_process_with_image_resizes_and_embeds_data_url(monkeypatch):
    calls = {}

    class FakeMessage:
        content = "vision result"

    class FakeChoice:
        message = FakeMessage()

    class FakeResponse:
        choices: ClassVar = [FakeChoice()]

    class FakeCompletions:
        def create(self, **kwargs):
            calls.update(kwargs)
            return FakeResponse()

    class FakeClient:
        def __init__(self, **kwargs):
            self.chat = type("Chat", (), {"completions": FakeCompletions()})()

    monkeypatch.setattr("openai.OpenAI", FakeClient)

    backend = OpenAICompatBackend()
    large = Image.new("RGB", (4000, 2000), "white")
    result = backend.process_with_image(large, "ocr", "describe")

    assert result == "vision result"
    parts = calls["messages"][1]["content"]
    image_url = parts[1]["image_url"]["url"]
    assert image_url.startswith("data:image/png;base64,")
    assert calls["messages"][0]["content"]  # vision system prompt present


def test_process_text_client_reuse(monkeypatch):
    instances = []

    class FakeMessage:
        content = "ok"

    class FakeCompletions:
        def create(self, **kwargs):
            return type("R", (), {"choices": [type("C", (), {"message": FakeMessage()})()]})()

    class FakeClient:
        def __init__(self, **kwargs):
            instances.append(self)
            self.chat = type("Chat", (), {"completions": FakeCompletions()})()

    monkeypatch.setattr("openai.OpenAI", FakeClient)

    backend = OpenAICompatBackend()
    backend.process_text("a", "x")
    backend.process_text("b", "y")
    assert len(instances) == 1

    backend.configure(APIConfig(base_url="http://localhost:9999/v1"))
    backend.process_text("c", "z")
    assert len(instances) == 2


def test_keyless_local_endpoint_uses_placeholder_key(monkeypatch):
    captured = {}

    class FakeMessage:
        content = "ok"

    class FakeCompletions:
        def create(self, **kwargs):
            return type("R", (), {"choices": [type("C", (), {"message": FakeMessage()})()]})()

    class FakeClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.chat = type("Chat", (), {"completions": FakeCompletions()})()

    monkeypatch.setattr("openai.OpenAI", FakeClient)

    backend = OpenAICompatBackend(
        APIConfig(api_key="", base_url="http://localhost:1234/v1", model="local-model")
    )
    backend.process_text("hello", "format as json")

    assert captured["api_key"] == "not-needed"
    assert captured["base_url"] == "http://localhost:1234/v1"


def test_data_url_roundtrip():
    from src.llm.openai_backend import _to_data_url

    img = Image.new("RGB", (8, 8), "red")
    data_url = _to_data_url(img)
    assert data_url.startswith("data:image/png;base64,")

    import base64
    raw = base64.b64decode(data_url.split(",", 1)[1])
    decoded = Image.open(io.BytesIO(raw))
    assert decoded.size == (8, 8)