# tests/conftest.py - fixture bersama untuk semua test
#
# Panggilan ke Anthropic (chat) dan OpenRouter (embedding) di-"mock"
# (diganti tiruan) agar test:
#   - cepat dan gratis (tidak memakai kredit API)
#   - hasilnya selalu sama (deterministic)
import os
import tempfile
from types import SimpleNamespace
from unittest.mock import AsyncMock

from dotenv import load_dotenv

# Harus di-set SEBELUM src di-import, karena settings dibaca saat import.
# .env dibaca dulu supaya test live (RUN_LIVE_TESTS=1) memakai key asli.
load_dotenv()
_tmp = tempfile.mkdtemp()
os.environ["INTERACTIONS_DB"] = os.path.join(_tmp, "interactions_test.db")
os.environ["SESSIONS_DB"] = os.path.join(_tmp, "sessions_test.db")
os.environ.setdefault("OPENROUTER_API_KEY", "test-key")
os.environ.setdefault("ANTHROPIC_API_KEY", "test-key")

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from src.main import app  # noqa: E402
from src.middleware.rate_limit import rate_limiter  # noqa: E402

API_HEADERS = {"X-API-Key": "dev-key-123"}


def fake_embedding(text: str) -> list[float]:
    """Embedding tiruan 8 dimensi: kata kunci tertentu -> dimensi tertentu."""
    keywords = ["rag", "chunk", "vector", "fastapi", "stream", "token", "memory", "python"]
    t = text.lower()
    vec = [1.0 if k in t else 0.0 for k in keywords]
    return vec if any(vec) else [0.1] * len(keywords)


class FakeAnthropicStream:
    """Tiruan `async with client.messages.stream(...) as stream`."""

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    @property
    def text_stream(self):
        async def gen():
            for word in ["Hello", " from", " the", " stream"]:
                yield word
        return gen()

    async def get_final_message(self):
        return SimpleNamespace(usage=SimpleNamespace(input_tokens=10, output_tokens=4))


@pytest.fixture
def client(monkeypatch):
    rate_limiter.reset()
    with TestClient(app) as c:  # "with" menjalankan lifespan (startup/shutdown)
        anthropic_client = app.state.anthropic
        openai_client = app.state.openai

        # Mock Anthropic: messages.create (non-stream).
        # Parameter dibuat eksplisit (bukan **kwargs) agar test GAGAL jika kode
        # mengirim parameter yang tidak didukung SDK, misalnya `temperature`.
        async def fake_create(*, model, max_tokens, messages, system=None):
            last = messages[-1]["content"]
            return SimpleNamespace(
                content=[SimpleNamespace(type="text", text=f"Echo: {last[:40]}")],
                usage=SimpleNamespace(input_tokens=12, output_tokens=5),
            )

        def fake_stream(*, model, max_tokens, messages, system=None):
            return FakeAnthropicStream()

        # Mock OpenRouter: embeddings.create
        async def fake_embed(model, input):
            return SimpleNamespace(
                data=[SimpleNamespace(index=i, embedding=fake_embedding(t)) for i, t in enumerate(input)]
            )

        monkeypatch.setattr(anthropic_client.messages, "create", fake_create)
        monkeypatch.setattr(anthropic_client.messages, "stream", fake_stream)
        monkeypatch.setattr(anthropic_client.models, "list", AsyncMock(return_value=[]))
        monkeypatch.setattr(openai_client.embeddings, "create", fake_embed)
        monkeypatch.setattr(openai_client.models, "list", AsyncMock(return_value=[]))
        yield c


@pytest.fixture
def live_client():
    """Client TANPA mock: memanggil API sungguhan (memakai kredit)."""
    if os.environ.get("RUN_LIVE_TESTS") != "1":
        pytest.skip("Test live dilewati. Jalankan dengan RUN_LIVE_TESTS=1 pytest -v")
    rate_limiter.reset()
    with TestClient(app) as c:
        yield c
