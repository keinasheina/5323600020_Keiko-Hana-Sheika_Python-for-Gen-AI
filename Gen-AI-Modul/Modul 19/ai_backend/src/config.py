# src/config.py - Settings from environment
#
# Semua konfigurasi dibaca dari environment variable (file .env di folder
# Gen-AI-Modul ikut terbaca karena load_dotenv mencari ke folder induk).
import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()

# Model yang boleh dipakai client (divalidasi di models/requests.py).
# Chat & generate RAG memakai Anthropic SDK (seperti buku) lewat api.xkiro.com.
# Tambahkan model lain dengan env ALLOWED_MODELS="model1,model2".
DEFAULT_MODEL = os.environ.get("DEFAULT_MODEL", "qwen/qwen3.8-max:free")
ALLOWED_MODELS = {
    m.strip()
    for m in os.environ.get("ALLOWED_MODELS", DEFAULT_MODEL).split(",")
    if m.strip()
} | {DEFAULT_MODEL}


def _split(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


@dataclass(frozen=True)
class Settings:
    # Anthropic SDK -> chat & generate (di buku: AsyncAnthropic)
    anthropic_api_key: str = os.environ.get("ANTHROPIC_API_KEY", "")
    anthropic_base_url: str = os.environ.get("ANTHROPIC_BASE_URL", "https://api.xkiro.com")
    default_model: str = DEFAULT_MODEL

    # OpenAI SDK lewat OpenRouter -> embedding (di buku: AsyncOpenAI)
    openrouter_api_key: str = os.environ.get("OPENROUTER_API_KEY", "")
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    embed_model: str = os.environ.get("EMBED_MODEL", "text-embedding-3-small")

    # API key untuk client backend ini (BUKAN key OpenRouter). Pisahkan dengan koma.
    api_keys: list[str] = field(default_factory=lambda: _split(os.environ.get("API_KEYS", "dev-key-123")))
    allowed_origins: list[str] = field(default_factory=lambda: _split(os.environ.get("ALLOWED_ORIGINS", "*")))

    rate_limit_rpm: int = int(os.environ.get("RATE_LIMIT_RPM", "60"))
    interactions_db: str = os.environ.get("INTERACTIONS_DB", "/tmp/interactions.db")
    # 19.10 Exercise 2: riwayat chat per session_id
    sessions_db: str = os.environ.get("SESSIONS_DB", "/tmp/sessions.db")
    session_context_messages: int = int(os.environ.get("SESSION_CONTEXT_MESSAGES", "20"))
    app_version: str = os.environ.get("APP_VERSION", "1.0.0")


settings = Settings()
