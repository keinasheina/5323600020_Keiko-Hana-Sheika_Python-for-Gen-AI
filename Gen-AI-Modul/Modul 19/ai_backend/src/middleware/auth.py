# src/middleware/auth.py - API key verification
#
# Client wajib mengirim header:  X-API-Key: dev-key-123
# Daftar key yang valid diambil dari env API_KEYS (default "dev-key-123").
from fastapi import HTTPException, Security
from fastapi.security import APIKeyHeader

from src.config import settings

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=True)


async def verify_api_key(api_key: str = Security(api_key_header)) -> str:
    if api_key not in set(settings.api_keys):
        raise HTTPException(status_code=401, detail="Invalid API key")
    return api_key
