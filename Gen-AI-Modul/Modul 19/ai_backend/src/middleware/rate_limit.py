# src/middleware/rate_limit.py - 19.7 Rate limiting
import asyncio
import time
from collections import defaultdict

from fastapi import Depends, HTTPException

from src.config import settings
from src.middleware.auth import verify_api_key


class RateLimiter:
    """
    Sliding-window rate limiter keyed by API key or IP.
    Aman untuk banyak request bersamaan karena memakai asyncio.Lock.
    """

    def __init__(self, requests_per_minute: int = 60):
        self.rpm = requests_per_minute
        self._buckets: dict[str, list[float]] = defaultdict(list)
        self._lock = asyncio.Lock()

    async def check(self, key: str) -> None:
        async with self._lock:
            now = time.time()
            window = now - 60.0
            self._buckets[key] = [t for t in self._buckets[key] if t > window]

            if len(self._buckets[key]) >= self.rpm:
                oldest = self._buckets[key][0]
                retry_in = round(60.0 - (now - oldest), 1)
                raise HTTPException(
                    status_code=429,
                    detail=f"Rate limit exceeded. Retry after {retry_in}s.",
                    headers={"Retry-After": str(retry_in)},
                )

            self._buckets[key].append(now)

    def reset(self) -> None:
        self._buckets.clear()


# Attach to app and use as dependency
rate_limiter = RateLimiter(requests_per_minute=settings.rate_limit_rpm)


async def rate_limit_dep(api_key: str = Depends(verify_api_key)) -> str:
    """Dependency gabungan: cek API key dulu, lalu cek batas request per menit."""
    await rate_limiter.check(api_key)
    return api_key
