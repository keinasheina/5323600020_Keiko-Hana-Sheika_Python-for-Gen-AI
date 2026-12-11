# src/middleware/logging.py - Request logging + 19.7 background task logging
import logging
import sqlite3
import time

from src.config import settings

log = logging.getLogger("ai_backend")


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(name)s - %(message)s",
    )


def log_to_db(session_id: str, query: str, response: str, tokens: int, latency_ms: float) -> None:
    """
    Write interaction log to SQLite.
    Dipanggil lewat BackgroundTasks: dijalankan SETELAH response dikirim ke
    client, jadi tidak menambah waktu tunggu user.
    """
    conn = sqlite3.connect(settings.interactions_db)
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS logs "
            "(session_id TEXT, query TEXT, response TEXT, tokens INT, latency_ms REAL, ts REAL)"
        )
        conn.execute(
            "INSERT INTO logs VALUES (?,?,?,?,?,?)",
            (session_id, query, response[:500], tokens, latency_ms, time.time()),
        )
        conn.commit()
    finally:
        conn.close()


def read_logs(limit: int = 10) -> list[dict]:
    """Helper untuk melihat isi log (dipakai di test / debugging)."""
    conn = sqlite3.connect(settings.interactions_db)
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS logs "
            "(session_id TEXT, query TEXT, response TEXT, tokens INT, latency_ms REAL, ts REAL)"
        )
        rows = conn.execute(
            "SELECT session_id, query, response, tokens, latency_ms FROM logs ORDER BY ts DESC LIMIT ?",
            (limit,),
        ).fetchall()
    finally:
        conn.close()
    return [
        {"session_id": r[0], "query": r[1], "response": r[2], "tokens": r[3], "latency_ms": r[4]}
        for r in rows
    ]
