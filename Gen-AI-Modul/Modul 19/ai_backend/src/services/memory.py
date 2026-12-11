# src/services/memory.py - 19.10 Exercise 2: Session memory service
#
# Menyimpan riwayat percakapan per session_id di SQLite, supaya:
#   - endpoint chat bisa melanjutkan percakapan (client cukup kirim pesan baru)
#   - riwayat tetap ada walau server di-restart
#   - GET /v1/sessions/{session_id} bisa menampilkan seluruh riwayat
import sqlite3
import time
from typing import Optional


class SessionMemory:
    def __init__(self, db_path: str, max_messages: int = 200):
        self.db_path = db_path
        self.max_messages = max_messages  # batas riwayat per sesi (pesan terlama dihapus)
        with self._connect() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS session_messages (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id  TEXT NOT NULL,
                    role        TEXT NOT NULL,
                    content     TEXT NOT NULL,
                    timestamp   REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_session_messages
                    ON session_messages (session_id, id);
            """)

    def _connect(self) -> sqlite3.Connection:
        # Koneksi baru per operasi: aman dipakai dari banyak request/thread
        return sqlite3.connect(self.db_path)

    def append(self, session_id: str, messages: list[dict]) -> None:
        """Simpan beberapa pesan sekaligus (urutan dipertahankan)."""
        now = time.time()
        with self._connect() as conn:
            conn.executemany(
                "INSERT INTO session_messages (session_id, role, content, timestamp) VALUES (?,?,?,?)",
                [(session_id, m["role"], m["content"], now) for m in messages],
            )
            # Pangkas pesan terlama jika melebihi batas
            conn.execute(
                """DELETE FROM session_messages
                   WHERE session_id = ? AND id NOT IN (
                       SELECT id FROM session_messages WHERE session_id = ?
                       ORDER BY id DESC LIMIT ?
                   )""",
                (session_id, session_id, self.max_messages),
            )

    def get_history(self, session_id: str, limit: Optional[int] = None) -> list[dict]:
        """Riwayat lengkap (atau `limit` pesan terakhir), urut dari yang terlama."""
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT role, content, timestamp FROM session_messages
                   WHERE session_id = ? ORDER BY id DESC LIMIT ?""",
                (session_id, limit or self.max_messages),
            ).fetchall()
        return [{"role": r[0], "content": r[1], "timestamp": r[2]} for r in reversed(rows)]

    def delete(self, session_id: str) -> int:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM session_messages WHERE session_id = ?", (session_id,))
            return cur.rowcount
