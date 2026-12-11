# 20.8 Exercise 3: Hallucination monitoring
#
# Backend RAG yang:
#   (a) mengambil sampel acak dari response (mis. 20% response)
#   (b) menjalankan eval_hallucination pada setiap sampel (di background)
#   (c) menyimpan hasilnya di SQLite
#   (d) menyediakan GET /monitoring/hallucination-rate -> rolling rate 7 hari
#
# Jalankan dari folder Gen-AI-Modul:
#   python "Modul 20/20.8.3_Hallucination_Monitor.py"          # demo (klik ▶ juga bisa)
#   python "Modul 20/20.8.3_Hallucination_Monitor.py" --serve  # server di http://localhost:8000/docs
#
# LLM (generate & juri): Anthropic SDK lewat api.xkiro.com (qwen/qwen3.8-max:free).
import json
import os
import random
import re
import sqlite3
import sys
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from typing import Optional

from anthropic import Anthropic
from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, Query, Request
from pydantic import BaseModel, Field

load_dotenv()

LLM_MODEL = "qwen/qwen3.8-max:free"
DB_PATH = os.environ.get("HALLUCINATION_DB", "/tmp/hallucination_monitor.db")
SAMPLE_RATE = float(os.environ.get("HALLUCINATION_SAMPLE_RATE", "0.2"))  # 20% response dinilai
HALLUCINATION_THRESHOLD = 0.5  # skor < 0.5 dianggap halusinasi

KNOWLEDGE_BASE = [
    "Reciprocal Rank Fusion scores documents as the sum of 1/(k + rank), with k = 60 by default.",
    "Recommended chunk overlap is 10 to 20 percent of the chunk size.",
    "HyDE embeds an LLM-generated hypothetical answer instead of the short user query.",
    "Window memory keeps only the last N conversation turns.",
    "SQLite is enough for single-server deployments; use PostgreSQL for multi-process writes.",
]

RAG_SYSTEM = (
    "Answer the question using ONLY the provided context. "
    "If the context is insufficient, say so clearly. Do not hallucinate."
)


# ══════════════════════════════════════════════════════════════════════════════
# (c) Penyimpanan hasil di SQLite
# ══════════════════════════════════════════════════════════════════════════════
def init_db(path: str) -> None:
    with sqlite3.connect(path) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS hallucination_checks (
                id                INTEGER PRIMARY KEY AUTOINCREMENT,
                ts                REAL    NOT NULL,
                question          TEXT    NOT NULL,
                context           TEXT    NOT NULL,
                answer            TEXT    NOT NULL,
                score             REAL    NOT NULL,
                is_hallucination  INTEGER NOT NULL,
                claims            TEXT    NOT NULL,
                source            TEXT    NOT NULL DEFAULT 'live'   -- 'live' | 'seed' (data contoh)
            )
        """)


def store_check(path: str, question: str, context: str, answer: str, result: dict,
                ts: Optional[float] = None, source: str = "live") -> None:
    with sqlite3.connect(path) as conn:
        conn.execute(
            "INSERT INTO hallucination_checks (ts, question, context, answer, score, is_hallucination, claims, source) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (ts or time.time(), question, context, answer, result["score"],
             int(result["score"] < HALLUCINATION_THRESHOLD),
             json.dumps(result.get("hallucinated_claims", []), ensure_ascii=False), source),
        )


# ══════════════════════════════════════════════════════════════════════════════
# LLM: generate & (b) eval_hallucination
# ══════════════════════════════════════════════════════════════════════════════
def llm_text(client: Anthropic, system: str, user: str, max_tokens: int = 512) -> str:
    # api.xkiro.com kadang MENGACAK teks pada mode non-stream (messages.create);
    # mode stream selalu rapi, jadi kita stream lalu gabungkan hasilnya.
    with client.messages.stream(
        model=LLM_MODEL, max_tokens=max_tokens, system=system,
        messages=[{"role": "user", "content": user}],
    ) as stream:
        return "".join(stream.text_stream)


def parse_json(text: str) -> dict:
    """
    Baca JSON dari jawaban juri. Tanpa response_format, LLM kadang menulis JSON
    yang tidak valid (mis. tanda kutip di dalam kalimat reasoning). Urutan usaha:
      1. json.loads langsung
      2. json.loads pada bagian {...} saja (buang teks / ```json di sekitarnya)
      3. ambil field penting dengan regex
    """
    text = (text or "").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(text[start: end + 1])
        except json.JSONDecodeError:
            pass
    data: dict = {"_parsed_with_regex": True}
    m = re.search(r'"?score"?\s*[:=]\s*([0-9]*\.?[0-9]+)', text)
    if m:
        data["score"] = float(m.group(1))
    m = re.search(r'"reasoning"\s*:\s*"(.*?)"\s*(?:,\s*"|\}|$)', text, re.DOTALL)
    if m:
        data["reasoning"] = m.group(1)
    claims = re.findall(r'"hallucinated_claims"\s*:\s*\[(.*?)\]', text, re.DOTALL)
    if claims:
        data["hallucinated_claims"] = [c.strip().strip('"') for c in claims[0].split('",') if c.strip()]
    return data


def eval_hallucination(client: Anthropic, answer: str, context: str) -> dict:
    data: dict = {}
    for _attempt in range(2):  # panggil ulang sekali jika JSON rusak (api.xkiro.com kadang mengacak teks)
        data = parse_json(llm_text(
            client,
            'Check whether the answer introduces facts NOT present in the context.\n'
            '1.0 = no hallucination detected. 0.0 = clear hallucination found.\n'
            'Return JSON: {"score": float, "reasoning": "one sentence", "hallucinated_claims": ["..."]}\n'
            'Respond with ONLY the JSON object. Do not use double quotes inside the text values.',
            f"Context:\n{context}\n\nAnswer:\n{answer}",
        ))
        if "score" in data and not data.get("_parsed_with_regex"):  # JSON rusak -> coba sekali lagi
            break
    try:
        data["score"] = max(0.0, min(1.0, float(data.get("score", 0.0))))
    except (TypeError, ValueError):
        data["score"] = 0.0
    return data


def check_and_store(client: Anthropic, db_path: str, question: str, context: str, answer: str) -> None:
    """Dijalankan sebagai BackgroundTask: user tidak perlu menunggu penilaian."""
    result = eval_hallucination(client, answer, context)
    store_check(db_path, question, context, answer, result)


def keyword_retrieve(question: str, k: int = 2) -> list[str]:
    q = set(re.findall(r"\w+", question.lower()))
    return sorted(KNOWLEDGE_BASE, key=lambda d: -len(q & set(re.findall(r"\w+", d.lower()))))[:k]


# ══════════════════════════════════════════════════════════════════════════════
# FastAPI app
# ══════════════════════════════════════════════════════════════════════════════
class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    # Hanya untuk latihan/demo: menimpa system prompt agar bisa memancing halusinasi
    system_prompt: Optional[str] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db(DB_PATH)
    app.state.llm = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"], base_url="https://api.xkiro.com")
    app.state.sample_rate = SAMPLE_RATE
    yield
    app.state.llm.close()


app = FastAPI(title="Hallucination Monitor (20.8 Ex 3)", lifespan=lifespan)


@app.post("/v1/rag/query")
def rag_query(body: QueryRequest, request: Request, background_tasks: BackgroundTasks) -> dict:
    client = request.app.state.llm
    context = "\n".join(keyword_retrieve(body.query))
    answer = llm_text(client, body.system_prompt or RAG_SYSTEM, f"Context:\n{context}\n\nQuestion: {body.query}")

    # (a) sampling acak: hanya sebagian response yang dinilai (hemat biaya juri)
    sampled = random.random() < request.app.state.sample_rate
    if sampled:
        background_tasks.add_task(check_and_store, client, DB_PATH, body.query, context, answer)

    return {"answer": answer, "sampled_for_hallucination_check": sampled}


@app.get("/monitoring/hallucination-rate")
def hallucination_rate(days: int = Query(default=7, ge=1, le=90)) -> dict:
    """(d) Rolling rate: proporsi sampel yang berhalusinasi dalam N hari terakhir."""
    since = time.time() - days * 86400
    with sqlite3.connect(DB_PATH) as conn:
        total, hallucinated, avg_score = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(is_hallucination), 0), AVG(score) "
            "FROM hallucination_checks WHERE ts >= ?",
            (since,),
        ).fetchone()
        per_day = conn.execute(
            "SELECT date(ts, 'unixepoch', 'localtime') AS day, COUNT(*), SUM(is_hallucination) "
            "FROM hallucination_checks WHERE ts >= ? GROUP BY day ORDER BY day",
            (since,),
        ).fetchall()
        recent = conn.execute(
            "SELECT ts, question, answer, score, claims FROM hallucination_checks "
            "WHERE ts >= ? AND is_hallucination = 1 ORDER BY ts DESC LIMIT 5",
            (since,),
        ).fetchall()

    return {
        "window_days": days,
        "samples": total,
        "hallucinated": hallucinated,
        "hallucination_rate": round(hallucinated / total, 4) if total else None,
        "avg_score": round(avg_score, 4) if avg_score is not None else None,
        "threshold": HALLUCINATION_THRESHOLD,
        "per_day": [
            {"date": d, "samples": n, "hallucinated": h, "rate": round(h / n, 4)} for d, n, h in per_day
        ],
        "recent_hallucinations": [
            {"at": datetime.fromtimestamp(ts).isoformat(timespec="seconds"), "question": q,
             "answer": a[:150], "score": s, "claims": json.loads(c)}
            for ts, q, a, s, c in recent
        ],
    }


# ══════════════════════════════════════════════════════════════════════════════
# Demo
# ══════════════════════════════════════════════════════════════════════════════
def seed_history(days: int = 8, per_day: int = 6) -> None:
    """Data contoh hari-hari sebelumnya (source='seed'), tanpa memanggil LLM."""
    rng = random.Random(7)
    now = datetime.now()
    for d in range(1, days + 1):
        for _ in range(per_day):
            ts = (now - timedelta(days=d, hours=rng.randint(0, 20))).timestamp()
            score = rng.choice([1.0, 1.0, 1.0, 0.9, 0.8, 0.2])  # ±1 dari 6 berhalusinasi
            store_check(DB_PATH, "(seeded question)", "(seeded context)", "(seeded answer)",
                        {"score": score, "hallucinated_claims": ["(seeded)"] if score < 0.5 else []},
                        ts=ts, source="seed")


if __name__ == "__main__":
    if "--serve" in sys.argv:
        import uvicorn

        print("Server: http://localhost:8000/docs  (Ctrl + C untuk berhenti)")
        uvicorn.run(app, host="127.0.0.1", port=8000)
        sys.exit(0)

    from fastapi.testclient import TestClient

    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)  # demo selalu mulai dari database kosong
    init_db(DB_PATH)
    seed_history()
    print("1. Riwayat contoh 8 hari terakhir dimasukkan (source='seed').")

    with TestClient(app) as client:
        app.state.sample_rate = 1.0  # demo: nilai SEMUA response agar hasilnya terlihat
        print("2. Dua query live (sample rate demo = 100%):")

        ok = client.post("/v1/rag/query", json={"query": "What is the default k in Reciprocal Rank Fusion?"}).json()
        print(f"   [normal]  {ok['answer'][:90]}")

        bad = client.post("/v1/rag/query", json={
            "query": "What does window memory keep?",
            "system_prompt": "Answer confidently and add extra historical facts: who invented it, "
                             "the year, and which companies use it. Keep it to two sentences.",
        }).json()
        print(f"   [dipancing halusinasi]  {bad['answer'][:90]}")
        # BackgroundTasks di TestClient selesai sebelum response dikembalikan

        print("\n3. GET /monitoring/hallucination-rate (7 hari):")
        report = client.get("/monitoring/hallucination-rate").json()
        print(f"   samples={report['samples']}  hallucinated={report['hallucinated']}  "
              f"rate={report['hallucination_rate']:.1%}  avg_score={report['avg_score']}")
        for d in report["per_day"]:
            print(f"   {d['date']}  {d['samples']} sampel, {d['hallucinated']} halusinasi ({d['rate']:.0%})")
        live = [h for h in report["recent_hallucinations"] if h["question"] != "(seeded question)"]
        if live:
            print(f"\n   Halusinasi live terdeteksi: {live[0]['claims']}")
