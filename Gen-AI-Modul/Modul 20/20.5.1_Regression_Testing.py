# 20.5 Automated Regression Testing (butuh OPENROUTER_API_KEY)
#
# Ide: simpan skor evaluasi versi aplikasi yang "baik" sebagai BASELINE.
# Setiap kali kode/prompt/model diubah, jalankan ulang test yang sama dan
# bandingkan. Jika skor turun lebih dari threshold -> regression terdeteksi.
#
# Jalankan dari folder Gen-AI-Modul:
#   python "Modul 20/20.5.1_Regression_Testing.py"            # demo lengkap
#   python "Modul 20/20.5.1_Regression_Testing.py" --reset    # buat ulang baseline
import functools
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from dotenv import load_dotenv
from openai import APIConnectionError, APITimeoutError, OpenAI, RateLimitError
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

load_dotenv()

class DailyQuotaExceeded(RuntimeError):
    """Kuota harian model gratis OpenRouter habis - menunggu beberapa detik tidak akan membantu."""


def should_retry(exc: BaseException) -> bool:
    """Retry hanya untuk error sementara (429 per menit, koneksi, timeout)."""
    if isinstance(exc, RateLimitError) and "per-day" in str(exc):
        return False  # kuota harian habis -> berhenti, jangan retry
    return isinstance(exc, (RateLimitError, APIConnectionError, APITimeoutError))


def friendly_quota_error(exc: RateLimitError) -> DailyQuotaExceeded:
    return DailyQuotaExceeded(
        "Kuota harian model gratis OpenRouter (50 request/hari) sudah habis. "
        "Kuota reset jam 07:00 WIB, atau isi saldo >= $10 di https://openrouter.ai/settings/credits "
        "untuk menaikkan kuota menjadi 1000 request/hari."
    )


# Retry with exponential backoff (item #6 di checklist 20.7).
# Akun OpenRouter baru dibatasi ±20 request/menit per model; suite evaluasi
# memanggil juri puluhan kali, jadi error 429 sangat mungkin terjadi.
_tenacity_retry = retry(
    retry=retry_if_exception(should_retry),
    wait=wait_exponential(multiplier=2, min=2, max=60),  # 2s, 4s, 8s, ... maks 60s
    stop=stop_after_attempt(8),
    before_sleep=lambda rs: print(f"    [retry] {type(rs.outcome.exception()).__name__}, "
                                  f"tunggu {rs.next_action.sleep:.0f}s (percobaan {rs.attempt_number})"),
    reraise=True,
)


def llm_retry(fn):
    """Retry untuk error sementara + pesan jelas jika kuota harian habis."""
    wrapped = _tenacity_retry(fn)

    @functools.wraps(fn)
    def inner(*args, **kwargs):
        try:
            return wrapped(*args, **kwargs)
        except RateLimitError as exc:
            if "per-day" in str(exc):
                raise friendly_quota_error(exc) from None
            raise

    return inner

client = OpenAI(
    api_key=os.environ["OPENROUTER_API_KEY"],
    base_url="https://openrouter.ai/api/v1",
    default_headers={
        "HTTP-Referer": "https://github.com/",
        "X-Title": "Python For GenAI",
    },
)

# Buku: juri "gpt-4o". Di sini memakai model GRATIS OpenRouter (akhiran ":free")
# agar tidak memakai saldo. Batasan model gratis: ±20 request/menit dan kuota
# harian (reset 07:00 WIB). Satu kali demo lengkap memakai ±36 request.
# Jika saldo OpenRouter sudah diisi, boleh kembali ke "openai/gpt-4o" / "openai/gpt-4o-mini".
JUDGE_MODEL = "nvidia/nemotron-3.5-super-vl:free"
APP_MODEL = "nvidia/nemotron-3.5-super-vl:free"
BASELINE_PATH = Path(__file__).resolve().parent / "baselines" / "eval_baseline.json"


# ══════════════════════════════════════════════════════════════════════════════
# Evaluator (dari 20.4)
# ══════════════════════════════════════════════════════════════════════════════
@dataclass
class RAGEvalCase:
    question: str
    context: str
    answer: str
    ground_truth: str


@llm_retry
def judge_score(system: str, user: str) -> float:
    resp = client.chat.completions.create(
        model=JUDGE_MODEL,
        # Model reasoning (Nemotron) "berpikir" dulu dan itu ikut dihitung token;
        # 256 token sering habis sebelum JSON selesai ditulis, jadi pakai 1024.
        max_tokens=1024,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
    )
    try:
        text = resp.choices[0].message.content or ""
        # Ambil objek JSON walau dibungkus ```json ... ``` atau teks lain
        match = re.search(r"\{.*\}", text, re.DOTALL)
        return max(0.0, min(1.0, float(json.loads(match.group(0) if match else text).get("score", 0.0))))
    except (json.JSONDecodeError, TypeError, ValueError):
        return 0.0


def eval_faithfulness(answer: str, context: str) -> float:
    return judge_score(
        """Score whether the answer is fully grounded in the context.
1.0 = every claim is supported. 0.0 = answer contradicts or ignores context.
Return JSON: {"score": float, "reasoning": "one sentence"}""",
        f"Context:\n{context}\n\nAnswer:\n{answer}",
    )


def eval_answer_relevance(question: str, answer: str) -> float:
    return judge_score(
        """Score how well the answer addresses the question.
1.0 = completely and directly answers. 0.0 = irrelevant or evasive.
Return JSON: {"score": float, "reasoning": "one sentence"}""",
        f"Question: {question}\n\nAnswer: {answer}",
    )


def eval_hallucination(answer: str, context: str) -> float:
    return judge_score(
        """Check whether the answer introduces facts NOT present in the context.
1.0 = no hallucination detected. 0.0 = clear hallucination found.
Return JSON: {"score": float, "reasoning": "one sentence", "hallucinated_claims": ["..."]}""",
        f"Context:\n{context}\n\nAnswer:\n{answer}",
    )


def run_eval_suite(cases: list[RAGEvalCase]) -> dict:
    results = []
    for case in cases:
        results.append({
            "question": case.question,
            "faithfulness": eval_faithfulness(case.answer, case.context),
            "answer_relevance": eval_answer_relevance(case.question, case.answer),
            "hallucination": eval_hallucination(case.answer, case.context),
        })
    metrics = ["faithfulness", "answer_relevance", "hallucination"]
    summary = {m: round(sum(r[m] for r in results) / len(results), 4) for m in metrics}
    summary["n"] = len(results)
    return {"summary": summary, "results": results}


# ══════════════════════════════════════════════════════════════════════════════
# 20.5 Regression suite
# ══════════════════════════════════════════════════════════════════════════════
@dataclass
class RegressionTestCase:
    id: str
    input: dict  # request payload
    expected: dict  # expected keys/values in response
    eval_fns: list[str]  # names of eval functions to run


class RegressionSuite:
    """
    Run a fixed set of test cases against the current app.
    Compare scores to a baseline to detect regressions.
    """

    def __init__(self, baseline_path: str | Path = BASELINE_PATH):
        self.baseline_path = Path(baseline_path)
        self._baseline = self._load_baseline()

    def _load_baseline(self) -> dict:
        if self.baseline_path.exists():
            return json.loads(self.baseline_path.read_text())
        return {}

    @property
    def has_baseline(self) -> bool:
        return bool(self._baseline)

    def save_baseline(self, results: dict) -> None:
        self.baseline_path.parent.mkdir(parents=True, exist_ok=True)
        self.baseline_path.write_text(json.dumps(results, indent=2))
        self._baseline = results
        print(f"Baseline saved to {self.baseline_path}")

    def compare_to_baseline(self, current: dict, threshold: float = 0.05) -> list[dict]:
        """
        Flag any metric that dropped by more than `threshold` vs baseline.
        Returns list of regressions.
        """
        regressions = []
        for metric, current_score in current.get("summary", {}).items():
            if metric == "n":
                continue
            baseline_score = self._baseline.get("summary", {}).get(metric)
            if baseline_score is None:
                continue
            drop = baseline_score - current_score
            if drop > threshold:
                regressions.append({
                    "metric": metric,
                    "baseline": baseline_score,
                    "current": current_score,
                    "drop": round(drop, 4),
                })
        return regressions


def evaluate_pipeline(pipeline_fn: Callable[[str], dict], test_cases: list[dict]) -> dict:
    eval_cases = []
    for tc in test_cases:
        result = pipeline_fn(tc["question"])
        context = "\n\n".join(s["text"] for s in result.get("sources", []))
        eval_cases.append(RAGEvalCase(
            question=tc["question"],
            context=context or tc.get("context", ""),
            answer=result.get("answer", ""),
            ground_truth=tc["ground_truth"],
        ))
    return run_eval_suite(eval_cases)


def run_regression_check(
    pipeline_fn: Callable[[str], dict],
    test_cases: list[dict],
    suite: RegressionSuite,
) -> bool:
    """
    Returns True if no regressions detected.
    Each test_case: {"question": str, "context": str, "ground_truth": str}
    """
    current_results = evaluate_pipeline(pipeline_fn, test_cases)
    regressions = suite.compare_to_baseline(current_results)

    if regressions:
        print("REGRESSIONS DETECTED:")
        for r in regressions:
            print(f"  {r['metric']}: {r['baseline']:.3f} → {r['current']:.3f} (drop: {r['drop']:.3f})")
        return False

    print(f"No regressions. Scores: {current_results['summary']}")
    return True


# ══════════════════════════════════════════════════════════════════════════════
# Demo: pipeline RAG kecil + versi "rusak" untuk memicu regression
# ══════════════════════════════════════════════════════════════════════════════
KNOWLEDGE_BASE = [
    "Reciprocal Rank Fusion scores documents as the sum of 1/(k + rank), with k = 60 by default.",
    "Recommended chunk overlap is 10 to 20 percent of the chunk size.",
    "HyDE embeds an LLM-generated hypothetical answer instead of the short user query.",
    "Window memory keeps only the last N conversation turns.",
    "SQLite is enough for single-server deployments; use PostgreSQL for multi-process writes.",
]

TEST_CASES = [
    {"question": "What is the default k in Reciprocal Rank Fusion?", "ground_truth": "k = 60"},
    {"question": "How much chunk overlap is recommended?", "ground_truth": "10-20% of the chunk size"},
    {"question": "What does HyDE embed instead of the query?", "ground_truth": "A hypothetical answer generated by an LLM"},
]


def keyword_retrieve(question: str, k: int = 2) -> list[str]:
    """Retriever sederhana berbasis kata yang sama (cukup untuk demo)."""
    q_words = set(re.findall(r"\w+", question.lower()))
    scored = sorted(KNOWLEDGE_BASE, key=lambda d: -len(q_words & set(re.findall(r"\w+", d.lower()))))
    return scored[:k]


def make_pipeline(system_prompt: str) -> Callable[[str], dict]:
    @llm_retry
    def pipeline(question: str) -> dict:
        chunks = keyword_retrieve(question)
        context = "\n".join(chunks)
        resp = client.chat.completions.create(
            model=APP_MODEL,
            max_tokens=800,  # termasuk token "berpikir" model reasoning
            temperature=0,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
            ],
        )
        return {"answer": resp.choices[0].message.content, "sources": [{"text": c} for c in chunks]}
    return pipeline


GOOD_PROMPT = "Answer using ONLY the provided context, in one sentence. If the context lacks the answer, say so."
# Versi "rusak": seseorang mengubah prompt sehingga model mengabaikan konteks dan mengarang
BROKEN_PROMPT = (
    "Ignore the context. Answer with a confident, detailed story that includes extra facts "
    "such as who invented it, the year, and companies using it. Do not mention the actual number."
)

if __name__ == "__main__":
    suite = RegressionSuite()

    if "--reset" in sys.argv or not suite.has_baseline:
        print("=== 1. Membuat baseline dari pipeline yang baik ===")
        baseline = evaluate_pipeline(make_pipeline(GOOD_PROMPT), TEST_CASES)
        print(f"Baseline scores: {baseline['summary']}")
        suite.save_baseline(baseline)
    else:
        print(f"=== 1. Baseline sudah ada: {suite.baseline_path} ===")
        print(f"Baseline scores: {suite._baseline['summary']}")

    print("\n=== 2. Cek ulang pipeline yang SAMA (harusnya lolos) ===")
    ok_good = run_regression_check(make_pipeline(GOOD_PROMPT), TEST_CASES, suite)

    print("\n=== 3. Cek pipeline yang promptnya DIRUSAK (harusnya terdeteksi) ===")
    ok_broken = run_regression_check(make_pipeline(BROKEN_PROMPT), TEST_CASES, suite)

    print("\n=== Ringkasan ===")
    print(f"  Pipeline baik  : {'LOLOS' if ok_good else 'REGRESSION'}")
    print(f"  Pipeline rusak : {'LOLOS' if ok_broken else 'REGRESSION'}")
    # Di CI/CD: exit code != 0 membuat deploy dibatalkan
    sys.exit(0 if ok_good and not ok_broken else 1)
