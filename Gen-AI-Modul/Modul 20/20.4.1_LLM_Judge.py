# 20.4 LLM-as-Judge Evaluation (butuh OPENROUTER_API_KEY)
#
# LLM yang kuat dipakai sebagai "juri" untuk menilai jawaban pada dimensi yang
# sulit diukur dengan metrik pasti: faithfulness, relevance, hallucination,
# conciseness.
#
# Jalankan dari folder Gen-AI-Modul:
#   python "Modul 20/20.4.1_LLM_Judge.py"
import functools
import json
import os
from dataclasses import dataclass, field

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


# Retry with exponential backoff: akun OpenRouter baru dibatasi ±20 request/menit
# untuk openai/gpt-4o, jadi error 429 bisa muncul saat menilai banyak jawaban.
_tenacity_retry = retry(
    retry=retry_if_exception(should_retry),
    wait=wait_exponential(multiplier=2, min=2, max=60),
    stop=stop_after_attempt(8),
    before_sleep=lambda rs: print(f"    [retry] {type(rs.outcome.exception()).__name__}, "
                                  f"tunggu {rs.next_action.sleep:.0f}s"),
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

# Buku: "gpt-4o" (use a strong judge, even if app uses a cheaper model).
# Di sini memakai model GRATIS OpenRouter (akhiran ":free") agar tidak memakai saldo.
# Batasan model gratis: ±20 request/menit dan kuota harian (reset 07:00 WIB).
# Jika saldo OpenRouter sudah diisi, boleh kembali ke "openai/gpt-4o".
JUDGE_MODEL = "nvidia/nemotron-3.5-super-vl:free"


@dataclass
class EvalScore:
    score: float  # 0.0 – 1.0
    reasoning: str
    passed: bool
    details: dict = field(default_factory=dict)  # tambahan: mis. hallucinated_claims


def parse_json(text: str | None) -> dict:
    """Ambil objek JSON dari jawaban model (juga jika dibungkus ```json ... ``` atau teks lain)."""
    text = text or ""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            return json.loads(text[start: end + 1])
        raise


@llm_retry
def judge(system: str, user: str) -> EvalScore:
    """Call the judge LLM and parse a structured score."""
    resp = client.chat.completions.create(
        model=JUDGE_MODEL,
        # Model reasoning (Nemotron) "berpikir" dulu dan itu ikut dihitung token;
        # 256 token sering habis sebelum JSON selesai ditulis, jadi pakai 1024.
        max_tokens=1024,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    try:
        data = parse_json(resp.choices[0].message.content)
        score = max(0.0, min(1.0, float(data.get("score", 0.0))))  # jaga tetap 0-1
    except (json.JSONDecodeError, TypeError, ValueError):
        return EvalScore(score=0.0, reasoning="Judge returned invalid JSON", passed=False)
    extra = {k: v for k, v in data.items() if k not in ("score", "reasoning")}
    return EvalScore(score=score, reasoning=data.get("reasoning", ""), passed=score >= 0.7, details=extra)


def eval_faithfulness(answer: str, context: str) -> EvalScore:
    """Every claim in the answer must be supported by the context."""
    return judge(
        system="""Score whether the answer is fully grounded in the context.
1.0 = every claim is supported. 0.0 = answer contradicts or ignores context.
Return JSON: {"score": float, "reasoning": "one sentence"}""",
        user=f"Context:\n{context}\n\nAnswer:\n{answer}",
    )


def eval_answer_relevance(question: str, answer: str) -> EvalScore:
    """The answer should directly and completely address the question."""
    return judge(
        system="""Score how well the answer addresses the question.
1.0 = completely and directly answers. 0.0 = irrelevant or evasive.
Return JSON: {"score": float, "reasoning": "one sentence"}""",
        user=f"Question: {question}\n\nAnswer: {answer}",
    )


def eval_hallucination(answer: str, context: str) -> EvalScore:
    """Detect whether the answer introduces facts not present in the context."""
    return judge(
        system="""Check whether the answer introduces facts NOT present in the context.
1.0 = no hallucination detected. 0.0 = clear hallucination found.
Return JSON: {"score": float, "reasoning": "one sentence", "hallucinated_claims": ["..."]}""",
        user=f"Context:\n{context}\n\nAnswer:\n{answer}",
    )


def eval_conciseness(question: str, answer: str, ideal_words: int = 100) -> EvalScore:
    """Penalise unnecessary verbosity."""
    word_count = len(answer.split())
    ratio = min(ideal_words / max(word_count, 1), 1.0)

    # Blend length ratio with LLM score
    llm_score = judge(
        system=f"""Score the answer's conciseness for the question.
Ideal length is around {ideal_words} words.
1.0 = perfectly concise. 0.0 = extremely verbose or padded.
Return JSON: {{"score": float, "reasoning": "one sentence"}}""",
        user=f"Question: {question}\n\nAnswer ({word_count} words): {answer}",
    )
    combined = 0.5 * llm_score.score + 0.5 * ratio
    return EvalScore(score=round(combined, 3), reasoning=llm_score.reasoning, passed=combined >= 0.7)


# ── Run a full eval suite ────────────────────────────────────────────────────
@dataclass
class RAGEvalCase:
    question: str
    context: str
    answer: str
    ground_truth: str


def run_eval_suite(cases: list[RAGEvalCase]) -> dict:
    results = []
    for case in cases:
        result = {
            "question": case.question,
            "faithfulness": eval_faithfulness(case.answer, case.context).score,
            "answer_relevance": eval_answer_relevance(case.question, case.answer).score,
            "hallucination": eval_hallucination(case.answer, case.context).score,
        }
        results.append(result)

    metrics = ["faithfulness", "answer_relevance", "hallucination"]
    summary = {m: round(sum(r[m] for r in results) / len(results), 4) for m in metrics}
    summary["n"] = len(results)
    return {"summary": summary, "results": results}


# ── Demo ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    context = (
        "Reciprocal Rank Fusion (RRF) merges ranked lists using the score 1/(k + rank). "
        "The constant k is 60 by default. RRF does not require score normalisation."
    )
    question = "What is the default k in Reciprocal Rank Fusion?"

    good = "The default k in Reciprocal Rank Fusion is 60."
    hallucinated = "The default k is 60. RRF was invented by Google in 2015 and is used in Gemini."
    off_topic = "Vector databases store embeddings for similarity search."
    verbose = (
        "Great question! Reciprocal Rank Fusion is a really interesting technique that many people "
        "use when they want to combine results. There are lots of things to consider. " * 4
        + "Anyway, the default k is 60."
    )

    print("=== Penilaian satu per satu ===\n")
    for label, answer in [("Jawaban benar", good), ("Ada halusinasi", hallucinated), ("Tidak relevan", off_topic)]:
        f = eval_faithfulness(answer, context)
        r = eval_answer_relevance(question, answer)
        h = eval_hallucination(answer, context)
        print(f"[{label}] {answer[:70]}")
        print(f"  faithfulness     {f.score:.2f} {'PASS' if f.passed else 'FAIL'}  - {f.reasoning}")
        print(f"  answer_relevance {r.score:.2f} {'PASS' if r.passed else 'FAIL'}  - {r.reasoning}")
        print(f"  hallucination    {h.score:.2f} {'PASS' if h.passed else 'FAIL'}  - {h.reasoning}")
        if h.details.get("hallucinated_claims"):
            print(f"    klaim halusinasi: {h.details['hallucinated_claims']}")
        print()

    c = eval_conciseness(question, verbose, ideal_words=30)
    print(f"[Bertele-tele, {len(verbose.split())} kata] conciseness {c.score:.2f} {'PASS' if c.passed else 'FAIL'} - {c.reasoning}\n")

    print("=== run_eval_suite (3 kasus) ===")
    suite = run_eval_suite([
        RAGEvalCase(question, context, good, "k = 60"),
        RAGEvalCase(question, context, hallucinated, "k = 60"),
        RAGEvalCase(question, context, off_topic, "k = 60"),
    ])
    print(json.dumps(suite["summary"], indent=2))
