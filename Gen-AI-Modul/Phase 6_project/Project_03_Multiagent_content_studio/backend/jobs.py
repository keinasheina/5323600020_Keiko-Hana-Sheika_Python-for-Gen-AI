# backend/jobs.py
import asyncio, uuid, time, json
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
from backend.crew import DEFAULT_MODEL, ContentBrief, build_crew

# Urutan tahap sama dengan urutan task di crew (Process.sequential)
STAGES = [
    ("Researcher", "🔍", "gathering facts and statistics"),
    ("Writer",     "✍️", "drafting the article"),
    ("Editor",     "📝", "polishing content and improving flow"),
    ("SEO",        "🎯", "optimising for search"),
]


class JobStatus(str, Enum):
    PENDING   = "pending"
    RUNNING   = "running"
    COMPLETED = "completed"
    FAILED    = "failed"


@dataclass
class Job:
    id:         str
    brief:      ContentBrief
    status:     JobStatus = JobStatus.PENDING
    progress:   list[str] = field(default_factory=list)
    result:     Optional[str] = None
    error:      Optional[str] = None
    created_at: float = field(default_factory=time.time)
    ended_at:   Optional[float] = None
    model:      str = DEFAULT_MODEL   # tambahan: model dari request ikut dipakai


def describe_error(e: Exception) -> str:
    """Ubah error dari OpenRouter/CrewAI menjadi pesan yang jelas untuk user."""
    text = str(e)
    if "402" in text or "Insufficient credits" in text:
        return "Saldo OpenRouter tidak cukup untuk model ini. Pilih model ':free' atau isi saldo OpenRouter."
    if "per-day" in text or "free-models-per-day" in text:
        return "Kuota harian model gratis OpenRouter (50 request/hari) habis. Reset jam 07:00 WIB."
    if "429" in text or "Rate limit" in text:
        return "Terlalu banyak request ke OpenRouter (rate limit). Tunggu sebentar lalu coba lagi."
    if "401" in text:
        return "OPENROUTER_API_KEY tidak valid. Periksa file .env."
    return text


class JobManager:
    """In-memory async job manager. Replace with Redis/Celery for multi-server deployments."""

    def __init__(self):
        self._jobs: dict[str, Job] = {}

    def create_job(self, brief: ContentBrief, model: str = DEFAULT_MODEL) -> str:
        job_id = str(uuid.uuid4())[:8]
        self._jobs[job_id] = Job(id=job_id, brief=brief, model=model)
        return job_id

    def get_job(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    def _log(self, job: Job, message: str) -> None:
        job.progress.append(f"[{self._ts()}] {message}")

    def _stage_started(self, job: Job, index: int) -> None:
        name, icon, doing = STAGES[index]
        self._log(job, f"{icon} {name} started: {doing}…")

    async def run_job(self, job_id: str) -> None:
        """Run a CrewAI crew in the background."""
        job = self._jobs.get(job_id)
        if not job:
            return

        job.status = JobStatus.RUNNING
        self._log(job, f"Starting content pipeline for: {job.brief.topic} (model: {job.model})")

        completed = {"count": 0}

        def on_task_done(task_output) -> None:
            """Dipanggil CrewAI (di thread kerja) setiap kali satu agent selesai."""
            i = completed["count"]
            completed["count"] += 1
            if i < len(STAGES):
                name, _, _ = STAGES[i]
                words = len(str(getattr(task_output, "raw", task_output)).split())
                self._log(job, f"✅ {name} finished ({words} words)")
            if i + 1 < len(STAGES):
                self._stage_started(job, i + 1)

        try:
            crew = build_crew(job.brief, model=job.model, task_callback=on_task_done)
            self._stage_started(job, 0)

            # Run in a thread pool to avoid blocking the event loop
            loop = asyncio.get_running_loop()
            result = await loop.run_in_executor(None, crew.kickoff)

            job.status = JobStatus.COMPLETED
            job.result = str(result)
            job.ended_at = time.time()
            self._log(job, "✅ Content pipeline completed.")

        except Exception as e:
            job.status = JobStatus.FAILED
            job.error = describe_error(e)
            job.ended_at = time.time()
            self._log(job, f"❌ Failed: {job.error}")

    def _ts(self) -> str:
        return time.strftime("%H:%M:%S")
