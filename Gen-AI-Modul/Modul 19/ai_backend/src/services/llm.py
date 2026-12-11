# src/services/llm.py - LLM client wrappers
#
# Sama seperti buku:
#   - AsyncAnthropic -> chat & generate jawaban RAG
#                       (lewat https://api.xkiro.com, model qwen/qwen3.8-max:free)
#   - AsyncOpenAI    -> embedding (lewat OpenRouter)
import json
from typing import AsyncGenerator, Callable, Optional

from anthropic import AsyncAnthropic
from openai import AsyncOpenAI

from src.config import settings


def create_anthropic_client() -> AsyncAnthropic:
    return AsyncAnthropic(
        api_key=settings.anthropic_api_key,
        base_url=settings.anthropic_base_url,
    )


def create_openai_client() -> AsyncOpenAI:
    return AsyncOpenAI(
        api_key=settings.openrouter_api_key,
        base_url=settings.openrouter_base_url,
        default_headers={
            "HTTP-Referer": "https://github.com/",
            "X-Title": "Python For GenAI",
        },
    )


def _system_kwargs(system_prompt: Optional[str]) -> dict:
    """Anthropic: system prompt adalah parameter terpisah, bukan pesan di messages."""
    return {"system": system_prompt} if system_prompt else {}


# Catatan: Anthropic SDK versi 1.x tidak lagi menerima parameter `temperature`
# di messages.create / messages.stream. Kode di buku juga tidak mengirimnya,
# jadi ChatRequest.temperature hanya divalidasi, tidak diteruskan ke model.


async def chat_completion(
    client: AsyncAnthropic,
    messages: list[dict],
    model: str,
    max_tokens: int,
    system_prompt: Optional[str] = None,
) -> tuple[str, int, int]:
    """Return (text, input_tokens, output_tokens)."""
    response = await client.messages.create(
        model=model,
        max_tokens=max_tokens,
        messages=messages,
        **_system_kwargs(system_prompt),
    )
    text = "".join(block.text for block in response.content if getattr(block, "type", "text") == "text")
    return text, response.usage.input_tokens, response.usage.output_tokens


def sse(event: dict) -> str:
    """Format Server-Sent Events: 'data: {json}\\n\\n'."""
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


async def stream_chat_response(
    client: AsyncAnthropic,
    messages: list[dict],
    model: str,
    max_tokens: int,
    system_prompt: Optional[str] = None,
    on_done: Optional[Callable[[int, int, str], None]] = None,
) -> AsyncGenerator[str, None]:
    """
    Yield SSE-formatted events.
    Format: "data: {json}\\n\\n"
    Client reads: EventSource or fetch with ReadableStream

    on_done(input_tokens, output_tokens, full_text) dipanggil setelah stream
    selesai - dipakai untuk mencatat token & menyimpan riwayat sesi.
    """
    full_text: list[str] = []
    try:
        async with client.messages.stream(
            model=model,
            max_tokens=max_tokens,
            messages=messages,
            **_system_kwargs(system_prompt),
        ) as stream:
            async for text in stream.text_stream:
                full_text.append(text)
                yield sse({"type": "token", "content": text})

            # Send final usage stats
            final = await stream.get_final_message()

        input_tokens = final.usage.input_tokens
        output_tokens = final.usage.output_tokens
        yield sse({"type": "done", "input_tokens": input_tokens, "output_tokens": output_tokens})
        if on_done:
            on_done(input_tokens, output_tokens, "".join(full_text))
    except Exception as e:
        yield sse({"type": "error", "detail": str(e)})


async def embed(client: AsyncOpenAI, texts: list[str], model: str = settings.embed_model) -> list[list[float]]:
    out: list[list[float]] = []
    for i in range(0, len(texts), 100):
        resp = await client.embeddings.create(model=model, input=texts[i: i + 100])
        out.extend(e.embedding for e in sorted(resp.data, key=lambda x: x.index))
    return out
