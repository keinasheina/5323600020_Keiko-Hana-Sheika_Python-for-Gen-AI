# 18.7 Exercise 1: Model Comparison App
# Memanggil dua model SEKALIGUS (asyncio.gather di dalam thread) lalu
# menampilkan jawaban berdampingan beserta latency dan jumlah token.
#
# Jalankan dari folder Gen-AI-Modul:
#   streamlit run "Modul 18/18.7.1_Model_Comparison.py"
import asyncio
import os
import time
from concurrent.futures import ThreadPoolExecutor

import streamlit as st
from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()

MODELS = ["openai/gpt-4o-mini", "openai/gpt-4o", "qwen/qwen3.8-max:free"]

st.set_page_config(page_title="Model Comparison", page_icon="⚖️", layout="wide")
st.title("⚖️ Model Comparison")


async def call_model(client: AsyncOpenAI, model: str, prompt: str, system: str, max_tokens: int) -> dict:
    """Panggil satu model dan ukur latency + token."""
    start = time.perf_counter()
    try:
        resp = await client.chat.completions.create(
            model=model,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        )
        usage = resp.usage
        return {
            "model": model,
            "text": resp.choices[0].message.content,
            "latency": time.perf_counter() - start,
            "input_tokens": usage.prompt_tokens if usage else None,
            "output_tokens": usage.completion_tokens if usage else None,
            "error": None,
        }
    except Exception as e:
        return {"model": model, "text": "", "latency": time.perf_counter() - start,
                "input_tokens": None, "output_tokens": None, "error": str(e)}


async def compare(models: list[str], prompt: str, system: str, max_tokens: int) -> list[dict]:
    # Client async dibuat di dalam event loop yang sedang berjalan
    async with AsyncOpenAI(
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1",
        default_headers={"HTTP-Referer": "https://github.com/", "X-Title": "Python For GenAI"},
    ) as client:
        # Kedua panggilan berjalan bersamaan, bukan bergantian
        return await asyncio.gather(*(call_model(client, m, prompt, system, max_tokens) for m in models))


def run_comparison_in_thread(models: list[str], prompt: str, system: str, max_tokens: int) -> list[dict]:
    """Streamlit punya thread sendiri; jalankan event loop baru di thread terpisah agar aman."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, compare(models, prompt, system, max_tokens)).result()


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Settings")
    model_a = st.selectbox("Model A", MODELS, index=0)
    model_b = st.selectbox("Model B", MODELS, index=1)
    max_tokens = st.number_input("Max tokens", 64, 2048, 400, step=64)
    system = st.text_area("System prompt", "You are a helpful and concise AI assistant.", height=80)

prompt = st.text_area("Prompt", "Explain Retrieval-Augmented Generation in 3 sentences.", height=100)

if st.button("Compare", type="primary", disabled=not prompt.strip()):
    with st.spinner("Memanggil kedua model secara bersamaan..."):
        wall_start = time.perf_counter()
        results = run_comparison_in_thread([model_a, model_b], prompt, system, int(max_tokens))
        wall_time = time.perf_counter() - wall_start
    st.session_state.comparison = {"results": results, "wall_time": wall_time}

if "comparison" in st.session_state:
    data = st.session_state.comparison
    cols = st.columns(2)
    for col, r in zip(cols, data["results"]):
        with col:
            st.subheader(r["model"])
            m1, m2, m3 = st.columns(3)
            m1.metric("Latency", f"{r['latency']:.2f} s")
            m2.metric("Input tokens", r["input_tokens"] if r["input_tokens"] is not None else "-")
            m3.metric("Output tokens", r["output_tokens"] if r["output_tokens"] is not None else "-")
            if r["error"]:
                st.error(r["error"])
            else:
                st.markdown(r["text"])

    sequential = sum(r["latency"] for r in data["results"])
    st.caption(
        f"Total waktu tunggu: {data['wall_time']:.2f} s "
        f"(kalau dipanggil bergantian ±{sequential:.2f} s)"
    )
