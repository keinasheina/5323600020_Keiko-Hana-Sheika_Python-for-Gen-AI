# frontend/app.py
import streamlit as st
import requests, json, time, os

st.set_page_config(page_title="Content Studio", page_icon="✍️", layout="wide")
st.title("✍️ Multi-Agent Content Studio")

BACKEND = os.environ.get("CONTENT_BACKEND_URL", "http://localhost:8000")

if "job_id" not in st.session_state:   st.session_state.job_id = None
if "articles" not in st.session_state: st.session_state.articles = []

# ── Sidebar - content brief ───────────────────────────────────────────────────
with st.sidebar:
    st.header("Content Brief")
    topic    = st.text_input("Topic", placeholder="e.g. Building RAG Systems in Production")
    keyword  = st.text_input("Primary Keyword", placeholder="e.g. RAG pipeline")
    audience = st.selectbox("Target Audience", [
        "software developers", "data scientists", "product managers",
        "business executives", "technical beginners",
    ])
    tone  = st.selectbox("Tone", ["professional", "conversational", "technical", "educational"])
    words = st.slider("Target Word Count", 400, 2000, 800, step=100)
    try:
        _m = requests.get(f"{BACKEND}/models", timeout=3).json()
        model_options, default_model = _m["models"], _m["default"]
    except Exception:
        # Backend belum menyala: pakai daftar bawaan
        default_model = "openrouter/nvidia/nemotron-3.5-super-vl:free"
        model_options = [default_model, "openrouter/openai/gpt-4o-mini", "openrouter/openai/gpt-4o"]
    model = st.selectbox(
        "Model",
        model_options,
        index=model_options.index(default_model) if default_model in model_options else 0,
        help="Model ':free' gratis (kuota harian, satu artikel ±8-20 request). Model lain butuh saldo OpenRouter.",
    )

    generate = st.button(
        "🚀 Generate Article",
        disabled=not (topic and keyword),
        width="stretch",
    )

    if st.session_state.articles:
        st.divider()
        st.header("Past Articles")
        for i, art in enumerate(reversed(st.session_state.articles)):
            st.caption(f"📄 {art['topic'][:40]}…")

# ── Main area ─────────────────────────────────────────────────────────────────
col_progress, col_article = st.columns([1, 2])

with col_progress:
    st.subheader("Pipeline Progress")
    pipeline_steps = {
        "Researcher": "🔍",
        "Writer":     "✍️",
        "Editor":     "📝",
        "SEO":        "🎯",
    }
    step_placeholders = {name: st.empty() for name in pipeline_steps}
    for name, icon in pipeline_steps.items():
        step_placeholders[name].markdown(f"{icon} **{name}** - waiting…")
    log_placeholder = st.empty()

with col_article:
    st.subheader("Generated Article")
    article_placeholder = st.empty()
    article_placeholder.info("Your article will appear here once generation is complete.")

# ── Trigger generation ────────────────────────────────────────────────────────
if generate and topic and keyword:
    st.session_state.job_id = None
    try:
        resp = requests.post(
            f"{BACKEND}/jobs",
            json={
                "topic": topic,
                "audience": audience,
                "tone": tone,
                "target_words": words,
                "primary_keyword": keyword,
                "model": model,
            },
            timeout=10,
        )
        resp.raise_for_status()
        job_id = resp.json()["job_id"]
        st.session_state.job_id = job_id

        # Stream progress
        logs: list[str] = []
        active_step = None

        # timeout=(connect, read): backend mengirim keep-alive tiap 15 detik,
        # jadi read timeout 120 detik hanya terpicu jika backend benar-benar diam.
        with requests.get(
            f"{BACKEND}/jobs/{job_id}/stream", stream=True, timeout=(10, 120)
        ) as stream:
            for line in stream.iter_lines():
                if not line:
                    continue
                line = line.decode() if isinstance(line, bytes) else line
                if not line.startswith("data: "):
                    continue
                data = json.loads(line[6:])
                etype = data.get("type")

                if etype == "progress":
                    msg = data.get("message", "")
                    logs.append(msg)
                    log_placeholder.markdown("\n\n".join(f"• {l}" for l in logs[-6:]))

                    # Update step indicators (backend mengirim "<Nama> started" / "<Nama> finished")
                    for name, icon in pipeline_steps.items():
                        if name.lower() in msg.lower():
                            if "finished" in msg.lower():
                                step_placeholders[name].markdown(f"✅ **{name}** - complete")
                            elif "started" in msg.lower():
                                active_step = name
                                step_placeholders[name].markdown(f"🔄 **{name}** - running…")

                elif etype == "done":
                    # Mark all steps complete
                    for name, icon in pipeline_steps.items():
                        step_placeholders[name].markdown(f"✅ **{name}** - complete")
                    result = data.get("result", "")
                    article_placeholder.markdown(result)
                    st.session_state.articles.append({
                        "topic": topic,
                        "keyword": keyword,
                        "content": result,
                    })
                    with col_article:
                        st.download_button(
                            "⬇️ Download Article (.md)",
                            data=result,
                            file_name=f"{topic.replace(' ', '_').lower()}.md",
                            mime="text/markdown",
                        )
                    break

                elif etype == "error":
                    if active_step:
                        step_placeholders[active_step].markdown(f"❌ **{active_step}** - failed")
                    st.error(f"Pipeline failed: {data.get('message')}")
                    break

    except requests.exceptions.ConnectionError:
        st.error(
            "❌ Cannot connect to backend. Start it from the Project_03_Multiagent_content_studio folder with: "
            "`uvicorn backend.main:app --reload --port 8000`"
        )
    except Exception as e:
        st.error(f"❌ Unexpected error: {e}")
