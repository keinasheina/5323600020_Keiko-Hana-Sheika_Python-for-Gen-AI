# 18.7 Exercise 2: Chat dengan Export ke JSON
# st.session_state.messages diserialisasi ke JSON dan ditawarkan sebagai
# unduhan lewat st.download_button. File JSON itu juga bisa di-upload lagi
# untuk melanjutkan percakapan.
#
# Jalankan dari folder Gen-AI-Modul:
#   streamlit run "Modul 18/18.7.2_Chat_Export.py"
import json
import os
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

LLM_MODEL = "openai/gpt-4o-mini"
SYSTEM_PROMPT = "You are a helpful and concise AI assistant."

st.set_page_config(page_title="Chat Export", page_icon="💾")
st.title("💾 Chat with Export")


@st.cache_resource
def get_client() -> OpenAI:
    return OpenAI(
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1",
        default_headers={"HTTP-Referer": "https://github.com/", "X-Title": "Python For GenAI"},
    )


def export_json(messages: list[dict]) -> str:
    payload = {
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "model": LLM_MODEL,
        "system_prompt": SYSTEM_PROMPT,
        "message_count": len(messages),
        "messages": messages,
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def load_json(raw: bytes) -> list[dict]:
    """Validasi file JSON hasil export sebelum dipakai."""
    data = json.loads(raw)
    messages = data["messages"] if isinstance(data, dict) else data
    clean = []
    for m in messages:
        if m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str):
            clean.append({"role": m["role"], "content": m["content"]})
    return clean


client = get_client()
if "messages" not in st.session_state:
    st.session_state.messages = []

# ── Sidebar: export / import ─────────────────────────────────────────────────
with st.sidebar:
    st.header("Export / Import")
    st.download_button(
        "⬇️ Download chat (.json)",
        data=export_json(st.session_state.messages),
        file_name=f"chat_{datetime.now():%Y%m%d_%H%M%S}.json",
        mime="application/json",
        disabled=not st.session_state.messages,
    )

    uploaded = st.file_uploader("Lanjutkan dari file export", type=["json"])
    if uploaded and st.button("Load chat"):
        try:
            st.session_state.messages = load_json(uploaded.getvalue())
            st.rerun()
        except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
            st.error("File JSON tidak valid.")

    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

    st.caption(f"{len(st.session_state.messages)} pesan dalam sesi ini")

# ── Chat ─────────────────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_input := st.chat_input("Type a message..."):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        try:
            stream = client.chat.completions.create(
                model=LLM_MODEL,
                max_tokens=1024,
                stream=True,
                messages=[{"role": "system", "content": SYSTEM_PROMPT}] + st.session_state.messages,
            )
            reply = st.write_stream(stream)
        except Exception as e:
            reply = f"⚠️ Error dari API: {e}"
            st.error(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})
    st.rerun()  # rerun agar tombol download di sidebar ikut berisi pesan terbaru
