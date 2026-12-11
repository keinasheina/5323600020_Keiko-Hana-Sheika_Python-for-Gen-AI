# 18.2 Minimal Chat App (Streamlit)
#
# Jalankan dari folder Gen-AI-Modul:
#   streamlit run "Modul 18/18.2.1_Chat_App.py"
# lalu buka http://localhost:8501
#
# Catatan: Streamlit menjalankan ulang script dari atas ke bawah setiap kali
# user berinteraksi. st.session_state dipakai untuk menyimpan data antar rerun.
import os

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

st.set_page_config(page_title="AI Chat", page_icon="🤖", layout="centered")
st.title("AI Chat")


# ── Client (cached - created once per server process) ────────────────────────
# Di buku memakai Anthropic. Di sini lewat OpenRouter (sama seperti modul lain).
@st.cache_resource
def get_client() -> OpenAI:
    return OpenAI(
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1",
        default_headers={
            "HTTP-Referer": "https://github.com/",
            "X-Title": "Python For GenAI",
        },
    )


client = get_client()

# ── Session state initialisation ─────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []  # list of {"role": str, "content": str}

# ── Sidebar settings ─────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Settings")
    model = st.selectbox(
        "Model",
        ["openai/gpt-4o-mini", "openai/gpt-4o", "qwen/qwen3.8-max:free"],
    )
    temperature = st.slider("Temperature", 0.0, 1.0, 0.7, step=0.05)
    max_tokens = st.number_input("Max tokens", min_value=64, max_value=4096, value=1024, step=64)
    system_prompt = st.text_area(
        "System prompt",
        value="You are a helpful and concise AI assistant.",
        height=100,
    )

    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

# ── Render existing messages ─────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ── Handle new user input ────────────────────────────────────────────────────
if user_input := st.chat_input("Type a message..."):
    # Add and display user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Stream assistant response
    with st.chat_message("assistant"):
        try:
            stream = client.chat.completions.create(
                model=model,
                max_tokens=int(max_tokens),
                temperature=temperature,
                stream=True,
                messages=[{"role": "system", "content": system_prompt}] + st.session_state.messages,
            )
            # st.write_stream menampilkan token satu per satu dan
            # mengembalikan teks lengkapnya setelah selesai
            response_text = st.write_stream(stream)
        except Exception as e:
            response_text = f"⚠️ Error dari API: {e}"
            st.error(response_text)

    st.session_state.messages.append({"role": "assistant", "content": response_text})
