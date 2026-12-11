# utils/clients.py - cached API clients
#
# Di buku: st.secrets["ANTHROPIC_API_KEY"] dan st.secrets["OPENAI_API_KEY"].
# Di sini: OpenRouter. Key diambil dari .streamlit/secrets.toml jika ada
# (dipakai saat deploy ke Streamlit Cloud), kalau tidak dari file .env lokal.
import os

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


def get_secret(name: str) -> str:
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:
        pass  # secrets.toml tidak ada -> pakai environment variable
    value = os.environ.get(name)
    if not value:
        st.error(f"{name} tidak ditemukan di .streamlit/secrets.toml maupun .env")
        st.stop()
    return value


@st.cache_resource
def get_openai_client() -> OpenAI:
    return OpenAI(
        api_key=get_secret("OPENROUTER_API_KEY"),
        base_url="https://openrouter.ai/api/v1",
        default_headers={
            "HTTP-Referer": "https://github.com/",
            "X-Title": "Python For GenAI",
        },
    )
