# 18.7 Exercise 3: Image Q&A (Vision)
# Upload gambar, gabungkan dengan pertanyaan teks memakai base64 encoding,
# lalu stream jawabannya.
#
# Jalankan dari folder Gen-AI-Modul:
#   streamlit run "Modul 18/18.7.3_Vision_Chat.py"
import base64
import os

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

VISION_MODELS = ["openai/gpt-4o-mini", "openai/gpt-4o"]  # keduanya mendukung input gambar
MIME_TYPES = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "webp": "image/webp", "gif": "image/gif"}

st.set_page_config(page_title="Vision Chat", page_icon="🖼️", layout="wide")
st.title("🖼️ Ask Questions About an Image")


@st.cache_resource
def get_client() -> OpenAI:
    return OpenAI(
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1",
        default_headers={"HTTP-Referer": "https://github.com/", "X-Title": "Python For GenAI"},
    )


def to_data_url(image_bytes: bytes, filename: str) -> str:
    """Ubah gambar menjadi data URL base64: data:image/png;base64,iVBOR..."""
    ext = filename.rsplit(".", 1)[-1].lower()
    mime = MIME_TYPES.get(ext, "image/png")
    encoded = base64.b64encode(image_bytes).decode("utf-8")
    return f"data:{mime};base64,{encoded}"


def build_vision_message(question: str, data_url: str) -> dict:
    """Satu pesan user berisi teks + gambar (format OpenAI-compatible)."""
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": question},
            {"type": "image_url", "image_url": {"url": data_url}},
        ],
    }


def stream_vision_answer(client: OpenAI, model: str, question: str, data_url: str):
    return client.chat.completions.create(
        model=model,
        max_tokens=800,
        stream=True,
        messages=[
            {"role": "system", "content": "You describe and analyse images accurately. Say so if something is unclear."},
            build_vision_message(question, data_url),
        ],
    )


client = get_client()

with st.sidebar:
    model = st.selectbox("Model", VISION_MODELS)
    st.caption("Maksimal ukuran gambar mengikuti batas upload Streamlit (200 MB default).")

col_img, col_chat = st.columns([1, 1])

with col_img:
    image = st.file_uploader("Upload image", type=list(MIME_TYPES))
    if image:
        st.image(image, width="stretch")

with col_chat:
    question = st.text_input("Question", "What is in this image? Describe it in detail.")
    ask = st.button("Ask", type="primary", disabled=image is None or not question.strip())

    if ask and image:
        data_url = to_data_url(image.getvalue(), image.name)
        st.caption(f"Gambar dikirim sebagai base64 ({len(data_url) / 1024:.0f} KB)")
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                st.write_stream(stream_vision_answer(client, model, question, data_url))
            except Exception as e:
                st.error(f"⚠️ Error dari API: {e}")
    elif image is None:
        st.info("Upload gambar terlebih dahulu.")
