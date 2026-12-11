# components/sidebar.py - shared sidebar component
import streamlit as st

MODELS = ["openai/gpt-4o-mini", "openai/gpt-4o", "qwen/qwen3.8-max:free"]


def render_settings(history_key: str | None = None) -> dict:
    """Tampilkan pengaturan model di sidebar dan kembalikan nilainya."""
    with st.sidebar:
        st.header("Settings")
        model = st.selectbox("Model", MODELS, key=f"model_{history_key}")
        temperature = st.slider("Temperature", 0.0, 1.0, 0.7, step=0.05, key=f"temp_{history_key}")
        if history_key and st.button("Clear conversation", key=f"clear_{history_key}"):
            st.session_state[history_key] = []
            st.rerun()
    return {"model": model, "temperature": temperature}
