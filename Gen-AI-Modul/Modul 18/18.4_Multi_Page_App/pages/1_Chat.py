# pages/1_Chat.py
import streamlit as st

from components.chat import init_session, render_messages
from components.sidebar import render_settings
from utils.clients import get_openai_client

st.set_page_config(page_title="Chat", page_icon="💬")
st.title("💬 Chat")

HISTORY = "chat_messages"  # key session_state khusus halaman ini
init_session(HISTORY)
settings = render_settings(history_key=HISTORY)
client = get_openai_client()

render_messages(st.session_state[HISTORY])

if user_input := st.chat_input("Type a message..."):
    st.session_state[HISTORY].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        try:
            stream = client.chat.completions.create(
                model=settings["model"],
                temperature=settings["temperature"],
                max_tokens=1024,
                stream=True,
                messages=[{"role": "system", "content": "You are a helpful and concise AI assistant."}]
                + st.session_state[HISTORY],
            )
            reply = st.write_stream(stream)
        except Exception as e:
            reply = f"⚠️ Error dari API: {e}"
            st.error(reply)

    st.session_state[HISTORY].append({"role": "assistant", "content": reply})
