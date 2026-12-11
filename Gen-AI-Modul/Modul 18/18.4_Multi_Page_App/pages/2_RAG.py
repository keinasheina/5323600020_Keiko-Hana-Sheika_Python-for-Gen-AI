# pages/2_RAG.py
import streamlit as st

from components.chat import init_session, render_messages
from components.sidebar import render_settings
from utils.clients import get_openai_client
from utils.rag import index_document, retrieve

st.set_page_config(page_title="RAG", page_icon="📚")
st.title("📚 Chat with Your Documents")

HISTORY = "rag_messages"
init_session(HISTORY)
init_session("rag_indexed_files")
settings = render_settings(history_key=HISTORY)
client = get_openai_client()

with st.sidebar:
    st.divider()
    uploaded = st.file_uploader("Upload .txt or .md", type=["txt", "md"], accept_multiple_files=True)
    for file in uploaded or []:
        if file.name not in st.session_state.rag_indexed_files:
            with st.spinner(f"Indexing {file.name}..."):
                n = index_document(file.read().decode("utf-8", errors="ignore"), file.name)
            st.session_state.rag_indexed_files.append(file.name)
            st.success(f"{file.name}: {n} chunks")
    for name in st.session_state.rag_indexed_files:
        st.caption(f"✓ {name}")
    k = st.slider("Chunks to retrieve", 1, 8, 4)

render_messages(st.session_state[HISTORY])

if user_input := st.chat_input("Ask about your documents..."):
    st.session_state[HISTORY].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    chunks = retrieve(user_input, k=k)
    context = "\n\n---\n\n".join(chunks) if chunks else "No documents indexed yet."
    system = f"""Answer the user's question using ONLY the context below.
If the context does not contain the answer, say so clearly.

Context:
{context}"""

    with st.chat_message("assistant"):
        try:
            stream = client.chat.completions.create(
                model=settings["model"],
                temperature=settings["temperature"],
                max_tokens=1024,
                stream=True,
                messages=[{"role": "system", "content": system}] + st.session_state[HISTORY],
            )
            reply = st.write_stream(stream)
        except Exception as e:
            reply = f"⚠️ Error dari API: {e}"
            st.error(reply)
        if chunks:
            with st.expander("Konteks yang dipakai"):
                for i, c in enumerate(chunks, 1):
                    st.caption(f"Chunk {i}: {c[:300]}")

    st.session_state[HISTORY].append({"role": "assistant", "content": reply})
