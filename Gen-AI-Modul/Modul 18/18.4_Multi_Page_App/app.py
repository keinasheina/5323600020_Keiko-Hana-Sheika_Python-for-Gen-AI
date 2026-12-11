# 18.4 Multi-Page App Structure - entry point (Home page)
#
# Jalankan dari folder Gen-AI-Modul:
#   streamlit run "Modul 18/18.4_Multi_Page_App/app.py"
#
# Struktur:
#   app.py                 <- halaman Home (file ini)
#   pages/                 <- setiap file = 1 halaman, otomatis muncul di sidebar
#       1_Chat.py
#       2_RAG.py
#       3_Evaluation.py
#   components/            <- komponen UI yang dipakai ulang
#       sidebar.py
#       chat.py
#   utils/                 <- logika non-UI
#       clients.py         <- API client (cached)
#       rag.py             <- helper retrieval
#   .streamlit/
#       config.toml        <- tema dan setting server
#       secrets.toml       <- API key (JANGAN di-commit; lihat secrets.toml.example)
import streamlit as st

st.set_page_config(page_title="My AI App", page_icon="🧠", layout="wide")

st.title("🧠 My AI App")
st.write(
    "Contoh aplikasi Streamlit multi-halaman dari Modul 18.4. "
    "Pilih halaman di sidebar kiri."
)

col1, col2, col3 = st.columns(3)
with col1:
    st.subheader("💬 Chat")
    st.write("Chat biasa dengan LLM, jawaban di-stream token per token.")
    st.page_link("pages/1_Chat.py", label="Buka Chat", icon="💬")
with col2:
    st.subheader("📚 RAG")
    st.write("Upload dokumen .txt/.md lalu tanya jawab berdasarkan isinya.")
    st.page_link("pages/2_RAG.py", label="Buka RAG", icon="📚")
with col3:
    st.subheader("✅ Evaluation")
    st.write("Nilai faithfulness jawaban terhadap konteks dengan LLM-as-judge.")
    st.page_link("pages/3_Evaluation.py", label="Buka Evaluation", icon="✅")
