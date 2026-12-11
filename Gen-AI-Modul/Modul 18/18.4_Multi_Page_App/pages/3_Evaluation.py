# pages/3_Evaluation.py - LLM-as-judge sederhana (faithfulness)
import json

import streamlit as st

from components.sidebar import render_settings
from utils.clients import get_openai_client

st.set_page_config(page_title="Evaluation", page_icon="✅")
st.title("✅ Faithfulness Evaluation")
st.write("Apakah setiap klaim dalam jawaban didukung oleh konteks? (0 = tidak, 1 = sepenuhnya)")

settings = render_settings()
client = get_openai_client()

context = st.text_area(
    "Context",
    value="RAG has three stages: offline indexing, online retrieval, and online generation.",
    height=120,
)
answer = st.text_area(
    "Answer",
    value="RAG has three stages: indexing, retrieval and generation. It was invented in 2015.",
    height=100,
)

if st.button("Evaluate", type="primary"):
    with st.spinner("Menilai..."):
        resp = client.chat.completions.create(
            model=settings["model"],
            temperature=0,
            max_tokens=200,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": 'Score how faithfully the answer is grounded in the context. '
                               'Return JSON: {"score": <float 0.0-1.0>, "reason": "<one sentence>"}',
                },
                {"role": "user", "content": f"Context:\n{context}\n\nAnswer:\n{answer}"},
            ],
        )
    try:
        data = json.loads(resp.choices[0].message.content)
        st.metric("Faithfulness", f"{float(data.get('score', 0)):.2f}")
        st.info(data.get("reason", ""))
    except (json.JSONDecodeError, TypeError, ValueError):
        st.error("Gagal membaca JSON dari model:")
        st.code(resp.choices[0].message.content)
