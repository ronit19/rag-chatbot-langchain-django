import streamlit as st
import requests
import os
from dotenv import load_dotenv
load_dotenv()
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000/api/chat/")
st.set_page_config(page_title="RAG Chatbot", layout="centered")
st.title("RAG Chatbot (LangChain + GPT-Neo)")
if "messages" not in st.session_state:
    st.session_state.messages = []
with st.form(key="input_form", clear_on_submit=True):
    query = st.text_input("Your question", "")
    top_k = st.number_input("Top-k docs to retrieve", min_value=1, max_value=10, value=4)
    submitted = st.form_submit_button("Send")
if submitted and query.strip():
    payload = {"query": query, "top_k": int(top_k)}
    try:
        resp = requests.post(API_URL, json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        bot_answer = data.get("response", "")
        sources = data.get("source_documents", [])
    except Exception as e:
        bot_answer = f"Error: {e}"
        sources = []
    st.session_state.messages.append({"role": "user", "text": query})
    st.session_state.messages.append({"role": "bot", "text": bot_answer, "sources": sources})
for m in st.session_state.messages[::-1]:
    if m["role"] == "user":
        st.markdown(f"**You:** {m['text']}")
    else:
        st.markdown(f"**Bot:** {m['text']}")
        if m.get("sources"):
            with st.expander("Sources"):
                for s in m["sources"]:
                    st.write(f"- {s.get('id')}")
                    st.write((s.get("page_content") or "")[:500] + "...")
