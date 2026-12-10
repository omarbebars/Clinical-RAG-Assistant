"""Streamlit chat app: ask questions about the Health Case Studies textbook."""
import os

import chromadb
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from openai import OpenAI

from rag import COLLECTION, DB_PATH, LLM_MODEL, answer, retrieve

load_dotenv()
st.set_page_config(page_title="Clinical RAG Assistant", layout="wide")
st.title("Clinical RAG Assistant")
st.caption(f"Answers come only from the Health Case Studies textbook (BCcampus). Model: {LLM_MODEL}. "
           "Educational project, not medical advice.")


@st.cache_resource
def load():
    return chromadb.PersistentClient(path=DB_PATH).get_collection(COLLECTION)


missing = [k for k in ("GROQ_API_KEY", "OPENAI_API_KEY") if not os.environ.get(k)]
if missing:
    st.error(f"Missing in .env: {', '.join(missing)}. Copy .env.example to .env and add your keys.")
    st.stop()
try:
    collection = load()
except Exception:
    st.error("The search database is missing. Run `python extract_all.py` and `python build_index.py` first.")
    st.stop()
llm, openai_client = Groq(), OpenAI()


def show_sources(chunks):
    with st.expander("Sources"):
        for c in chunks:
            st.markdown(f"**{c['source']}**")
            st.text(c["text"])


if "messages" not in st.session_state:
    st.session_state.messages = []
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            show_sources(msg["sources"])

if question := st.chat_input("Ask a question about the case studies..."):
    with st.chat_message("user"):
        st.markdown(question)
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("assistant"):
        chunks = retrieve(collection, openai_client, question)
        try:
            reply = st.write_stream(
                part.choices[0].delta.content or "" for part in answer(llm, question, chunks, stream=True))
        except Exception as e:
            st.error(f"The language model call failed: {e}")
            st.stop()
        show_sources(chunks)
    st.session_state.messages.append({"role": "assistant", "content": reply, "sources": chunks})
