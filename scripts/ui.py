# File: ui.py
import streamlit as st
import requests

# API endpoint (FastAPI must be running)
API_URL = "http://127.0.0.1:8000/ask"

st.set_page_config(page_title="Senate Chatbot", page_icon="🗳️", layout="centered")

st.title("🗳️ Senate Chatbot")
st.write("Ask questions from the Senate documents using RAG + Ollama.")

# Text input
user_query = st.text_input("Enter your question:")
if st.button("Ask"):
    response = requests.post(API_URL, json={"query": user_query})
    data = response.json()

    st.write("### Answer")
    st.write(data["answer"])

    st.write("### Sources")
    for src in data["sources"]:
        st.write(f"📄 {src['source']} (page {src['page']})")
        with st.expander("View snippet"):
            st.write(src["content"])