import os

import requests
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")
st.title("ResearchAgent AI")
question = st.text_input("Votre question")
mode = st.selectbox("Mode", ["rag", "graphrag", "agentic"])
if st.button("Envoyer") and question:
    r = requests.post(f"{API}/ask", json={"question": question, "mode": mode}, timeout=60)
    st.write(r.json())
