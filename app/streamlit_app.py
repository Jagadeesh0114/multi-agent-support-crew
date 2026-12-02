"""Chat app for the Multi-Agent Support Crew.

Run from the project folder:  uv run streamlit run app/streamlit_app.py
"""
import os
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st  # noqa: E402

from app.chat_logic import build_graph, send_message  # noqa: E402

st.set_page_config(page_title="Music Store Support Crew", page_icon="🎵")


@st.cache_resource
def get_graph():
    return build_graph()


graph = get_graph()

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.history = []
    st.session_state.customer_id = None
    st.session_state.memory = ""

# ---- Sidebar ---------------------------------------------------------------
with st.sidebar:
    st.header("Session")
    st.write(f"**Model:** `{os.getenv('MODEL', 'not set')}`")
    if st.session_state.customer_id:
        st.success(f"Verified as customer {st.session_state.customer_id}")
    else:
        st.warning("Not verified yet")
    if st.session_state.memory:
        st.write(f"**Remembered:** {st.session_state.memory}")
    if st.button("New conversation"):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.history = []
        st.session_state.customer_id = None
        st.session_state.memory = ""
        st.rerun()
    st.divider()
    st.caption("Try:")
    st.caption("• My customer ID is 5")
    st.caption("• What albums do you have by AC/DC?")
    st.caption("• Which of my invoices had the highest unit price?")
    st.caption("• Give me some jazz songs")

# ---- Chat ------------------------------------------------------------------
st.title("🎵 Music Store Support Crew")
st.caption("A supervisor agent routes your question to a Music agent or an Invoice agent.")

if not st.session_state.history:
    with st.chat_message("assistant"):
        st.write("Hi! To get started, please tell me your customer ID, email or phone number.")

for turn in st.session_state.history:
    with st.chat_message(turn["role"]):
        st.write(turn["content"])
        if turn.get("agents"):
            st.caption("Handled by: " + ", ".join(turn["agents"]))

if prompt := st.chat_input("Type your message"):
    st.session_state.history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        with st.spinner("The crew is working on it…"):
            result = send_message(graph, st.session_state.thread_id, prompt)
        reply = "\n\n".join(result["replies"]) or "(no reply)"
        st.write(reply)
        if result["agents"]:
            st.caption("Handled by: " + ", ".join(result["agents"]))
        if result.get("error"):
            with st.expander("Error details"):
                st.code(result["error"])

    st.session_state.history.append({"role": "assistant", "content": reply, "agents": result["agents"]})
    st.session_state.customer_id = result["customer_id"]
    st.session_state.memory = result["memory"]
    st.rerun()
