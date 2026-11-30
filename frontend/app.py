import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Telecom Knowledge Assistant", page_icon="📡", layout="wide")
st.title("📡 Telecom Knowledge Assistant")
st.caption("Answers grounded in your uploaded documents, with verifiable sources.")


def api(method: str, path: str, timeout: int = 120, **kwargs):
    """Call the backend. Returns (data, error_message)."""
    try:
        response = requests.request(method, f"{API_URL}{path}", timeout=timeout, **kwargs)
        response.raise_for_status()
        return response.json(), None
    except requests.HTTPError as exc:
        try:
            detail = exc.response.json().get("detail", exc.response.text)
        except Exception:
            detail = exc.response.text
        return None, f"{exc.response.status_code}: {detail}"
    except requests.RequestException as exc:
        return None, f"Cannot reach the backend at {API_URL}. Is it running? ({exc})"


def show_evidence(message: dict) -> None:
    if message.get("sources"):
        st.markdown("**Sources**")
        for source in message["sources"]:
            st.markdown(f"- {source['document']}, page {source['page']}")
    if message.get("retrieved"):
        with st.expander("Retrieved passages (what the model was given)"):
            for number, passage in enumerate(message["retrieved"], start=1):
                st.markdown(f"**[{number}] {passage['document']} — page {passage['page']}** (score {passage['score']})")
                st.text(passage["text"][:800])


# ---------- Sidebar: document management ----------
with st.sidebar:
    st.header("Documents")

    uploaded = st.file_uploader("Upload a PDF", type=["pdf"])
    if uploaded and st.button("Index document", type="primary"):
        with st.spinner("Extracting, chunking and embedding..."):
            data, error = api(
                "POST",
                "/documents/upload",
                timeout=600,
                files={"file": (uploaded.name, uploaded.getvalue(), "application/pdf")},
            )
        if error:
            st.error(error)
        elif data["status"] == "skipped":
            st.info("This document is already indexed.")
        else:
            st.success(f"Indexed {data['chunks']} chunks from {data['pages']} pages.")

    st.divider()
    documents, error = api("GET", "/documents")
    if error:
        st.error(error)
    elif not documents:
        st.info("No documents yet. Upload a PDF to start.")
    else:
        for doc in documents:
            col_name, col_delete = st.columns([4, 1])
            col_name.markdown(f"**{doc['title']}**  \n{doc['chunks']} chunks")
            if col_delete.button("🗑", key=f"delete_{doc['id']}", help="Delete this document"):
                _, delete_error = api("DELETE", f"/documents/{doc['id']}")
                if delete_error:
                    st.error(delete_error)
                else:
                    st.rerun()

    if st.button("Clear chat history"):
        st.session_state.messages = []
        st.rerun()

# ---------- Chat ----------
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            show_evidence(message)

question = st.chat_input("Ask a technical question about your documents")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and writing the answer..."):
            data, error = api("POST", "/chat", json={"question": question})

        if error:
            st.error(error)
        else:
            reply = {
                "role": "assistant",
                "content": data["answer"],
                "sources": data["sources"],
                "retrieved": data["retrieved"],
            }
            st.session_state.messages.append(reply)
            st.markdown(reply["content"])
            show_evidence(reply)