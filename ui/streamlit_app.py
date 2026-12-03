import json
import os
import time
import uuid

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="RAG Document Chat")
st.title("Chat with your documents")

# The conversation id lives in the URL (?c=...), so a page refresh reloads the same chat.
if "c" not in st.query_params:
    st.query_params["c"] = uuid.uuid4().hex
cid = st.query_params["c"]
if st.session_state.get("cid") != cid:
    st.session_state.cid = cid
    st.session_state.history = httpx.get(f"{API_URL}/conversations/{cid}").json()


def save(msg):
    extra = {k: msg[k] for k in ("sources", "steps", "thought_label") if msg.get(k)}
    httpx.post(
        f"{API_URL}/conversations/{cid}/messages",
        json={"role": msg["role"], "content": msg["content"], "extra": extra},
    )


with st.sidebar:
    if st.button("New chat"):
        st.query_params["c"] = uuid.uuid4().hex
        st.rerun()

    st.header("Chats")
    for conv in httpx.get(f"{API_URL}/conversations").json():
        title = conv["title"] if len(conv["title"]) <= 40 else conv["title"][:40] + "…"
        # The open chat is shown disabled; clicking another switches the URL to it.
        if st.button(title, key=f"conv{conv['id']}", disabled=conv["id"] == cid):
            st.query_params["c"] = conv["id"]
            st.rerun()

    st.header("Documents")
    uploads = st.file_uploader(
        "Add PDF, TXT or MD files", type=["pdf", "txt", "md"], accept_multiple_files=True
    )
    if uploads and st.button("Ingest"):
        for upload in uploads:
            with st.spinner(f"Chunking and embedding {upload.name}..."):
                r = httpx.post(
                    f"{API_URL}/documents",
                    files={"file": (upload.name, upload.getvalue())},
                    timeout=600,
                )
            if r.is_success:
                st.success(f"{upload.name}: added {r.json()['chunks']} chunks")
            else:
                st.error(f"{upload.name}: {r.json().get('detail', r.text)}")

    for doc in httpx.get(f"{API_URL}/documents").json():
        col1, col2 = st.columns([4, 1])
        col1.write(f"{doc['filename']} ({doc['chunks']} chunks)")
        if col2.button("✕", key=f"del{doc['id']}"):
            httpx.delete(f"{API_URL}/documents/{doc['id']}")
            st.rerun()


def show_sources(sources):
    with st.expander("Sources"):
        for s in sources:
            st.markdown(f"**[{s['n']}] {s['filename']}, page {s['page']}**")
            st.caption(s["content"])


def show_steps(label, steps):
    with st.status(label, state="complete", expanded=False):
        for step in steps:
            st.write(step)


for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        if msg.get("steps"):
            show_steps(msg["thought_label"], msg["steps"])
        st.markdown(msg["content"])
        if msg.get("sources"):
            show_sources(msg["sources"])

if question := st.chat_input("Ask a question about your documents"):
    # Earlier turns, so the API can resolve follow-ups like "what about international?"
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.history]
    st.session_state.history.append({"role": "user", "content": question})
    save(st.session_state.history[-1])
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        sources, steps = [], []
        status = st.status("Thinking…", expanded=True)
        thinking = {"started": time.monotonic(), "label": None}

        def finish_thinking():
            # Collapse the box when the first answer token arrives (or the stream ends).
            if thinking["label"] is None:
                thinking["label"] = f"Thought for {time.monotonic() - thinking['started']:.1f}s"
                status.update(label=thinking["label"], state="complete", expanded=False)

        def tokens():
            with httpx.stream(
                "POST", f"{API_URL}/chat", json={"question": question, "history": history},
                timeout=600,
            ) as r:
                for line in r.iter_lines():
                    event = json.loads(line)
                    if event["type"] == "status":
                        steps.append(event["text"])
                        status.write(event["text"])
                        status.update(label=event["text"])
                    elif event["type"] == "sources":
                        sources.extend(event["sources"])
                    else:
                        finish_thinking()
                        yield event["text"]
            finish_thinking()

        answer = st.write_stream(tokens())
        show_sources(sources)
    st.session_state.history.append(
        {"role": "assistant", "content": answer, "sources": sources,
         "steps": steps, "thought_label": thinking["label"]}
    )
    save(st.session_state.history[-1])
