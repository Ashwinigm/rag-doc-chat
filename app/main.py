import json
import time
from contextlib import asynccontextmanager
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from psycopg.types.json import Jsonb
from pydantic import BaseModel

from app import llm
from app.config import TOP_K
from app.db import connect, init_schema
from app.ingest import ingest
from app.prompts import build_messages, build_rewrite_messages, clean_rewrite
from app.retrieval import rerank, search


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_schema()
    yield


app = FastAPI(title="RAG Document Chat", lifespan=lifespan)


@app.post("/documents")
async def upload(file: UploadFile):
    try:
        return ingest(file.filename, await file.read())
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/documents")
def list_documents():
    with connect() as conn:
        rows = conn.execute(
            "SELECT d.id, d.filename, count(c.id) FROM documents d"
            " LEFT JOIN chunks c ON c.document_id = d.id GROUP BY d.id ORDER BY d.id"
        ).fetchall()
    return [{"id": r[0], "filename": r[1], "chunks": r[2]} for r in rows]


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: int):
    with connect() as conn:
        conn.execute("DELETE FROM documents WHERE id = %s", (doc_id,))
    return {"deleted": doc_id}


class SavedMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    extra: dict = {}  # sources, steps, thought_label for assistant turns


@app.get("/conversations")
def list_conversations():
    """Most recent conversations, titled by their first question."""
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT conversation_id,
                   (array_agg(content ORDER BY id) FILTER (WHERE role = 'user'))[1]
            FROM messages
            GROUP BY conversation_id
            ORDER BY max(id) DESC
            LIMIT 20
            """
        ).fetchall()
    return [{"id": r[0], "title": r[1] or "(no question yet)"} for r in rows]


@app.get("/conversations/{conversation_id}")
def get_conversation(conversation_id: str):
    with connect() as conn:
        rows = conn.execute(
            "SELECT role, content, extra FROM messages WHERE conversation_id = %s ORDER BY id",
            (conversation_id,),
        ).fetchall()
    return [{"role": r[0], "content": r[1], **r[2]} for r in rows]


@app.post("/conversations/{conversation_id}/messages")
def add_message(conversation_id: str, msg: SavedMessage):
    with connect() as conn:
        conn.execute(
            "INSERT INTO messages (conversation_id, role, content, extra) VALUES (%s, %s, %s, %s)",
            (conversation_id, msg.role, msg.content, Jsonb(msg.extra)),
        )
    return {"saved": True}


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    question: str
    history: list[Message] = []  # earlier turns, oldest first


@app.post("/chat")
def chat(req: ChatRequest):
    """Streams NDJSON events: "status" (progress steps), "sources", then "token"s."""

    def event(type_: str, **fields) -> str:
        return json.dumps({"type": type_, **fields}) + "\n"

    def events():
        try:
            question = req.question
            if req.history:
                t = time.perf_counter()
                yield event("status", text="Reading the conversation…")
                history = [m.model_dump() for m in req.history]
                rewritten = llm.chat(build_rewrite_messages(question, history))
                question = clean_rewrite(rewritten, question)
                yield event("status", text=f'Searching for: "{question}" ({time.perf_counter() - t:.1f}s)')

            t = time.perf_counter()
            yield event("status", text="Searching your documents…")
            candidates = search(question)
            yield event("status", text=f"Found {len(candidates)} candidate passages ({time.perf_counter() - t:.1f}s)")

            t = time.perf_counter()
            yield event("status", text="Reranking for relevance…")
            chunks = rerank(question, candidates)[:TOP_K]
            yield event("status", text=f"Picked the top {len(chunks)} passages ({time.perf_counter() - t:.1f}s)")

            yield event("sources", sources=[
                {"n": i, "filename": c["filename"], "page": c["page"], "content": c["content"]}
                for i, c in enumerate(chunks, 1)
            ])
            yield event("status", text="Writing the answer…")
            for token in llm.chat_stream(build_messages(question, chunks)):
                yield event("token", text=token)
        except (httpx.HTTPError, ValueError) as e:
            # Headers are already sent, so report errors (e.g. Ollama down, Groq 429) in the stream.
            yield event("token", text=f"\n\n⚠️ Error: {e}")

    return StreamingResponse(events(), media_type="application/x-ndjson")
