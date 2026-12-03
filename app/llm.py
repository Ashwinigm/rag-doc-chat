"""LLM access: embeddings from local Ollama; chat from Ollama or Groq."""
import json
from collections.abc import Iterable, Iterator

import httpx

from app.config import CHAT_MODEL, EMBED_MODEL, GROQ_API_KEY, GROQ_MODEL, LLM_PROVIDER, OLLAMA_URL

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

# nomic-embed-text expects these task prefixes.
DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "


def embed(texts: list[str], prefix: str) -> list[list[float]]:
    resp = httpx.post(
        f"{OLLAMA_URL}/api/embed",
        json={"model": EMBED_MODEL, "input": [prefix + t for t in texts]},
        timeout=300,
    )
    resp.raise_for_status()
    return resp.json()["embeddings"]


def chat_stream(messages: list[dict]) -> Iterator[str]:
    if LLM_PROVIDER == "groq":
        return _groq_chat_stream(messages)
    if LLM_PROVIDER == "ollama":
        return _ollama_chat_stream(messages)
    raise ValueError(f"Unknown LLM_PROVIDER {LLM_PROVIDER!r}; use 'ollama' or 'groq'")


def chat(messages: list[dict]) -> str:
    """Full (non-streamed) reply, for internal steps like rewriting a follow-up question."""
    return "".join(chat_stream(messages))


def _ollama_chat_stream(messages: list[dict]) -> Iterator[str]:
    with httpx.stream(
        "POST",
        f"{OLLAMA_URL}/api/chat",
        json={"model": CHAT_MODEL, "messages": messages, "stream": True},
        timeout=300,
    ) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line:
                continue
            event = json.loads(line)
            if event.get("done"):
                break
            yield event["message"]["content"]


def _groq_chat_stream(messages: list[dict]) -> Iterator[str]:
    if not GROQ_API_KEY:
        raise ValueError("LLM_PROVIDER is 'groq' but GROQ_API_KEY is not set")
    with httpx.stream(
        "POST",
        GROQ_URL,
        headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
        json={"model": GROQ_MODEL, "messages": messages, "stream": True},
        timeout=120,
    ) as resp:
        if resp.is_error:
            # Groq explains failures in the body (unknown model, bad key, rate limit); surface it.
            resp.read()
            raise ValueError(f"Groq returned {resp.status_code}: {resp.text}")
        yield from sse_tokens(resp.iter_lines())


def sse_tokens(lines: Iterable[str]) -> Iterator[str]:
    """Extract content tokens from an OpenAI-style server-sent-events stream."""
    for line in lines:
        if not line.startswith("data: "):
            continue
        data = line[len("data: "):]
        if data == "[DONE]":
            break
        for choice in json.loads(data).get("choices", []):
            if content := choice.get("delta", {}).get("content"):
                yield content
