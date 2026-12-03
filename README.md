# RAG Document Chat

Chat with your own PDFs and text files. Answers cite the document and page they came from. Retrieval is hybrid: vector search plus keyword search, fused and then reranked. A built-in evaluation script measures how much each stage helps.

Everything runs locally and is free: no API keys, no paid services. Optionally, answers can come from a larger model on Groq's free tier.

<!-- Demo: add docs/demo.gif, then replace this comment with: ![Demo](docs/demo.gif) -->

**Features**

- Answers with inline citations `[1]`, and an expandable panel showing each source passage, file and page
- Hybrid retrieval (pgvector + Postgres full-text search), reciprocal rank fusion and cross-encoder reranking
- Follow-up questions ("what about international?") rewritten into standalone search queries using the chat history
- Live "Thinking" steps with per-stage timings while the answer is prepared
- Chats saved in Postgres: they survive a page refresh, and past chats are listed in the sidebar
- Multi-file upload of `.pdf`, `.txt` and `.md`
- Prompt-injection defense: instructions hidden inside documents are treated as data
- Evaluation script comparing vector, keyword, hybrid and hybrid + rerank retrieval

## Architecture

```
            upload                                   question
              │                                          │
              │                          follow-up? rewrite with chat history
              │                                          │
   ┌──────────▼──────────┐               ┌───────────────▼───────────────┐
   │ parse (pypdf, per   │               │ vector search (pgvector HNSW) │──┐
   │ page) → chunk with  │               │ keyword search (Postgres FTS) │──┤ reciprocal
   │ overlap → embed     │               └───────────────────────────────┘  │ rank fusion
   │ (nomic-embed-text)  │                                                  ▼
   └──────────┬──────────┘                              cross-encoder rerank (top 20 → 5)
              ▼                                                             │
   Postgres: documents, chunks(content, embedding, tsvector),              ▼
             messages (saved chats)                LLM (Ollama or Groq) answers from numbered
                                                   sources, streamed back with citations
```

| Piece | Choice | Why |
|---|---|---|
| API | FastAPI, NDJSON streaming | Sources arrive first, then tokens as they're generated |
| Store | Postgres + pgvector | One database holds vectors, full-text index and metadata |
| Embeddings | `nomic-embed-text` via Ollama | Free, local, 768-dim, uses document/query task prefixes |
| Keyword search | Postgres full-text search, terms OR-ed | Catches exact terms (names, codes, numbers) that embeddings miss |
| Fusion | Reciprocal rank fusion (k=60) | Merges rankings without calibrating two different score scales |
| Reranker | `ms-marco-MiniLM-L-6-v2` cross-encoder | Scores query and chunk together; more accurate than either retriever alone |
| LLM | `llama3.2` via Ollama, or Groq's free tier | Local by default with no key; switch to a 120B cloud model (`openai/gpt-oss-120b`) with one setting |
| Prompt | Sources wrapped in `<source>` tags, marked as data | Text inside documents can't hijack the model (prompt-injection defense) |
| Follow-ups | LLM rewrites the question using the last 3 turns | Search needs a standalone query; "what about it?" alone matches nothing |
| Chat history | `messages` table, conversation id in the page URL | Chats survive a refresh with no login or browser storage |
| UI | Streamlit | Upload, delete, chat, thinking steps, expandable sources, chat list |

No LangChain or LlamaIndex: the retrieval pipeline is about 100 lines and fully visible.

## Design decisions and lessons

- **No framework.** Retrieval is plain SQL plus a few functions, so every step can be tested, timed and explained. The live "Thinking" timings come straight from this.
- **Keyword search needed OR, not AND.** Postgres's default query parser requires every term to match, so a natural question like "how much notice to terminate the agreement?" matched nothing, and keyword search silently added nothing to hybrid retrieval. Terms are now OR-ed and ranked with `ts_rank_cd`. Found by running the SQL against real data, not by the unit tests.
- **Documents can contain instructions.** An early test document described bugs to fix, and the model tried to fix them instead of answering. Sources are now wrapped in `<source>` tags, labelled as data, and the question always comes last. The sample drone manual contains a planted "ignore all previous instructions" line to check this.
- **Fuse ranks, not scores.** Cosine distance and full-text rank are on unrelated scales. Reciprocal rank fusion uses only positions, so it needs no tuning.
- **Rewrite follow-ups before searching.** Searching for "what about international?" retrieves nothing useful. One extra LLM call turns it into a standalone question first, and the rewrite is shown in the Thinking steps.
- **Embeddings stay local even with Groq.** Stored and query vectors must come from the same model, and ingesting a document embeds hundreds of chunks at once, which would exhaust a free API tier.
- **Errors travel inside the stream.** Once the response has started streaming, an HTTP error status can no longer be sent, so failures such as a rate limit arrive as a message in the chat.

## Requirements

- Docker Desktop and [Ollama](https://ollama.com)
- About 8 GB of RAM (16 GB recommended) and about 6 GB of free disk for the models and Docker images
- No GPU needed. On a CPU-only machine local answers take several seconds; the optional Groq setting makes them near-instant.

## Run it

**1. Install [Ollama](https://ollama.com) and pull the models** (about 2.3 GB total):

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
```

On Linux, Ollama listens only on localhost by default, so the Docker containers can't reach it. Start it with `OLLAMA_HOST=0.0.0.0 ollama serve`. This isn't needed on macOS or Windows.

**2. Start everything:**

```bash
docker compose up --build
```

- Chat UI: http://localhost:8501
- API docs: http://localhost:8000/docs

The first question takes longer because the reranker model (about 90 MB) downloads on first use.

**Optional: answer with Groq instead (free, much larger and faster model).** Get a free API key at console.groq.com (no credit card needed). Then:

```bash
cp .env.example .env     # then paste your key into GROQ_API_KEY
docker compose up -d --force-recreate api
```

Embeddings and reranking stay local either way. The free tier is rate-limited; past the limit you get an error message in the chat, never a bill. Delete `.env` (or set `LLM_PROVIDER=ollama`) to go back to fully local.

**Without Docker** (you still need Postgres with pgvector, e.g. `docker compose up db`):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload          # terminal 1
streamlit run ui/streamlit_app.py      # terminal 2
```

## API

| Method | Path | |
|---|---|---|
| POST | `/documents` | multipart upload (`.pdf`, `.txt`, `.md`) |
| GET | `/documents` | list documents with chunk counts |
| DELETE | `/documents/{id}` | remove a document and its chunks |
| POST | `/chat` | `{"question": "...", "history": [...]}` → NDJSON: `status` steps, one `sources` event, then `token` events. Follow-ups are rewritten into standalone questions using `history` |
| GET | `/conversations` | 20 most recent chats, titled by their first question |
| GET | `/conversations/{id}` | saved messages of a conversation (the UI keeps the id in the URL, so chats survive a refresh) |
| POST | `/conversations/{id}/messages` | save one message |

## Evaluation

The eval script compares the four retrieval modes on labelled questions. It measures retrieval only (did the right page reach the top 5?), so it makes no LLM calls.

**Quick check with the sample documents:** upload everything in `samples/`, then run `docker compose exec api python -m eval.evaluate eval/test_suite.jsonl`. The samples are short fictional documents with one passage per page, so every mode should score close to 1.0. This confirms the pipeline works; it is not a benchmark.

**Your own documents:**

1. Ingest some documents.
2. Copy `eval/qa.example.jsonl` to `eval/qa.jsonl`. Write 20–50 questions, each with the file and page that holds the answer.
3. Run `python -m eval.evaluate eval/qa.jsonl` (or `docker compose exec api python -m eval.evaluate eval/qa.jsonl`).

Results on real documents (fill in: which documents, how many pages, how many questions):

| Mode | hit@5 | MRR |
|---|---|---|
| vector | | |
| keyword | | |
| hybrid | | |
| hybrid + rerank | | |

## Tests

```bash
pytest
```

The tests cover chunking, rank fusion, file parsing, prompt building, follow-up rewriting and the Groq stream parser. They don't need the database, Ollama or a Groq key. In Docker: `docker compose exec api pytest -q`.

## Limitations

- Scanned PDFs need OCR first. Only text-based PDFs are extracted.
- Single-user: every uploaded document is searchable in every chat, and there is no login.
- Follow-ups add one extra LLM call per question (fast on Groq, a few seconds on a CPU with Ollama).
- The evaluation measures retrieval, not whether the final answer is correct.
- Chats can't be deleted from the UI yet.

## What I'd build next

- **User accounts**, with each user's documents and chats kept separate
- **Choosing which documents a chat searches**
- **Answer-quality evaluation:** an LLM judge scoring whether each answer is supported by its sources
- **Summaries** of whole documents via map-reduce, which top-5 retrieval can't do
- **A hosted demo**, so the app can be tried without installing anything

## License

MIT, see [LICENSE](LICENSE).
