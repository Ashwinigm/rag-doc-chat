from app import llm
from app.chunking import chunk_text
from app.config import CHUNK_OVERLAP, CHUNK_SIZE
from app.db import connect, to_pgvector
from app.parsing import extract_pages

EMBED_BATCH = 32


def ingest(filename: str, data: bytes) -> dict:
    rows = []  # (page, chunk_index, content)
    for page, text in extract_pages(filename, data):
        for i, chunk in enumerate(chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)):
            rows.append((page, i, chunk))
    if not rows:
        raise ValueError("No extractable text (scanned PDFs need OCR first)")

    embeddings = []
    for i in range(0, len(rows), EMBED_BATCH):
        batch = [content for _, _, content in rows[i : i + EMBED_BATCH]]
        embeddings.extend(llm.embed(batch, llm.DOC_PREFIX))

    with connect() as conn:
        doc_id = conn.execute(
            "INSERT INTO documents (filename) VALUES (%s) RETURNING id", (filename,)
        ).fetchone()[0]
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (document_id, page, chunk_index, content, embedding)"
                " VALUES (%s, %s, %s, %s, %s::vector)",
                [(doc_id, p, i, c, to_pgvector(e)) for (p, i, c), e in zip(rows, embeddings)],
            )
    return {"id": doc_id, "filename": filename, "chunks": len(rows)}
