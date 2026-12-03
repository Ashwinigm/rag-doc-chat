"""Turn an uploaded file into (page_number, text) pairs so answers can cite pages."""
import io

from pypdf import PdfReader


def extract_pages(filename: str, data: bytes) -> list[tuple[int, str]]:
    if filename.lower().endswith(".pdf"):
        reader = PdfReader(io.BytesIO(data))
        return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    if filename.lower().endswith((".txt", ".md")):
        return [(1, data.decode("utf-8", errors="replace"))]
    raise ValueError("Unsupported file type; use .pdf, .txt or .md")
