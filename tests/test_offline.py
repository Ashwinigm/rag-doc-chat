"""Tests for the pure logic; no database or Ollama needed."""
import pytest

from app.chunking import chunk_text
from app.fusion import reciprocal_rank_fusion
from app.parsing import extract_pages


def test_short_text_is_one_chunk():
    assert chunk_text("Hello world.", 800, 150) == ["Hello world."]


def test_empty_text_gives_no_chunks():
    assert chunk_text("   ", 800, 150) == []


def test_chunks_respect_size_and_cover_all_words():
    text = " ".join(f"Sentence number {i} is here." for i in range(300))
    chunks = chunk_text(text, 200, 40)
    assert all(len(c) <= 200 for c in chunks)
    joined = " ".join(chunks)
    assert all(f"number {i} " in joined for i in range(300))


def test_chunks_overlap_and_break_at_sentences():
    text = " ".join(f"Sentence number {i} is here." for i in range(50))
    chunks = chunk_text(text, 200, 60)
    assert all(c.endswith(".") for c in chunks)
    for a, b in zip(chunks, chunks[1:]):
        assert b[:15] in a  # start of each chunk repeats the end of the previous one


def test_rrf_rewards_items_ranked_by_both():
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 4, 1]])
    assert fused[:2] == [1, 3]
    assert set(fused) == {1, 2, 3, 4}


def test_extract_text_file():
    assert extract_pages("notes.md", b"# Title\nbody") == [(1, "# Title\nbody")]


def test_unsupported_file_type():
    with pytest.raises(ValueError):
        extract_pages("image.png", b"")
