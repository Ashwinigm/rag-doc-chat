"""Compare retrieval modes on a labelled question set.

Each line of the QA file: {"question": "...", "filename": "doc.pdf", "page": 3}
A retrieved chunk counts as a hit if it comes from that file and page.

Usage (with the database and Ollama running, documents already ingested):
    python -m eval.evaluate eval/qa.jsonl
"""
import json
import sys

from app.retrieval import MODES, retrieve

K = 5


def evaluate(qa: list[dict], mode: str) -> tuple[float, float]:
    hits, reciprocal_ranks = 0, 0.0
    for item in qa:
        results = retrieve(item["question"], mode=mode, top_k=K)
        for rank, chunk in enumerate(results, start=1):
            if chunk["filename"] == item["filename"] and chunk["page"] == item["page"]:
                hits += 1
                reciprocal_ranks += 1 / rank
                break
    return hits / len(qa), reciprocal_ranks / len(qa)


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "eval/qa.jsonl"
    with open(path) as f:
        qa = [json.loads(line) for line in f if line.strip()]
    print(f"{len(qa)} questions, k={K}\n")
    print(f"{'mode':<15}{'hit@' + str(K):>8}{'MRR':>8}")
    for mode in MODES:
        hit, mrr = evaluate(qa, mode)
        print(f"{mode:<15}{hit:>8.2f}{mrr:>8.2f}")
