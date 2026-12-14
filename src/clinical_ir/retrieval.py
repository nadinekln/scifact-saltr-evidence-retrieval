from __future__ import annotations
from .artifacts import load_runs, load_metadata

def available_systems() -> list[str]:
    return list(load_runs().keys())

def retrieve_archived(query_id: str, system: str, top_k: int = 10) -> list[dict]:
    """Return stored test-run rankings. These are archived experiment outputs, not live inference."""
    runs = load_runs()
    if system not in runs:
        raise KeyError(f"Unknown system: {system}")
    qid = str(query_id)
    if qid not in runs[system]:
        raise KeyError(f"Query {qid} is not present in the archived test run.")
    meta = load_metadata()
    scores = runs[system][qid]
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
    return [
        {"rank": i, "document_id": doc_id, "score": float(score),
         "year": meta.get(doc_id, {}).get("year"),
         "venue": meta.get(doc_id, {}).get("venue", ""),
         "authors": meta.get(doc_id, {}).get("authors", []),
         "url": meta.get(doc_id, {}).get("url", "")}
        for i, (doc_id, score) in enumerate(ranked, 1)
    ]
