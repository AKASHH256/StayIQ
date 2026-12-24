"""RAG retrieval tool (agent Tool 4): find the guidance passages relevant to a question."""
from pathlib import Path

import chromadb

ROOT = Path(__file__).resolve().parent.parent
CHROMA_DIR = ROOT / "data" / "chroma"
COLLECTION = "hosting_guidance"
TOPICS = ("pricing", "guest_experience", "ratings_reviews", "check_in")

# Distance above which the best match is treated as "not relevant".
# Calibrated on 10 test questions (rag_try.py, 2026-12): in-scope best matches were
# 0.33-0.56, out-of-scope 0.83-0.90, so 0.70 sits in the gap. Small sample: re-check
# with the 30-40 question evaluation set.
RELEVANCE_MAX_DISTANCE = 0.70

_collection = None


def _get_collection():
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _collection = client.get_collection(COLLECTION)
    return _collection


def retrieve_guidance(query, k=4, topic=None):
    query = (query or "").strip()
    if not query:
        return {"ok": False, "error": "Empty query."}
    if topic is not None and topic not in TOPICS:
        return {"ok": False, "error": f"Unknown topic '{topic}'. Use one of {TOPICS} or None."}
    try:
        col = _get_collection()
    except Exception:
        return {"ok": False,
                "error": "Knowledge base not built. Run: python src\\rag_ingest.py"}

    where = {"topic": topic} if topic else None
    try:
        res = col.query(query_texts=[query], n_results=k, where=where)
    except Exception as e:
        return {"ok": False, "error": f"Retrieval failed: {e}"}

    chunks = []
    for text, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        chunks.append({"text": text, "title": meta["title"], "url": meta["url"],
                       "topic": meta["topic"], "fetched": meta.get("fetched", ""),
                       "chunk_index": meta["chunk_index"], "distance": round(float(dist), 3)})

    relevant = True
    if RELEVANCE_MAX_DISTANCE is not None:
        relevant = bool(chunks) and chunks[0]["distance"] <= RELEVANCE_MAX_DISTANCE

    return {"ok": True, "relevant": relevant, "chunks": chunks,
            "note": ("These passages are Airbnb's own hosting guidance (airbnb.co.in pages). "
                     "They are advice, not evidence that an action improves results, and "
                     "pages may have changed since they were fetched.")}
