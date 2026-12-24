"""Build the StayIQ knowledge base: clean -> chunk -> embed -> store in ChromaDB.

Run from the project root:  python src\rag_ingest.py
"""
import re
from pathlib import Path

import chromadb

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "data" / "docs"
CHROMA_DIR = ROOT / "data" / "chroma"
COLLECTION = "hosting_guidance"

CHUNK_WORDS = 150     # small embedding models read ~200 words at most
OVERLAP_WORDS = 30    # shared text between neighbouring chunks
MIN_BODY_CHARS = 500  # shorter than this = failed download, skip it

END_MARKERS = ("Related articles", "You might also like", "Was this helpful?",
               "Did this help?", "Information contained in this article may have changed")
NAV_LABELS = {"Professional Hosting", "Hosting efficiently", "Controlling your pricing",
              "Combining discounts and rule-sets", "Combining rule-sets, promotions and discounts", "Updating settings and availability",
              "Growing your business", "Maintaining quality", "Reactivating a listing"}
JUNK_LINES = {"By", "Airbnb", "on", "Updated"}
DATE_LINE = re.compile(r"^\d{1,2} [A-Z][a-z]{2} \d{4}$")


def parse_doc(path):
    """Split a saved page into (metadata dict, body text)."""
    raw = path.read_text(encoding="utf-8")
    head, _, body = raw.partition("\n\n")
    meta = {}
    for line in head.splitlines():
        key, _, value = line.partition(": ")
        meta[key.strip().lower()] = value.strip()
    return meta, body


def clean_body(body):
    """Keep the article text; drop menus, dates and the 'related articles' tail."""
    lines = []
    for ln in body.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        if ln.startswith(END_MARKERS):
            break
        if ln in NAV_LABELS or ln in JUNK_LINES or DATE_LINE.match(ln):
            continue
        lines.append(ln)
    return lines


def chunk_lines(lines, target=CHUNK_WORDS, overlap=OVERLAP_WORDS):
    """Group lines into ~target-word chunks; each chunk starts with the last
    ~overlap words of the previous one so an idea is not cut in half."""
    chunks, cur, n = [], [], 0
    for ln in lines:
        w = len(ln.split())
        if cur and n + w > target:
            text = "\n".join(cur)
            chunks.append(text)
            tail = " ".join(text.split()[-overlap:])   # last ~overlap words
            cur, n = [tail], len(tail.split())
        cur.append(ln)
        n += w
    if cur:
        chunks.append("\n".join(cur))
    return chunks


def build():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection(COLLECTION)   # rebuild from scratch each time
    except Exception:
        pass
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

    ids, docs, metas, report = [], [], [], []
    for path in sorted(DOCS_DIR.glob("*.txt")):
        meta, body = parse_doc(path)
        lines = clean_body(body)
        n_chars = sum(len(ln) for ln in lines)
        if n_chars < MIN_BODY_CHARS:
            report.append(f"SKIP {path.stem}: only {n_chars} chars of text")
            continue
        chunks = chunk_lines(lines)
        title = meta.get("source", path.stem)
        for i, chunk in enumerate(chunks):
            ids.append(f"{path.stem}-{i}")
            docs.append(f"{title}\n{chunk}")
            metas.append({"doc_id": path.stem, "title": title,
                          "url": meta.get("url", ""), "topic": meta.get("topic", ""),
                          "fetched": meta.get("fetched", ""), "chunk_index": i})
        words = [len(c.split()) for c in chunks]
        report.append(f"OK   {path.stem:22} {len(chunks):>2} chunks | "
                      f"words per chunk: min {min(words)}, max {max(words)}")
    if ids:
        col.add(ids=ids, documents=docs, metadatas=metas)
    return {"chunks_stored": col.count(), "report": report}


if __name__ == "__main__":
    result = build()
    for line in result["report"]:
        print(line)
    print("chunks stored:", result["chunks_stored"])
