"""Try the retriever on test questions. Run:  python src\rag_try.py"""
from rag_tool import retrieve_guidance

QUESTIONS = [
    ("in scope", "How should I set the price for a new listing with no reviews?"),
    ("in scope", "How quickly should hosts reply to guest messages?"),
    ("in scope", "Which categories do guests rate a stay on?"),
    ("in scope", "How do I keep the place clean between guests?"),
    ("in scope", "What discounts can I offer to attract my first guests?"),
    ("in scope", "How do smart locks help with check-in?"),
    ("in scope", "What happens if a host gets repeated low ratings?"),
    ("weak", "What should I do about noise complaints from guests?"),
    ("out of scope", "How do I install solar panels on my roof?"),
    ("out of scope", "What is the capital of France?"),
]


def safe(text):
    return text.encode("cp1252", "replace").decode("cp1252")


for kind, q in QUESTIONS:
    r = retrieve_guidance(q, k=3)
    print(f"[{kind}] {q}")
    if r["ok"]:
        print("   relevant:", r["relevant"])
    if not r["ok"]:
        print("   ERROR:", r["error"], "\n")
        continue
    for c in r["chunks"]:
        first_line = c["text"].split("\n")[1] if "\n" in c["text"] else c["text"]
        print(f"   {c['distance']:.3f} | {c['title']} (chunk {c['chunk_index']}) | {safe(first_line[:70])}")
    print()
