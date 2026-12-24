import sys

from rag_tool import retrieve_guidance

q = " ".join(sys.argv[1:]) or "Which categories do guests rate a stay on?"
r = retrieve_guidance(q, k=3)

print("question:", q)
if not r["ok"]:
    print("ERROR:", r["error"])
    sys.exit(1)
print("relevant:", r["relevant"])
for c in r["chunks"]:
    print(f"\n--- distance {c['distance']} | {c['title']} (chunk {c['chunk_index']})")
    print(c["text"].encode("cp1252", "replace").decode("cp1252"))