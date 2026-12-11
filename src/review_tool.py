import json
import os
import re
import sqlite3
import time
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from sql_tool import DB_PATH

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env", override=True)
CACHE_PATH = ROOT / "data" / "cache" / "verdicts.json"
MODEL = "openai/gpt-oss-20b"
MAX_VERIFY = 40

THEMES = {
    "cleanliness": r"\b(clean\w*|spotless|dirty|dust\w*|stain\w*|smell\w*|odor|tidy|filthy|mold\w*|roach\w*)\b",
    "location": r"\b(location|walk\w*|downtown|close to|near|minutes from|minute drive|neighborhood)\b",
    "communication": r"\b(communicat\w+|responsive|respond\w*|repl(?:y|ied)|messag\w+|instructions)\b",
    "checkin": r"\b(check[- ]?in|check[- ]?out|lockbox|keypad|key|arriv\w+)\b",
    "noise": r"\b(nois\w+|loud\w*|quiet|thin walls|traffic|barking)\b",
    "comfort": r"\b(bed|beds|comfortable|comfy|mattress|pillow\w*|sleep\w*|cozy|heat\w*)\b",
    "value": r"\b(value|price\w*|worth|expensive|cheap|overpriced|affordable)\b",
    "amenities": r"\b(kitchen|hot tub|pool|wifi|tv|parking|coffee|washer|fire pit)\b",
}

SYSTEM = (
    "You label one sentence from a short-term rental guest review. "
    'Reply with JSON only, no other text: {"on_topic": true or false, '
    '"sentiment": "pos" or "neu" or "neg"}. '
    "on_topic is true only if the sentence genuinely discusses the given theme, "
    "not just a passing word match. sentiment is the guest's attitude toward that "
    "theme in this sentence. If on_topic is false, sentiment must be neu."
)

_sia = SentimentIntensityAnalyzer()
_client = None


def _get_client():
    global _client
    if _client is None and os.environ.get("GROQ_API_KEY"):
        _client = Groq(api_key=os.environ["GROQ_API_KEY"])
    return _client


def load_reviews(listing_id):
    conn = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)
    try:
        return conn.execute(
            "SELECT review_id, comments_clean FROM reviews WHERE listing_id = ?",
            (int(listing_id),)).fetchall()
    finally:
        conn.close()


def tag_sentences(reviews):
    items = []
    for review_id, text in reviews:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text or "")]
        for idx, s in enumerate(sentences):
            if len(s) < 15:
                continue
            low = s.lower()
            found = [t for t, p in THEMES.items() if re.search(p, low)]
            if found:
                score = _sia.polarity_scores(s)["compound"]
                for t in found:
                    items.append({"review_id": review_id, "idx": idx, "theme": t,
                                  "sentence": s, "compound": score})
    return items


def llm_verify(sentence, theme):
    client = _get_client()
    if client is None:
        return None, None
    try:
        r = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": f"Theme: {theme}\nSentence: {sentence}"}],
            temperature=0, max_completion_tokens=600)
        m = re.search(r"\{.*\}", r.choices[0].message.content or "", re.S)
        d = json.loads(m.group(0))
        return bool(d["on_topic"]), str(d["sentiment"]).lower()
    except Exception:
        return None, None


def review_summary(listing_id, max_verify=MAX_VERIFY):
    reviews = load_reviews(listing_id)
    if not reviews:
        return {"ok": False, "error": f"No reviews found for listing {listing_id}."}

    notes = ["Complaint counts include only sentences that VADER flagged as negative "
             "and an LLM then confirmed; complaints phrased neutrally can be missed.",
             "Theme counts can overlap; use distinct_complaint_sentences for the total."]
    if len(reviews) < 10:
        notes.append(f"Only {len(reviews)} reviews; theme results are weak evidence.")

    items = tag_sentences(reviews)
    themes = {}
    for it in items:
        t = themes.setdefault(it["theme"], {"mentions": 0, "positive": 0,
                                            "confirmed": 0, "unverified": 0,
                                            "examples": []})
        t["mentions"] += 1
        if it["compound"] >= 0.05:
            t["positive"] += 1

    candidates = sorted((i for i in items if i["compound"] <= -0.05),
                        key=lambda i: i["compound"])
    check, skipped = candidates[:max_verify], candidates[max_verify:]
    if skipped:
        notes.append(f"{len(skipped)} negative-looking sentences were not verified "
                     f"(limit {max_verify}).")

    cache = json.loads(CACHE_PATH.read_text()) if CACHE_PATH.exists() else {}
    calls = 0
    confirmed_ids = set()
    for it in check:
        key = f"{int(listing_id)}|{it['review_id']}|{it['idx']}|{it['theme']}"
        if key not in cache:
            verdict = llm_verify(it["sentence"], it["theme"])
            calls += 1
            time.sleep(0.3)
            if verdict[0] is not None:
                cache[key] = list(verdict)
        verdict = cache.get(key)
        t = themes[it["theme"]]
        if verdict is None:
            t["unverified"] += 1
        elif verdict[0] and verdict[1] == "neg":
            t["confirmed"] += 1
            confirmed_ids.add((it["review_id"], it["idx"]))
            if len(t["examples"]) < 3:
                t["examples"].append(it["sentence"][:200])
    for it in skipped:
        themes[it["theme"]]["unverified"] += 1

    if calls:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        CACHE_PATH.write_text(json.dumps(cache))

    out = {name: {"mentions": t["mentions"],
                  "positive_share_vader": round(t["positive"] / t["mentions"], 2),
                  "confirmed_complaints": t["confirmed"],
                  "unverified_candidates": t["unverified"],
                  "examples": t["examples"]}
           for name, t in themes.items()}
    return {"ok": True, "listing_id": int(listing_id), "n_reviews": len(reviews),
            "themes": out, "distinct_complaint_sentences": len(confirmed_ids),
            "llm_calls": calls, "notes": notes}