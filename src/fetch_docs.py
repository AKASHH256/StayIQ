import json
import re
import time
from datetime import date
from pathlib import Path

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
SOURCES = ROOT / "docs" / "rag_sources.json"
OUT_DIR = ROOT / "data" / "docs"
HEADERS = {"User-Agent": "Mozilla/5.0 (StayIQ portfolio project, personal use)"}


def fetch_text(url):
    r = requests.get(url, headers=HEADERS, timeout=20)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
        tag.decompose()
    for tag in soup.find_all(["a", "span", "strong", "em", "b", "i"]):
        tag.unwrap()      # keep links and bold words inside their sentence
    soup.smooth()         # merge the text pieces that unwrap leaves side by side
    root = soup.find("main") or soup.body
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in root.get_text("\n").splitlines()]
    return "\n".join(ln for ln in lines if ln)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for src in json.loads(SOURCES.read_text(encoding="utf-8")):
        try:
            text = fetch_text(src["url"])
            header = (f"SOURCE: {src['title']}\nURL: {src['url']}\n"
                      f"TOPIC: {src['topic']}\nFETCHED: {date.today()}\n\n")
            (OUT_DIR / f"{src['id']}.txt").write_text(header + text, encoding="utf-8")
            print(f"OK   {src['id']:22} {len(text):>7} chars")
        except Exception as e:
            print(f"FAIL {src['id']:22} {type(e).__name__}: {str(e)[:80]}")
        time.sleep(1)


if __name__ == "__main__":
    main()


