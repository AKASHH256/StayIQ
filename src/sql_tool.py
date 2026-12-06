import re

ALLOWED_TABLES = {"listings", "reviews"}
BLOCKED_WORDS = ["insert", "update", "delete", "drop", "alter", "create",
                 "replace", "attach", "detach", "pragma", "vacuum"]


def validate_sql(sql):
    """Returns (is_ok, message)."""
    s = sql.strip().rstrip(";").strip()
    low = s.lower()

    if not low.startswith("select"):
        return False, "Only SELECT queries are allowed."
    if ";" in s:
        return False, "Multiple statements are not allowed."
    for word in BLOCKED_WORDS:
        if re.search(rf"\b{word}\b", low):
            return False, f"Blocked keyword: {word}"

    tables = re.findall(r"\b(?:from|join)\s+([a-z_][a-z0-9_]*)", low)
    bad = [t for t in tables if t not in ALLOWED_TABLES]
    if bad:
        return False, f"Table not allowed: {bad}"

    return True, "OK"

    import re
import sqlite3
import time
from pathlib import Path

ALLOWED_TABLES = {"listings", "reviews"}
BLOCKED_WORDS = ["insert", "update", "delete", "drop", "alter", "create",
                 "replace", "attach", "detach", "pragma", "vacuum"]

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "stayiq.db"
MAX_ROWS = 200
TIMEOUT_SECONDS = 5


def validate_sql(sql):
    """Returns (is_ok, message)."""
    s = sql.strip().rstrip(";").strip()
    low = s.lower()

    if not low.startswith("select"):
        return False, "Only SELECT queries are allowed."
    if ";" in s:
        return False, "Multiple statements are not allowed."
    for word in BLOCKED_WORDS:
        if re.search(rf"\b{word}\b", low):
            return False, f"Blocked keyword: {word}"

    tables = re.findall(r"\b(?:from|join)\s+([a-z_][a-z0-9_]*)", low)
    bad = [t for t in tables if t not in ALLOWED_TABLES]
    if bad:
        return False, f"Table not allowed: {bad}"

    return True, "OK"


def run_query(sql):
    ok, msg = validate_sql(sql)
    if not ok:
        return {"ok": False, "error": msg}

    conn = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)
    start = time.time()

    def stop_if_slow():
        return 1 if time.time() - start > TIMEOUT_SECONDS else 0

    conn.set_progress_handler(stop_if_slow, 10000)

    try:
        cur = conn.execute(sql)
        rows = cur.fetchmany(MAX_ROWS + 1)
        cols = [d[0] for d in cur.description]
    except sqlite3.Error as e:
        return {"ok": False, "error": f"SQL error: {e}"}
    finally:
        conn.close()

    return {"ok": True, "columns": cols, "rows": rows[:MAX_ROWS],
            "truncated": len(rows) > MAX_ROWS}
def authorizer(action, arg1, arg2, db_name, source):
    if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_READ:
        return sqlite3.SQLITE_OK if arg1 in ALLOWED_TABLES else sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_DENY


def run_query(sql):
    ok, msg = validate_sql(sql)
    if not ok:
        return {"ok": False, "error": msg}

    conn = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)
    conn.set_authorizer(authorizer)
    start = time.time()

    def stop_if_slow():
        return 1 if time.time() - start > TIMEOUT_SECONDS else 0

    conn.set_progress_handler(stop_if_slow, 10000)

    try:
        cur = conn.execute(sql)
        rows = cur.fetchmany(MAX_ROWS + 1)
        cols = [d[0] for d in cur.description]
    except sqlite3.Error as e:
        return {"ok": False, "error": f"SQL error: {e}"}
    finally:
        conn.close()

    return {"ok": True, "columns": cols, "rows": rows[:MAX_ROWS],
            "truncated": len(rows) > MAX_ROWS}