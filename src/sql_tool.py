import re
import sqlite3
import time
from pathlib import Path

ALLOWED_TABLES = {"listings", "reviews"}

BLOCKED_WORDS = [
    "insert", "update", "delete", "drop", "alter", "create",
    "replace", "attach", "detach", "pragma", "vacuum",
    "grant", "revoke", "truncate"
]

ALLOWED_FUNCTIONS = {
    "count", "sum", "avg", "min", "max",
    "round", "lower", "upper", "trim",
    "length", "substr", "coalesce", "ifnull",
    "nullif", "abs", "date", "datetime",
    "strftime", "julianday", "replace",
    "instr", "typeof", "group_concat"
}

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "stayiq.db"
MAX_ROWS = 200
TIMEOUT_SECONDS = 5


def validate_sql(sql: str) -> tuple[bool, str]:
    """Validate SQL before execution. Returns (is_ok, message)."""
    s = sql.strip().rstrip(";").strip()
    low = s.lower()

    if not low.startswith("select"):
        return False, "Only SELECT queries are allowed."

    if ";" in s:
        return False, "Multiple statements are not allowed."

    for word in BLOCKED_WORDS:
        if re.search(rf"\b{word}\b", low):
            return False, f"Blocked keyword: {word}"

    # Extract tables after FROM / JOIN
    tables = re.findall(r"\b(?:from|join)\s+([a-z_][a-z0-9_]*)", low)
    bad = [t for t in tables if t not in ALLOWED_TABLES]
    if bad:
        return False, f"Table not allowed: {bad}"

    return True, "OK"


def authorizer(action, arg1, arg2, db_name, source):
    """SQLite authorizer: allow only SELECT + approved functions + approved tables."""
    if action == sqlite3.SQLITE_SELECT:
        return sqlite3.SQLITE_OK

    if action == sqlite3.SQLITE_FUNCTION:
        func_name = (arg1 or arg2 or "").lower()
        if func_name in ALLOWED_FUNCTIONS:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    if action == sqlite3.SQLITE_READ:
        if arg1 in ALLOWED_TABLES:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    return sqlite3.SQLITE_DENY


def run_query(sql: str) -> dict:
    """Execute a validated, read-only SQL query with safety limits."""
    ok, msg = validate_sql(sql)
    if not ok:
        return {"ok": False, "error": msg}

    conn = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)
    conn.set_authorizer(authorizer)

    start = time.time()

    def progress_handler():
        return 1 if time.time() - start > TIMEOUT_SECONDS else 0

    conn.set_progress_handler(progress_handler, 10000)

    try:
        cur = conn.execute(sql)
        rows = cur.fetchmany(MAX_ROWS + 1)
        cols = [desc[0] for desc in cur.description] if cur.description else []

        return {
            "ok": True,
            "columns": cols,
            "rows": rows[:MAX_ROWS],
            "truncated": len(rows) > MAX_ROWS
        }
    except sqlite3.Error as e:
        return {"ok": False, "error": f"SQL error: {e}"}
    finally:
        conn.close()


SCHEMA_DESCRIPTION = """
Database: SQLite, read-only. Tables: listings, reviews.

TABLE listings (one row per Asheville listing; 2865 rows; scraped 2026-09-19)
- id (primary key), name
- neighbourhood_cleansed, latitude, longitude
- property_type, room_type
- accommodates, bedrooms, beds, bathrooms, bathrooms_text
- price: quoted asking price per night in USD near scrape date.
  Not a year-round rate. NULL for 301 listings.
- review_scores_rating, review_scores_cleanliness,
  review_scores_location, review_scores_value
- number_of_reviews, reviews_per_month
- host_is_superhost, instant_bookable
- minimum_nights, amenities, amenity_count
- amenity flags: hot_tub, pool, ev_charger, indoor_fireplace,
  air_conditioning, washer_any, dishwasher, pets_allowed,
  workspace, bathtub, patio_or_balcony, mountain_view

TABLE reviews (351013 rows)
- listing_id, review_id, date, comments, comments_clean, comment_len

NOT AVAILABLE:
Bookings, revenue, occupancy, host identity, reviewer identity.

Prices are skewed by a few expensive listings. Mention this when
reporting averages.
"""


def get_schema() -> str:
    return SCHEMA_DESCRIPTION