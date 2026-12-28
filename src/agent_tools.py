"""Agent tools: thin wrappers around the four StayIQ tools, plus the JSON schemas the LLM sees."""
import json

from comparables import find_comparables, load_listings, price_position
from price_model import predict_price
from rag_tool import TOPICS, retrieve_guidance
from review_tool import review_summary
from sql_tool import run_query

_listings_cache = None


def _listings():
    global _listings_cache
    if _listings_cache is None:
        _listings_cache = load_listings()
    return _listings_cache


def tool_sql_query(sql):
    return run_query(sql)


def tool_compare_listing(listing_id):
    df = _listings()
    listing_id = int(listing_id)
    r = find_comparables(listing_id, df)
    if not r["ok"]:
        return r
    comps = r["comparables"]
    return {
        "ok": True,
        "n_eligible": r["n_eligible"],
        "notes": r["notes"],
        "comparables": json.loads(comps.to_json(orient="records")),
        "price_position": price_position(listing_id, df, comps),
        "model_estimate": predict_price(listing_id, df),
        "model_estimate_caveat": (
            "The price model was trained on most listings in this dataset, so for this "
            "listing the estimate may be partly in-sample and look more accurate than it "
            "would for a new listing."),
    }


def tool_review_insights(listing_id):
    return review_summary(int(listing_id))


def tool_search_guidance(query, topic=None):
    return retrieve_guidance(query, k=6, topic=topic)


TOOL_FUNCTIONS = {
    "sql_query": tool_sql_query,
    "compare_listing": tool_compare_listing,
    "review_insights": tool_review_insights,
    "search_guidance": tool_search_guidance,
}

TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "sql_query",
        "description": (
            "Run ONE read-only SQLite SELECT on the tables listings and reviews. Use it for "
            "counts, averages, rankings, filters and for finding a listing id by name or "
            "features. At most 200 rows are returned. LIKE is not available: use "
            "instr(lower(column), 'text') > 0 for text search."),
        "parameters": {"type": "object",
                       "properties": {"sql": {"type": "string",
                                              "description": "A single SELECT statement."}},
                       "required": ["sql"]}}},
    {"type": "function", "function": {
        "name": "compare_listing",
        "description": (
            "Compare one listing with similar listings (same room type, similar capacity and "
            "bedrooms, nearby). Returns up to 10 comparables with asking prices, where this "
            "listing's asking price sits against them, and a model estimate of its price. "
            "Use it for questions about pricing position or similar properties."),
        "parameters": {"type": "object",
                       "properties": {"listing_id": {"type": "integer"}},
                       "required": ["listing_id"]}}},
    {"type": "function", "function": {
        "name": "review_insights",
        "description": (
            "Summarise guest review themes for ONE listing: how often each theme is mentioned, "
            "confirmed complaints and example sentences. Themes: cleanliness, location, "
            "communication, checkin, noise, comfort, value, amenities."),
        "parameters": {"type": "object",
                       "properties": {"listing_id": {"type": "integer"}},
                       "required": ["listing_id"]}}},
    {"type": "function", "function": {
        "name": "search_guidance",
        "description": (
            "Search Airbnb's public hosting guidance (pricing, guest experience, ratings, "
            "check-in). Returns passages with source title and URL. This is advice from "
            "Airbnb, not data about this market."),
        "parameters": {"type": "object",
                       "properties": {"query": {"type": "string"},
                                      "topic": {"type": "string", "enum": list(TOPICS),
                                                "description": "Optional topic filter."}},
                       "required": ["query"]}}},
]
