import sqlite3

import numpy as np
import pandas as pd

from sql_tool import DB_PATH

AMENITY_FLAGS = ["hot_tub", "pool", "ev_charger", "indoor_fireplace",
                 "air_conditioning", "washer_any", "dishwasher", "pets_allowed",
                 "workspace", "bathtub", "patio_or_balcony", "mountain_view"]

TYPE_GROUPS = {
    "Entire home": "house", "Entire cabin": "house", "Entire cottage": "house",
    "Entire bungalow": "house", "Entire townhouse": "house",
    "Entire rental unit": "apartment", "Entire condo": "apartment",
    "Entire guest suite": "guest", "Entire guesthouse": "guest",
    "Private room in home": "room", "Room in hotel": "room",
}

WEIGHTS = {"distance": 0.35, "bedrooms": 0.20, "capacity": 0.20,
           "type": 0.15, "amenities": 0.10}

SHOW_COLS = ["id", "name", "property_type", "room_type", "bedrooms",
             "accommodates", "price", "distance_km", "similarity"]


def load_listings():
    conn = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)
    try:
        return pd.read_sql("SELECT * FROM listings", conn)
    finally:
        conn.close()


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def type_similarity(a, b):
    if a == b:
        return 1.0
    ga, gb = TYPE_GROUPS.get(a), TYPE_GROUPS.get(b)
    return 0.5 if ga is not None and ga == gb else 0.0


def find_comparables(listing_id, df, k=10, min_found=5):
    rows = df[df["id"] == listing_id]
    if rows.empty:
                return {"ok": True, "comparables": cand, "n_eligible": 0, "notes": notes}
    sel = rows.iloc[0]
    notes = []

    # Stage 1: eligibility (hard filters, price not used)
    cand = df[(df["id"] != listing_id) & (df["room_type"] == sel["room_type"])].copy()
    cap = cand["accommodates"]
    cand = cand[(cap >= sel["accommodates"] * 0.5) & (cap <= sel["accommodates"] * 2)]
    if pd.notna(sel["bedrooms"]):
        tol = 1 if sel["bedrooms"] <= 4 else 2
        cand = cand[(cand["bedrooms"] - sel["bedrooms"]).abs() <= tol]
    else:
        notes.append("Selected listing has no bedroom value; bedroom filter skipped.")
    
    if pd.notna(sel["minimum_nights"]):
        is_long = cand["minimum_nights"] >= 30
        same_type = is_long == (sel["minimum_nights"] >= 30)
        cand = cand[cand["minimum_nights"].notna() & same_type]
    else:
        notes.append("Selected listing has no minimum_nights; stay-type filter skipped.")



    n_eligible = len(cand)
    if n_eligible == 0:
        notes.append("No eligible comparables found.")
        return {"ok": True, "comparables": pd.DataFrame(columns=SHOW_COLS),
                "n_eligible": 0, "notes": notes}

    # Stage 2: similarity score (soft)
    dist = haversine_km(sel["latitude"], sel["longitude"],
                        cand["latitude"], cand["longitude"])
    s_dist = 1 / (1 + dist / 5)
    s_bed = (1 / (1 + (cand["bedrooms"] - sel["bedrooms"]).abs())).fillna(0.5)
    s_cap = 1 - (cand["accommodates"] - sel["accommodates"]).abs() / np.maximum(
        cand["accommodates"], sel["accommodates"])
    s_type = cand["property_type"].map(lambda t: type_similarity(sel["property_type"], t))
    s_amen = (cand[AMENITY_FLAGS].astype(int).values
              == sel[AMENITY_FLAGS].astype(int).values).mean(axis=1)

    cand["distance_km"] = np.round(dist, 2)
    cand["similarity"] = (WEIGHTS["distance"] * s_dist + WEIGHTS["bedrooms"] * s_bed
                          + WEIGHTS["capacity"] * s_cap + WEIGHTS["type"] * s_type
                          + WEIGHTS["amenities"] * s_amen).round(3)

    top = cand.sort_values("similarity", ascending=False).head(k)
    if len(top) < min_found:
        notes.append(f"Only {len(top)} comparables found (fewer than {min_found}); "
                     "treat price comparison with caution.")
    return {"ok": True, "comparables": top[SHOW_COLS], "n_eligible": n_eligible,
            "notes": notes}

def price_position(listing_id, df, comps):
    sel = df[df["id"] == listing_id].iloc[0]
    prices = comps["price"].dropna()

    if pd.isna(sel["price"]):
        return {"ok": False, "error": "Selected listing has no price in the dataset."}
    if len(prices) < 3:
        return {"ok": False,
                "error": f"Only {len(prices)} comparables have a price; not enough to compare."}

    median = prices.median()
    return {
        "ok": True,
        "listing_price": float(sel["price"]),
        "n_comparables": len(comps),
        "n_with_price": int(len(prices)),
        "median": float(median),
        "q25": float(prices.quantile(0.25)),
        "q75": float(prices.quantile(0.75)),
        "pct_vs_median": float(round((sel["price"] - median) / median * 100, 1)),
        "pct_cheaper": round((prices < sel["price"]).mean() * 100),
    }