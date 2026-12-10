import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from comparables import load_listings

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_PATH = MODEL_DIR / "price_model.joblib"
METRICS_PATH = MODEL_DIR / "price_model_metrics.json"

FLAGS = ["hot_tub", "pool", "ev_charger", "indoor_fireplace", "air_conditioning",
         "washer_any", "dishwasher", "pets_allowed", "workspace", "bathtub",
         "patio_or_balcony", "mountain_view"]
NUM = ["accommodates", "bedrooms", "beds", "bathrooms", "latitude", "longitude",
       "minimum_nights", "amenity_count"] + FLAGS
CAT = ["room_type", "property_type", "neighbourhood_cleansed", "instant_bookable"]


def build_model():
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10), CAT),
    ])
    forest = RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                   random_state=42, n_jobs=-1)
    return TransformedTargetRegressor(
        regressor=Pipeline([("prep", prep), ("model", forest)]),
        func=np.log, inverse_func=np.exp)


def train():
    df = load_listings()
    df = df[df["price"].notna()]
    X_train, X_test, y_train, y_test = train_test_split(
        df[NUM + CAT], df["price"], test_size=0.2, random_state=42)

    model = build_model().fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {
        "model": "RandomForest on log(price)",
        "n_train": len(X_train), "n_test": len(X_test),
        "test_MAE": round(float(mean_absolute_error(y_test, pred)), 1),
        "test_RMSE": round(float(root_mean_squared_error(y_test, pred)), 1),
        "test_R2": round(float(r2_score(y_test, pred)), 3),
    }
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    return metrics


def predict_price(listing_id, df=None):
    if not MODEL_PATH.exists():
        return {"ok": False, "error": "Model not trained yet. Run train() first."}
    df = load_listings() if df is None else df
    rows = df[df["id"] == listing_id]
    if rows.empty:
        return {"ok": False, "error": f"Listing {listing_id} not found"}

    model = joblib.load(MODEL_PATH)
    est = float(model.predict(rows[NUM + CAT])[0])
    actual = rows.iloc[0]["price"]
    metrics = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}
    return {
        "ok": True,
        "estimated_price": round(est, 2),
        "listed_price": None if pd.isna(actual) else float(actual),
        "typical_error_MAE": metrics.get("test_MAE"),
        "note": ("Estimate of the QUOTED nightly asking price from listing "
                 "characteristics. Less reliable for expensive listings. "
                 "Not revenue or demand."),
    }


if __name__ == "__main__":
    print(train())