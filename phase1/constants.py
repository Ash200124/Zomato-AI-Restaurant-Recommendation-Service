"""
Constants for Phase 1 — Zomato dataset loading and schema.
"""

# Hugging Face dataset identifier (ARCHITECTURE.md)
DATASET_ID = "ManikaSaini/zomato-restaurant-recommendation"

# Expected minimum row count (from dataset card)
EXPECTED_MIN_ROWS = 50_000

# Column name variants we accept for city and price (dataset schema may vary)
CITY_COLUMN_CANDIDATES = ("city", "City", "location", "Location", "address")
PRICE_COLUMN_CANDIDATES = (
    "price_range",
    "price",
    "approx_cost(for two people)",
    "approx_cost",
    "cost",
    "average_cost",
)

# Normalized column names used after cleaning (pipeline contract)
COLUMN_CITY = "city"
COLUMN_PRICE = "price_range"

# Price normalization: map string or numeric to 1–4 scale
PRICE_LEVEL_MAP = {
    "low": 1,
    "medium": 2,
    "high": 3,
    "1": 1,
    "2": 2,
    "3": 3,
    "4": 4,
    1: 1,
    2: 2,
    3: 3,
    4: 4,
}
