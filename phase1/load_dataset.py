"""
Phase 1 — Step 1: Load, validate, and clean the Zomato dataset from Hugging Face.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from datasets import load_dataset as hf_load_dataset

from phase1.constants import (
    DATASET_ID,
    CITY_COLUMN_CANDIDATES,
    PRICE_COLUMN_CANDIDATES,
    COLUMN_CITY,
    COLUMN_PRICE,
    PRICE_LEVEL_MAP,
)


def _detect_column(df: pd.DataFrame, candidates: tuple[str, ...]) -> Optional[str]:
    """Return the first column name from candidates that exists in the DataFrame."""
    for name in candidates:
        if name in df.columns:
            return name
    return None


def load_zomato_dataset(
    dataset_id: str = DATASET_ID,
    split: Optional[str] = None,
    use_streaming: bool = False,
):
    """
    Load the Zomato dataset from Hugging Face.

    Args:
        dataset_id: Hugging Face dataset identifier.
        split: Dataset split to load (e.g. 'train'). If None, loads the default split.
        use_streaming: If True, use streaming mode for large datasets.

    Returns:
        pandas DataFrame. If the HF dataset has multiple splits and split is None,
        the first split (e.g. 'train') is used.
    """
    kwargs = {"path": dataset_id}
    if use_streaming:
        kwargs["streaming"] = True

    ds = hf_load_dataset(**kwargs)

    # DatasetDict has splits like 'train'; single Dataset has no splits
    if hasattr(ds, "keys"):
        split_name = split or list(ds.keys())[0]
        ds = ds[split_name]

    if use_streaming:
        # Streaming: consume to list then to DataFrame (for compatibility)
        rows = list(ds)
        return pd.DataFrame(rows)
    return ds.to_pandas()


def validate_dataset(df: pd.DataFrame) -> tuple[bool, list[str]]:
    """
    Validate the loaded dataset: row count, required columns, basic dtypes.

    Required for pipeline: columns that map to city and price (or price_range).

    Returns:
        (is_valid, list of error messages). Empty list means valid.
    """
    errors = []

    if df is None or not isinstance(df, pd.DataFrame):
        errors.append("Dataset must be a pandas DataFrame")
        return False, errors

    if df.empty:
        errors.append("Dataset is empty")
        return False, errors

    city_col = _detect_column(df, CITY_COLUMN_CANDIDATES)
    price_col = _detect_column(df, PRICE_COLUMN_CANDIDATES)

    if city_col is None:
        errors.append(
            f"Missing city-like column. Expected one of: {CITY_COLUMN_CANDIDATES}. "
            f"Found columns: {list(df.columns)}"
        )
    if price_col is None:
        errors.append(
            f"Missing price-like column. Expected one of: {PRICE_COLUMN_CANDIDATES}. "
            f"Found columns: {list(df.columns)}"
        )

    # Check for excessive nulls in key columns
    if city_col and df[city_col].isna().all():
        errors.append(f"Column '{city_col}' is entirely null")
    if price_col and df[price_col].isna().all():
        errors.append(f"Column '{price_col}' is entirely null")

    return len(errors) == 0, errors


def clean_and_normalize(
    df: pd.DataFrame,
    city_column: Optional[str] = None,
    price_column: Optional[str] = None,
) -> pd.DataFrame:
    """
    Clean and normalize the dataset: strip/lowercase city, normalize price to consistent scale.

    Args:
        df: Raw DataFrame from load_zomato_dataset.
        city_column: Name of city column. If None, auto-detected.
        price_column: Name of price column. If None, auto-detected.

    Returns:
        New DataFrame with normalized 'city' and 'price_range' columns added or overwritten.
        Original columns are retained; normalized names match COLUMN_CITY and COLUMN_PRICE.
        If a source column cannot be detected, that normalized column is still present but
        filled with pd.NA so the contract is always satisfied.
    """
    df = df.copy()

    city_col = city_column or _detect_column(df, CITY_COLUMN_CANDIDATES)
    price_col = price_column or _detect_column(df, PRICE_COLUMN_CANDIDATES)

    if city_col:
        # Strip whitespace, lowercase for consistent matching later
        s = df[city_col].astype(str).str.strip().str.lower()
        s = s.replace("nan", pd.NA)
        df[COLUMN_CITY] = s
    else:
        df[COLUMN_CITY] = pd.NA

    if price_col:
        # Normalize to 1–4 scale where possible; otherwise keep original as string
        def _normalize_price(val):
            if pd.isna(val):
                return None
            v = val
            if isinstance(v, str):
                v = v.strip().lower().replace(" ", "")
            if v in PRICE_LEVEL_MAP:
                return PRICE_LEVEL_MAP[v]
            try:
                n = int(float(v))
                if 1 <= n <= 4:
                    return n
            except (ValueError, TypeError):
                pass
            return v  # keep original if not mappable

        df[COLUMN_PRICE] = df[price_col].apply(_normalize_price)
    else:
        df[COLUMN_PRICE] = pd.NA

    return df


def load_and_prepare_dataset(
    dataset_id: str = DATASET_ID,
    split: Optional[str] = None,
    use_streaming: bool = False,
    validate: bool = True,
) -> pd.DataFrame:
    """
    Load the Zomato dataset, validate it, and return a clean normalized DataFrame.

    This is the main entry point for Step 1.

    Args:
        dataset_id: Hugging Face dataset identifier.
        split: Dataset split to load. None = first available split.
        use_streaming: Use streaming load (for memory-constrained environments).
        validate: If True, run validate_dataset and raise ValueError on failure.

    Returns:
        Clean DataFrame with normalized 'city' and 'price_range' columns,
        ready for filtering and recommendation (Step 3/4).
    """
    df = load_zomato_dataset(dataset_id=dataset_id, split=split, use_streaming=use_streaming)
    is_valid, errors = validate_dataset(df)
    if validate and not is_valid:
        raise ValueError("Dataset validation failed: " + "; ".join(errors))
    return clean_and_normalize(df)


