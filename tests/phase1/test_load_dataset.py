"""
Phase 1 / Step 1 — Test cases for loading, validating, and cleaning the Zomato dataset.
"""

import pytest
import pandas as pd

from phase1.load_dataset import (
    load_zomato_dataset,
    validate_dataset,
    clean_and_normalize,
    load_and_prepare_dataset,
)
from phase1.constants import (
    COLUMN_CITY,
    COLUMN_PRICE,
    DATASET_ID,
    CITY_COLUMN_CANDIDATES,
    PRICE_COLUMN_CANDIDATES,
)


# --- Fixtures: minimal DataFrames for unit tests ---


@pytest.fixture
def df_with_city_and_price():
    """DataFrame with columns that match our city/price candidates."""
    return pd.DataFrame({
        "city": ["Bangalore", " Mumbai ", "Delhi"],
        "price_range": ["2", "3", "1"],
        "name": ["R1", "R2", "R3"],
        "rating": [4.2, 4.5, 3.8],
    })


@pytest.fixture
def df_alternative_column_names():
    """DataFrame using alternative column names (Location, approx_cost)."""
    return pd.DataFrame({
        "Location": ["Chennai", "  Kolkata  "],
        "approx_cost": ["300", "500"],
        "restaurant": ["A", "B"],
    })


@pytest.fixture
def df_empty():
    return pd.DataFrame(columns=["city", "price_range"])


@pytest.fixture
def df_all_nulls_city():
    """DataFrame where city column is entirely null."""
    return pd.DataFrame({
        "city": [None, None],
        "price_range": ["1", "2"],
    })


@pytest.fixture
def df_missing_required_columns():
    """DataFrame with no city or price-like columns."""
    return pd.DataFrame({
        "id": [1, 2],
        "name": ["X", "Y"],
    })


# --- Tests: validate_dataset ---


class TestValidateDataset:
    """Tests for validate_dataset()."""

    def test_valid_dataset_passes(self, df_with_city_and_price):
        is_valid, errors = validate_dataset(df_with_city_and_price)
        assert is_valid is True
        assert errors == []

    def test_empty_dataframe_fails(self, df_empty):
        is_valid, errors = validate_dataset(df_empty)
        assert is_valid is False
        assert any("empty" in e.lower() for e in errors)

    def test_none_fails(self):
        is_valid, errors = validate_dataset(None)
        assert is_valid is False
        assert len(errors) >= 1

    def test_not_dataframe_fails(self):
        is_valid, errors = validate_dataset([1, 2, 3])
        assert is_valid is False
        assert any("DataFrame" in e for e in errors)

    def test_missing_city_column_fails(self, df_missing_required_columns):
        is_valid, errors = validate_dataset(df_missing_required_columns)
        assert is_valid is False
        assert any("city" in e.lower() for e in errors)

    def test_missing_price_column_fails(self):
        df = pd.DataFrame({"city": ["A"], "name": ["X"]})
        is_valid, errors = validate_dataset(df)
        assert is_valid is False
        assert any("price" in e.lower() for e in errors)

    def test_all_nulls_city_fails(self, df_all_nulls_city):
        is_valid, errors = validate_dataset(df_all_nulls_city)
        assert is_valid is False
        assert any("null" in e.lower() for e in errors)

    def test_alternative_column_names_pass(self, df_alternative_column_names):
        is_valid, errors = validate_dataset(df_alternative_column_names)
        assert is_valid is True
        assert errors == []


# --- Tests: clean_and_normalize ---


class TestCleanAndNormalize:
    """Tests for clean_and_normalize()."""

    def test_adds_normalized_city_column(self, df_with_city_and_price):
        result = clean_and_normalize(df_with_city_and_price)
        assert COLUMN_CITY in result.columns
        assert list(result[COLUMN_CITY]) == ["bangalore", "mumbai", "delhi"]

    def test_adds_normalized_price_column(self, df_with_city_and_price):
        result = clean_and_normalize(df_with_city_and_price)
        assert COLUMN_PRICE in result.columns
        assert list(result[COLUMN_PRICE]) == [2, 3, 1]

    def test_does_not_mutate_original(self, df_with_city_and_price):
        original_cities = df_with_city_and_price["city"].tolist()
        clean_and_normalize(df_with_city_and_price)
        assert df_with_city_and_price["city"].tolist() == original_cities

    def test_alternative_columns_normalized(self, df_alternative_column_names):
        result = clean_and_normalize(df_alternative_column_names)
        assert COLUMN_CITY in result.columns
        assert list(result[COLUMN_CITY]) == ["chennai", "kolkata"]
        assert COLUMN_PRICE in result.columns
        # "300", "500" not in PRICE_LEVEL_MAP so kept as-is (string)
        assert result[COLUMN_PRICE].tolist() == ["300", "500"]

    def test_price_string_low_medium_high_mapped(self):
        df = pd.DataFrame({
            "city": ["A"],
            "price_range": ["low"],
        })
        result = clean_and_normalize(df)
        assert result[COLUMN_PRICE].iloc[0] == 1

        df2 = pd.DataFrame({"city": ["A"], "price_range": ["medium"]})
        result2 = clean_and_normalize(df2)
        assert result2[COLUMN_PRICE].iloc[0] == 2

    def test_price_numeric_1_to_4_preserved(self):
        df = pd.DataFrame({
            "city": ["A", "B"],
            "price_range": [1, 4],
        })
        result = clean_and_normalize(df)
        assert list(result[COLUMN_PRICE]) == [1, 4]

    def test_always_returns_normalized_columns_even_when_source_missing(self):
        """Contract: normalized 'city' and 'price_range' always present; NA if source not detected."""
        df = pd.DataFrame({"id": [1, 2], "name": ["A", "B"]})
        result = clean_and_normalize(df)
        assert COLUMN_CITY in result.columns
        assert COLUMN_PRICE in result.columns
        assert result[COLUMN_CITY].isna().all()
        assert result[COLUMN_PRICE].isna().all()


# --- Tests: load_zomato_dataset (mocked to avoid network) ---


class TestLoadZomatoDataset:
    """Tests for load_zomato_dataset() using mocked Hugging Face API."""

    def test_load_returns_dataframe(self, monkeypatch):
        """load_zomato_dataset returns a pandas DataFrame when HF returns a dataset."""

        class MockDataset:
            def to_pandas(self):
                return pd.DataFrame({"city": ["A"], "price_range": [1]})

        class MockDatasetDict(dict):
            def __init__(self):
                super().__init__({"train": MockDataset()})

        def mock_load(*, path, streaming=False, **kwargs):
            return MockDatasetDict()

        monkeypatch.setattr("phase1.load_dataset.hf_load_dataset", mock_load)
        df = load_zomato_dataset()
        assert isinstance(df, pd.DataFrame)
        assert "city" in df.columns
        assert "price_range" in df.columns

    def test_load_uses_given_dataset_id(self, monkeypatch):
        captured = {}

        def mock_load(*, path, streaming=False, **kwargs):
            captured["path"] = path
            return {"train": type("DS", (), {"to_pandas": lambda self: pd.DataFrame()})()}

        monkeypatch.setattr("phase1.load_dataset.hf_load_dataset", mock_load)
        load_zomato_dataset(dataset_id="custom/other-dataset")
        assert captured["path"] == "custom/other-dataset"


# --- Tests: load_and_prepare_dataset (integration of load + validate + clean) ---


class TestLoadAndPrepareDataset:
    """Tests for load_and_prepare_dataset() with mocked load."""

    def test_validate_true_raises_on_invalid_data(self, monkeypatch):
        """When validate=True and loaded data has no city/price columns, raises ValueError."""

        def mock_load(*, path, streaming=False, **kwargs):
            return {"train": type("DS", (), {"to_pandas": lambda self: pd.DataFrame({"id": [1]})})()}

        monkeypatch.setattr("phase1.load_dataset.hf_load_dataset", mock_load)
        with pytest.raises(ValueError) as exc_info:
            load_and_prepare_dataset(validate=True)
        assert "validation failed" in str(exc_info.value).lower()

    def test_returns_clean_dataframe_with_normalized_columns(self, monkeypatch):
        def mock_load(*, path, streaming=False, **kwargs):
            return {
                "train": type(
                    "DS",
                    (),
                    {
                        "to_pandas": lambda self: pd.DataFrame({
                            "city": ["  Bangalore  "],
                            "price_range": ["2"],
                            "name": ["R1"],
                        })
                    },
                )()
            }

        monkeypatch.setattr("phase1.load_dataset.hf_load_dataset", mock_load)
        df = load_and_prepare_dataset(validate=True)
        assert isinstance(df, pd.DataFrame)
        assert COLUMN_CITY in df.columns
        assert COLUMN_PRICE in df.columns
        assert df[COLUMN_CITY].iloc[0] == "bangalore"
        assert df[COLUMN_PRICE].iloc[0] == 2


# --- Constants / config ---


class TestConstants:
    """Sanity checks for Phase 1 constants."""

    def test_dataset_id_matches_architecture(self):
        assert DATASET_ID == "ManikaSaini/zomato-restaurant-recommendation"

    def test_city_and_price_candidates_non_empty(self):
        assert len(CITY_COLUMN_CANDIDATES) >= 1
        assert len(PRICE_COLUMN_CANDIDATES) >= 1
