"""Unit tests. No training, no files, no data on disk — milliseconds."""
import pandas as pd
import pytest
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.train import validate_columns


def test_accepts_a_complete_dataframe():
    df = pd.DataFrame([{
        "company_size": 100, "pages_viewed": 5, "emails_opened": 2,
        "demo_requested": 1, "days_since_first_touch": 10, "converted": 1,
    }])
    assert validate_columns(df) is df


def test_rejects_a_renamed_column():
    df = pd.DataFrame([{
        "company_size": 100, "pages_viewed": 5, "emails_opened": 2,
        "demo_requested": 1, "days_since_first_touch": 10,
        "did_convert": 1,                     # renamed upstream in the CRM
    }])
    with pytest.raises(ValueError, match="converted"):
        validate_columns(df)
