"""Shared test fixtures."""
from pathlib import Path

import pandas as pd
import pytest

RENT_CSV = Path(__file__).resolve().parent.parent / "data" / "rent.csv"

SKIP_NO_DATA = (
    "data/rent.csv not found. It isn't in the repo; "
    "see data/README.md for where to download it."
)


@pytest.fixture(scope="session")
def raw_rent() -> pd.DataFrame:
    """The raw Kaggle listings. Tests that use this skip when the file is missing."""
    if not RENT_CSV.exists():
        pytest.skip(SKIP_NO_DATA)
    return pd.read_csv(RENT_CSV)
