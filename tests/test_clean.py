"""Unit tests for src/clean.py.

Listing text is copied from data/rent.csv. The outlier tests use small
made-up price tables, since they only need Area, Property_Type and Price.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import clean  # noqa: E402


@pytest.mark.parametrize("name, expected", [
    ("1 bedroom mini flat Self Contain for rent iwaya rd Onike Yaba Lagos", "self contain"),
    ("Self Contain for rent Lawanson Surulere Lagos", "self contain"),
    ("1 bedroom mini flat Flat / Apartment for rent Abijo Ajah Lagos", "mini flat"),
    ("3 bedroom Flat / Apartment for rent Gerrard Gerard road Ikoyi Lagos", "flat"),
    ("1 bedroom mini flat Office Space for rent Akoka Yaba Lagos", "office space"),
    ("170.0 square meter Commercial Property for rent Coker Road Shasha Alimosho Lagos",
     "commercial property"),
    # Location text must not decide the type ('shop' inside 'shoprite')
    ("2 bedroom House for rent Behind shoprite Sangotedo Ajah Lagos", "house"),
    ("Land for rent Acme road Ogba Lagos", "land"),
])
def test_property_type(name, expected):
    assert clean.property_type(name) == expected


@pytest.mark.parametrize("name, ptype, expected", [
    ("4 bedroom Commercial Property for rent Lekki Phase 1 Lekki Lagos", "commercial property", 4),
    ("Office Space for rent Awolowo Road Ikoyi Lagos", "office space", 0),
    ("Self Contain for rent Lawanson Surulere Lagos", "self contain", 1),
    ("Duplex for rent Lekki Lagos", "duplex", 4),
    ("3 bedroom Flat / Apartment for rent Akoka Yaba Lagos", "flat", 3),
    # The '1 bedroom mini flat' tag on commercial listings is not a bedroom count
    ("1 bedroom mini flat Office Space for rent Lekki Phase 1 Lekki Lagos", "office space", 0),
    ("1 bedroom mini flat Shop for rent Ojuelegba Surulere Lagos", "shop", 0),
    # A real count on a commercial listing is kept
    ("2 bedroom Office Space for rent Magodo GRA Magodo Kosofe/Ikosi Lagos", "office space", 2),
    # Residential mini flats still count as 1 bedroom
    ("1 bedroom mini flat Flat / Apartment for rent Abijo Ajah Lagos", "mini flat", 1),
])
def test_bedrooms(name, ptype, expected):
    assert clean.bedrooms(name, ptype) == expected


@pytest.mark.parametrize("address, expected", [
    ("Gerrard Gerrard Gerard Road Ikoyi Lagos", "ikoyi"),
    ("Isecom Estate opic Isheri North Magodo Isheri Ojodu Lagos", "ojodu"),
    ("no 24 Emmanuel street Alapere Kosofe Ikosi Lagos", "kosofe/ikosi"),
    ("Oniru Estate Oniru Victoria Island Extension Victoria Island Lagos", "victoria island"),
    ("21 Road Extension 2nd Avenue Festac Amuwo Odofin Lagos", "amuwo odofin"),
    # 'Ikorodu Road' in an Ilupeju address is not Ikorodu
    ("Ikorodu Road PALM GROOVE ESTATE Ikorodu Road(ilupeju) Ilupeju Lagos", "ilupeju"),
    ("Amule Ipaja Lagos Lagos", "ipaja"),
])
def test_area(address, expected):
    assert clean.area(address) == expected


def test_area_falls_back_to_known_area():
    address = "Hakeem Dickson Street Lekki Peninsula Estate 1 Lagos"
    assert clean.area(address, known={"lekki", "ajah"}) == "lekki"


@pytest.mark.parametrize("pid, expected", [
    ("H1190", ("H1190", None)),
    ("170,F2645", ("F2645", "170")),
    ("100,m2,F7526", ("F7526", "100,m2")),
])
def test_split_pid(pid, expected):
    assert clean.split_pid(pid) == expected


@pytest.mark.parametrize("price, unit, value", [
    ("400,000 / year", "year", 400_000),
    ("1,000,000", "none", 1_000_000),
    ("35,000 / sqm", "sqm", 35_000),
])
def test_price(price, unit, value):
    assert clean.price_unit(price) == unit
    assert clean.price_value(price) == value


def test_clean_rules_on_small_frame():
    raw = pd.DataFrame({
        "Price": ["400,000 / year", "400,000 / year", "35,000 / sqm", "2", "4,000,000 / year",
                  "1,000,000"],
        "Pid": ["H1190", "H1190", "H2820", "100,m2,F7526", "1000,F7530", "90,H2039"],
        "Property_name": [
            "1 bedroom mini flat Flat / Apartment for rent Abijo Ajah Lagos",
            "1 bedroom mini flat Flat / Apartment for rent Abijo Ajah Lagos",
            "Commercial Property for rent Sabo Yaba Lagos",
            "Office Space for rent Alausa Ikeja Lagos",
            "Land for rent Acme road Ogba Lagos",
            "2 bedroom Flat / Apartment for rent Soluyi Soluyi Gbagada Lagos",
        ],
        "Address": [
            "Fidiso Estate Abijo Ajah Lagos", "Fidiso Estate Abijo Ajah Lagos",
            "Sabo Sabo Yaba Lagos", "Alausa Ikeja Lagos", "Acme road Ogba Lagos",
            "Josodat Estate Soluyi Soluyi Gbagada Lagos",
        ],
    })
    df, log = clean.clean(raw)

    # duplicate, per-sqm, N2 and land rows are gone
    assert list(df["Pid"]) == ["H1190", "H2039"]
    assert list(df["Pid_extra"].fillna("")) == ["", "90"]
    assert list(df["Price_has_unit"]) == [True, False]
    assert [r for r, b, a in log if b != a] == [
        "drop exact duplicate rows",
        "drop prices per sqm, sqf or day",
        f"drop prices below N{clean.MIN_ANNUAL_PRICE:,}",
        "drop land",
    ]


def _frame(rows):
    """rows: list of (area, type, price)"""
    return pd.DataFrame(rows, columns=["Area", "Property_Type", "Price"])


def test_trim_removes_outliers_in_a_large_group():
    prices = [400_000, 450_000, 500_000, 550_000, 600_000] * 5  # 25 normal rows
    df = _frame([("yaba", "flat", p) for p in prices]
                + [("yaba", "flat", 75_000), ("yaba", "flat", 90_000_000)])
    kept, removed = clean.trim_outliers(df)
    assert len(kept) == 25
    assert sorted(removed["Price"]) == [75_000, 90_000_000]
    assert set(removed["source"]) == {"group"}
    assert dict(zip(removed["Price"], removed["side"])) == {75_000: "low", 90_000_000: "high"}


def test_small_group_uses_type_width_around_its_own_median():
    # 25 cheap mainland mini flats set the type's fence width
    cheap = [("ikorodu", "mini flat", p) for p in [300_000, 350_000, 400_000, 450_000, 500_000] * 5]
    # 5 Ikoyi mini flats around N2m, a normal price there, plus one at N75k
    ikoyi = [("ikoyi", "mini flat", p) for p in [1_800_000, 2_000_000, 2_000_000, 2_200_000, 2_500_000]]
    df = _frame(cheap + ikoyi + [("ikoyi", "mini flat", 75_000)])
    kept, removed = clean.trim_outliers(df)

    bounds = clean.outlier_bounds(df).set_index("Area")
    assert bounds.loc["ikoyi", "source"] == "type"
    assert bounds.loc["ikorodu", "source"] == "group"
    # Absolute type fences would sit near N1m and remove every Ikoyi row
    assert (kept["Area"] == "ikoyi").sum() == 5
    assert list(removed["Price"]) == [75_000]


def test_group_of_one_is_never_trimmed():
    df = _frame([("ikorodu", "duplex", p) for p in [1e6, 1.2e6, 1.4e6] * 7]
                + [("badagry", "duplex", 600_000_000)])
    kept, _ = clean.trim_outliers(df)
    assert (kept["Area"] == "badagry").sum() == 1


def test_zero_iqr_group_falls_back():
    # 20+ rows, almost all the same price: own IQR is 0, so the type width is used
    same = [("yaba", "shop", 500_000)] * 22 + [("yaba", "shop", 600_000)]
    other = [("ikeja", "shop", p) for p in [200_000, 400_000, 600_000, 800_000, 1_000_000] * 5]
    bounds = clean.outlier_bounds(_frame(same + other)).set_index("Area")
    assert bounds.loc["yaba", "source"] == "type"
    kept, _ = clean.trim_outliers(_frame(same + other))
    assert (kept["Area"] == "yaba").sum() == 23  # 600k is not an outlier


def test_log_target_round_trips():
    raw = pd.DataFrame({
        "Price": ["400,000 / year", "1,000,000"],
        "Pid": ["H1190", "90,H2039"],
        "Property_name": [
            "1 bedroom mini flat Flat / Apartment for rent Abijo Ajah Lagos",
            "2 bedroom Flat / Apartment for rent Soluyi Soluyi Gbagada Lagos",
        ],
        "Address": ["Fidiso Estate Abijo Ajah Lagos", "Josodat Estate Soluyi Soluyi Gbagada Lagos"],
    })
    df, _ = clean.clean(raw)
    np.testing.assert_allclose(df["log_price"], np.log1p(df["Price"]))
    np.testing.assert_allclose(np.expm1(df["log_price"]), df["Price"])


def test_log_rows_add_up():
    df, log = clean.clean(pd.read_csv(Path(__file__).resolve().parent.parent / "data" / "rent.csv"))
    for (_, _, after), (_, before, _) in zip(log, log[1:]):
        assert after == before
    assert log[-1][2] == len(df)


def test_zero_width_fences_keep_the_row_they_sit_on():
    # When a type has a single row, its fences have zero width and sit exactly
    # on that row's price. Comparing in naira (after exp) let float rounding
    # put the price a hair outside and drop it.
    prices = [400_000, 1_000_000, 2_700_000, 3_300_000, 7_000_000, 13_000_000, 450_000_000]
    df = _frame([(f"area{i}", f"type{i}", p) for i, p in enumerate(prices)])
    kept, removed = clean.trim_outliers(df)
    assert len(removed) == 0


@pytest.mark.parametrize("name, expected", [
    ("170.0 square meter Commercial Property for rent Coker Road Shasha Alimosho Lagos", 170.0),
    ("75000.0 square foot Commercial Property for rent Bye pass Ilupeju Ilupeju Lagos",
     75000.0 / clean.SQFT_PER_SQM),
    ("Office Space for rent Awolowo Road Ikoyi Lagos", None),
])
def test_floor_area(name, expected):
    got = clean.floor_area_sqm(name)
    if expected is None:
        assert np.isnan(got)
    else:
        assert got == pytest.approx(expected)


def test_clean_without_trim_keeps_step_2_rows():
    raw = pd.read_csv(Path(__file__).resolve().parent.parent / "data" / "rent.csv")
    untrimmed, log = clean.clean(raw, trim_k=None)
    trimmed, _ = clean.clean(raw)
    assert not any(rule.startswith("trim") for rule, _, _ in log)
    assert len(untrimmed) == log[-1][2] > len(trimmed)
