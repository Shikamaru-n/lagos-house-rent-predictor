"""Unit tests for src/clean.py, using listing text copied from data/rent.csv."""
import sys
from pathlib import Path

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
