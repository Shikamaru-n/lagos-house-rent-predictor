"""Clean the Kaggle Lagos rent listings (data/rent.csv) into one row per listing.

Run from the repo root:

    python src/clean.py                       # writes data/rent_clean.csv
    python src/clean.py --output other.csv

Each rule records how many rows it kept, so the numbers can be checked.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data" / "rent.csv"
CLEAN_PATH = ROOT / "data" / "rent_clean.csv"

# Annual rents below this are not credible for any listing type in Lagos.
# What sits under it: a N2 office, N7,000 shops, a 5-bed Lekki duplex at
# N28,000. These look like monthly, daily, per-sqm or USD prices, and the
# true annual figure can't be recovered from them.
MIN_ANNUAL_PRICE = 50_000

# Outlier trim on log(price) within each Area x Property_Type group.
# Below MIN_GROUP_SIZE rows the quartiles rest on a handful of listings
# (at n=20, about 5 per quarter), so those groups borrow the type-level
# fence width, centred on their own median. See outlier_bounds().
MIN_GROUP_SIZE = 20
IQR_K = 1.5

# Category text the site puts before "for rent", mapped to our labels.
# "mini flat" is a separate tag ("1 bedroom mini flat ...") placed before the
# real category, so it is stripped first and handled in property_type().
CATEGORY_LABELS = {
    "flat / apartment": "flat",
    "self contain": "self contain",
    "duplex": "duplex",
    "bungalow": "bungalow",
    "house": "house",
    "office space": "office space",
    "shop": "shop",
    "commercial property": "commercial property",
    "land": "land",
}

COMMERCIAL_TYPES = {"office space", "shop", "commercial property"}

# Used only when a residential listing has no "<n> bedroom" in its name.
# Same values as the notebook.
DEFAULT_BEDROOMS = {
    "flat": 2,
    "duplex": 4,
    "bungalow": 3,
    "house": 3,
    "mini flat": 1,
    "self contain": 1,
}

# Site areas that are two words. Everything else is the single word before
# the final "Lagos" in the address.
TWO_WORD_AREAS = {
    "victoria island": "victoria island",
    "lagos island": "lagos island",
    "kosofe ikosi": "kosofe/ikosi",
    "amuwo odofin": "amuwo odofin",
    "abule egba": "abule egba",
}
# Single words that stand for a longer site area name.
AREA_ALIASES = {
    "ikosi": "kosofe/ikosi",
    "kosofe": "kosofe/ikosi",
    "berger": "ojodu",
}

_SIZE_PREFIX = re.compile(r"^[\d.]+\s*(?:bedroom|square meter|square foot|square feet)\s*")
_BEDROOMS = re.compile(r"(\d+)\s*bedroom")
_MINI_FLAT_TAG = re.compile(r"\d+\s*bedroom\s+mini flat")
_FLOOR_AREA = re.compile(r"([\d.]+)\s*square\s+(meter|foot|feet)")
SQFT_PER_SQM = 10.7639
_PRICE_UNIT = re.compile(r"/\s*(\w+)")


def split_pid(pid: str) -> tuple[str, str | None]:
    """Split '170,F2645' into ('F2645', '170').

    About 3% of rows have an extra field (floor size, or text like 'N650000')
    joined to the front of the listing ID. The other columns in those rows
    are intact, so the row is kept and the extra part is set aside.
    """
    parts = str(pid).rsplit(",", 1)
    if len(parts) == 1:
        return parts[0].strip(), None
    return parts[1].strip(), parts[0].strip()


def price_unit(price: str) -> str:
    """'400,000 / year' -> 'year'. No unit -> 'none'."""
    m = _PRICE_UNIT.search(str(price))
    return m.group(1).lower() if m else "none"


def price_value(price: str) -> float | None:
    """'400,000 / year' -> 400000.0"""
    digits = str(price).split("/")[0].replace(",", "").strip()
    try:
        return float(digits)
    except ValueError:
        return None


def _category_text(name: str) -> str:
    """'2 bedroom Flat / Apartment for rent Akoka Yaba Lagos' -> 'flat / apartment'"""
    head = str(name).lower().split(" for rent")[0].strip()
    return _SIZE_PREFIX.sub("", head)


def property_type(name: str) -> str:
    """Read the type from the site's category label, not from keywords anywhere
    in the name. The old keyword search matched 'mini flat' and 'flat' first,
    so 'mini flat Self Contain' became 'mini flat', and the order also let
    words in the location text decide the type."""
    text = _category_text(name)
    is_mini_flat = text.startswith("mini flat")
    text = text.removeprefix("mini flat").strip()
    label = CATEGORY_LABELS.get(text, "other")
    if label == "flat" and is_mini_flat:
        return "mini flat"
    return label


def bedrooms(name: str, ptype: str) -> int:
    """Bedroom count from the name. Commercial listings keep a real count
    ('4 bedroom Commercial Property'); with none stated they get 0.

    The site puts a '1 bedroom mini flat' tag on some offices and shops
    ('1 bedroom mini flat Office Space for rent ...'). For commercial types
    that tag is not a bedroom count, so it is removed before searching."""
    text = str(name).lower()
    if ptype in COMMERCIAL_TYPES:
        text = _MINI_FLAT_TAG.sub("", text)
    m = _BEDROOMS.search(text)
    if m:
        return int(m.group(1))
    if ptype in COMMERCIAL_TYPES:
        return 0
    return DEFAULT_BEDROOMS[ptype]


def floor_area_sqm(name: str) -> float:
    """'170.0 square meter Commercial Property ...' -> 170.0. NaN if absent.

    Only the listing name is used. The numbers in Pid_extra are not
    reliable sizes: on homes they include values like 24, 36 and 500,000.
    """
    m = _FLOOR_AREA.search(str(name).lower())
    if not m:
        return np.nan
    value = float(m.group(1))
    return value if m.group(2) == "meter" else value / SQFT_PER_SQM


def _area_from_words(words: list[str]) -> str | None:
    if len(words) >= 2 and " ".join(words[-2:]) in TWO_WORD_AREAS:
        return TWO_WORD_AREAS[" ".join(words[-2:])]
    if words and words[-1].isalpha():
        return AREA_ALIASES.get(words[-1], words[-1])
    return None


def area(address: str, known: set[str] | None = None) -> str:
    """Area is the site's own area field: the last word(s) before 'Lagos'.

    '24 Emmanuel street Alapere Kosofe Ikosi Lagos' -> 'kosofe/ikosi'
    If that word isn't a usable area ('... Estate 1 Lagos'), take the
    rightmost known area that appears anywhere in the address.
    """
    words = re.sub(r"[^a-z0-9 ]", " ", str(address).lower()).split()
    while words and words[-1] == "lagos":
        words.pop()
    found = _area_from_words(words)
    if known is None or found in known:
        return found or "other"
    for i in range(len(words), 0, -1):
        hit = _area_from_words(words[:i])
        if hit in known:
            return hit
    return "other"


def outlier_bounds(
    df: pd.DataFrame, min_group: int = MIN_GROUP_SIZE, k: float = IQR_K
) -> pd.DataFrame:
    """Price bounds for every (Area, Property_Type) group present in df.

    Fences are Tukey's Q1 - k*IQR and Q3 + k*IQR on log(price). On the log
    scale the fences are ratios, so a group of N500k flats and a group of
    N20m duplexes are judged the same way, by how far a price sits from
    the middle of its group.

    IQR rather than fixed percentiles: a percentile cut removes the same
    share from every group, even clean ones. IQR fences only remove
    prices that sit far outside the middle half of their group.

    A group with fewer than min_group rows, or with IQR 0 (most prices
    identical), can't be trusted for its own quartiles. It borrows the
    width of its property type's fences, measured from the type median,
    and centres them on its own median. Using the type's absolute fences
    instead would judge Ikoyi mini flats (median N2m) against mainland ones
    (type median N400k) and remove most of them. A group of 1 or 2 rows is
    never trimmed this way, since its median sits inside its own prices.

    Returns one row per group with columns lo, hi (naira) and source
    ('group' or 'type').
    """
    logp = np.log(df["Price"])

    def fences(s: pd.Series) -> tuple[float, float, float]:
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        return q1 - k * iqr, q3 + k * iqr, iqr

    # (lower, upper) fence offsets from each type's median, in log units
    type_offsets = {}
    for t, s in logp.groupby(df["Property_Type"]):
        lo, hi, _ = fences(s)
        med = s.median()
        type_offsets[t] = (lo - med, hi - med)

    rows = []
    for (area_, ptype), s in logp.groupby([df["Area"], df["Property_Type"]]):
        lo, hi, iqr = fences(s)
        source = "group"
        if len(s) < min_group or iqr == 0:
            lo_off, hi_off = type_offsets[ptype]
            med = s.median()
            lo, hi, source = med + lo_off, med + hi_off, "type"
        rows.append({
            "Area": area_, "Property_Type": ptype, "n": len(s),
            "log_lo": lo, "log_hi": hi,
            "lo": float(np.exp(lo)), "hi": float(np.exp(hi)), "source": source,
        })
    return pd.DataFrame(rows)


def trim_outliers(
    df: pd.DataFrame, min_group: int = MIN_GROUP_SIZE, k: float = IQR_K
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split df into (kept, removed) using outlier_bounds().

    removed has extra columns lo, hi, source and side ('low' or 'high').

    The comparison is done in log units. Converting the fences back to
    naira first lets float rounding push a price just outside fences that
    are exactly on it (a group of one), and drop it.
    """
    bounds = outlier_bounds(df, min_group, k)
    merged = df.merge(bounds.drop(columns="n"), on=["Area", "Property_Type"], how="left")
    merged.index = df.index
    logp = np.log(merged["Price"])
    low = logp < merged["log_lo"]
    high = logp > merged["log_hi"]
    removed = merged[low | high].drop(columns=["log_lo", "log_hi"])
    removed["side"] = np.where(low[low | high], "low", "high")
    return df[~(low | high)].copy(), removed


def clean(
    raw: pd.DataFrame, trim_k: float | None = IQR_K
) -> tuple[pd.DataFrame, list[tuple[str, int, int]]]:
    """Return the cleaned listings and a log of (rule, rows before, rows after).

    trim_k=None skips the outlier trim. Training uses that: it splits the
    data first, then trims only the training part (see src/train.py), so
    test rows are scored untrimmed.
    """
    log: list[tuple[str, int, int]] = []

    def step(rule: str, before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
        log.append((rule, len(before), len(after)))
        return after

    df = raw.copy()
    df = step("drop exact duplicate rows", df, df.drop_duplicates().copy())

    ids = df["Pid"].map(split_pid)
    df["Pid"] = ids.str[0]
    df["Pid_extra"] = ids.str[1]
    df = step("split broken Pid (no rows dropped)", df, df)

    df["Price_unit"] = df["Price"].map(price_unit)
    df = step(
        "drop prices per sqm, sqf or day",
        df,
        df[df["Price_unit"].isin(["year", "none"])].copy(),
    )

    # Unitless prices have the same quartiles as '/ year' ones, so they are
    # treated as annual. The column is kept so this can be revisited.
    df["Price_has_unit"] = df["Price_unit"].eq("year")
    df["Price"] = df["Price"].map(price_value)
    df = step("drop unparseable prices", df, df[df["Price"].notna()].copy())

    df = step(
        f"drop prices below N{MIN_ANNUAL_PRICE:,}",
        df,
        df[df["Price"] >= MIN_ANNUAL_PRICE].copy(),
    )

    df["Property_Type"] = df["Property_name"].map(property_type)
    df = step("drop unknown property type", df, df[df["Property_Type"] != "other"].copy())
    df = step("drop land", df, df[df["Property_Type"] != "land"].copy())

    df["No_of_Bedrooms"] = [
        bedrooms(n, t) for n, t in zip(df["Property_name"], df["Property_Type"])
    ]

    # Areas are the site's last address word. Words that never appear as a
    # plain last word (e.g. '1' from 'Estate 1') fall back to a search.
    first_pass = df["Address"].map(area)
    known = set(first_pass) - {"other"}
    known = {a for a in known if a.replace(" ", "").replace("/", "").isalpha()}
    df["Area"] = df["Address"].map(lambda a: area(a, known))
    df["Floor_area_sqm"] = df["Property_name"].map(floor_area_sqm)

    if trim_k is not None:
        # Both fence types are applied in one pass; the log splits the removals.
        kept, removed = trim_outliers(df, k=trim_k)
        n_group = int((removed["source"] == "group").sum())
        log.append((f"trim outliers, group fences (n >= {MIN_GROUP_SIZE})", len(df), len(df) - n_group))
        log.append((f"trim outliers, type fences (n < {MIN_GROUP_SIZE})", len(df) - n_group, len(kept)))
        df = kept

    # Model target. Prices are right-skewed (most listings under N3m, a few
    # in the hundreds of millions), so models train on log1p(Price).
    # Predictions must be converted back to naira with np.expm1.
    df["log_price"] = np.log1p(df["Price"])

    cols = [
        "Pid", "Pid_extra", "Property_name", "Address", "Price", "log_price",
        "Price_unit", "Price_has_unit", "Property_Type", "No_of_Bedrooms", "Area",
        "Floor_area_sqm",
    ]
    return df[cols].reset_index(drop=True), log


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=RAW_PATH)
    parser.add_argument("--output", type=Path, default=CLEAN_PATH)
    args = parser.parse_args()

    if not args.input.exists():
        raise SystemExit(f"{args.input} not found. See the Kaggle dataset in the README.")

    df, log = clean(pd.read_csv(args.input))
    print(f"{'rule':<42}{'before':>8}{'after':>8}{'removed':>9}")
    for rule, before, after in log:
        print(f"{rule:<42}{before:>8,}{after:>8,}{before - after:>9,}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"\nwrote {len(df):,} rows to {args.output}")


if __name__ == "__main__":
    main()
