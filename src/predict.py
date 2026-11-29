"""Prediction helpers for the app. Everything comes from models/model.joblib,
so the app never builds features by hand and doesn't need data/rent.csv."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "model.joblib"

COMMERCIAL_TYPES = {"office space", "shop", "commercial property"}
SMALL_GROUP = 20
KAGGLE_URL = "https://www.kaggle.com/datasets/thedevastator/investigating-housing-prices-in-lagos-nigeria"

# Well-known localities shown next to the site's area names. Each one appears
# in at least 20 of that area's addresses in data/rent.csv
# (checked by tests/test_predict.py::test_aliases_appear_in_addresses).
AREA_ALIASES = {
    "amuwo odofin": ["Festac", "Satellite Town"],
    "kosofe/ikosi": ["Magodo", "Alapere", "Ketu"],
    "ojodu": ["Berger", "Isheri", "Magodo"],
    "ipaja": ["Baruwa", "Ayobo"],
    "alimosho": ["Egbeda"],
    "shomolu": ["Palmgroove", "Onipanu", "Bariga"],
    "abule egba": ["Alagbado"],
}

# Homes first, then commercial, in the order people are likely to look
TYPE_ORDER = ["flat", "mini flat", "self contain", "duplex", "bungalow", "house",
              "office space", "shop", "commercial property"]


def load_bundle(path: Path = MODEL_PATH) -> dict:
    bundle = joblib.load(path)
    # Single-threaded prediction gives exactly repeatable output. With
    # n_jobs=-1 the tree sum order varies and results differ by ~1e-8 naira.
    bundle["model"].regressor_.named_steps["model"].set_params(n_jobs=1)
    return bundle


def property_types(bundle: dict) -> list[str]:
    seen = set(bundle["group_stats"]["Property_Type"])
    return [t for t in TYPE_ORDER if t in seen] + sorted(seen - set(TYPE_ORDER))


def areas(bundle: dict) -> list[str]:
    return sorted(set(bundle["group_stats"]["Area"]), key=area_label)


def type_label(ptype: str) -> str:
    return ptype.title()


def area_label(area: str) -> str:
    name = area.title()
    aliases = AREA_ALIASES.get(area)
    return f"{name} ({', '.join(aliases)})" if aliases else name


def is_commercial(ptype: str) -> bool:
    return ptype in COMMERCIAL_TYPES


def _features(bundle: dict, bedrooms: int, ptype: str, area: str,
              floor_area_sqm: float | None) -> pd.DataFrame:
    row = {
        "No_of_Bedrooms": 0 if is_commercial(ptype) else int(bedrooms),
        "Property_Type": ptype,
        "Area": area,
        "Floor_area_sqm": np.nan if floor_area_sqm is None else float(floor_area_sqm),
    }
    return pd.DataFrame([row])[bundle["features"]]


def estimate(bundle: dict, bedrooms: int, ptype: str, area: str,
             floor_area_sqm: float | None = None) -> dict[str, float]:
    """Point estimate plus a rough range.

    The range is the estimate times the 10th and 90th percentile of the
    model's out-of-fold errors on the dev set, with separate multipliers
    for homes and commercial listings (computed in src/train.py). On the
    holdout, about 8 in 10 real rents fell inside it.

    The spread of the forest's trees was tried first and rejected: it held
    only 15% of holdout rents, because the trees agree on a group average
    much more closely than real listings do.

    Bedrooms are ignored for commercial types and set to 0, which is what
    the training data uses when a commercial listing states none.
    """
    X = _features(bundle, bedrooms, ptype, area, floor_area_sqm)
    point = float(bundle["model"].predict(X)[0])
    lo, hi = bundle["error_range"][segment(ptype)]
    return {"estimate": point, "low": point * lo, "high": point * hi}


def segment(ptype: str) -> str:
    return "commercial" if is_commercial(ptype) else "homes"


def range_coverage_pct(bundle: dict, ptype: str) -> float:
    """Share of holdout rents inside the range for this segment."""
    return float(bundle["range_coverage_holdout"][segment(ptype)])


def group_info(bundle: dict, ptype: str, area: str) -> dict | None:
    """Median price and listing count for this area and type in the training data."""
    gs = bundle["group_stats"]
    row = gs[(gs["Property_Type"] == ptype) & (gs["Area"] == area)]
    if row.empty:
        return None
    return {"median": float(row["median"].iloc[0]), "n": int(row["n"].iloc[0])}


def typical_error_pct(bundle: dict, seg: str) -> float:
    """Mean CV median absolute % error for 'homes' or 'commercial', for the
    saved model and trim k (the same number as in reports/results.md)."""
    s = bundle["cv_summary"]
    k = "none" if bundle["trim_k"] is None else f"{bundle['trim_k']:g}"
    row = s[(s["model"] == bundle["model_name"]) & (s["trim_k"] == k) & (s["segment"] == seg)]
    return float(row["mdape_mean"].iloc[0])


def round_naira(x: float) -> int:
    """Nearest N10,000 below N1m, nearest N100,000 from N1m up.
    The typical error is in the tens of percent (reports/results.md), so
    more digits would be false precision."""
    step = 10_000 if x < 1_000_000 else 100_000
    return int(round(x / step) * step)


def naira(x: float) -> str:
    return f"₦{round_naira(x):,}"
