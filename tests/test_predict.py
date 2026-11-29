"""Tests for src/predict.py, the helpers behind the app."""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import clean  # noqa: E402
import predict  # noqa: E402


@pytest.fixture(scope="module")
def bundle():
    if not predict.MODEL_PATH.exists():
        pytest.skip("models/model.joblib not built; run python src/train.py")
    return predict.load_bundle()


def test_range_contains_estimate_for_every_option(bundle):
    for ptype in predict.property_types(bundle):
        for area in predict.areas(bundle):
            for floor in ([None, 50.0, 500.0] if predict.is_commercial(ptype) else [None]):
                r = predict.estimate(bundle, 3, ptype, area, floor)
                assert r["low"] < r["estimate"] < r["high"], (ptype, area, floor)


def test_range_multipliers_come_from_the_bundle(bundle):
    r = predict.estimate(bundle, 3, "flat", "lekki")
    lo, hi = bundle["error_range"]["homes"]
    assert r["low"] == pytest.approx(r["estimate"] * lo)
    assert r["high"] == pytest.approx(r["estimate"] * hi)
    assert lo < 1 < hi


def test_commercial_ignores_bedrooms(bundle):
    a = predict.estimate(bundle, 1, "shop", "yaba")["estimate"]
    b = predict.estimate(bundle, 8, "shop", "yaba")["estimate"]
    assert a == b


def test_predictions_are_repeatable(bundle):
    a = predict.estimate(bundle, 3, "flat", "ikoyi")
    b = predict.estimate(bundle, 3, "flat", "ikoyi")
    assert a == b


def test_group_info(bundle):
    gs = bundle["group_stats"]
    row = gs[(gs["Area"] == "lekki") & (gs["Property_Type"] == "flat")].iloc[0]
    assert predict.group_info(bundle, "flat", "lekki") == {"median": row["median"], "n": row["n"]}
    assert predict.group_info(bundle, "flat", "nowhere") is None


def test_typical_error_matches_report(bundle):
    report = (ROOT / "reports" / "results.md").read_text(encoding="utf-8")
    name, k = bundle["model_name"], f"{bundle['trim_k']:g}"
    for seg in ("homes", "commercial"):
        line = next(l for l in report.splitlines() if l.startswith(f"| {name} | {k} | {seg} |"))
        assert f"{predict.typical_error_pct(bundle, seg):.1f} ±" in line


@pytest.mark.parametrize("x, expected", [
    (7_317_763, 7_300_000), (2_625_539, 2_600_000), (381_795, 380_000),
    (995_000, 1_000_000), (64_000, 60_000), (1_049_999, 1_000_000),
])
def test_round_naira(x, expected):
    assert predict.round_naira(x) == expected


def test_labels():
    assert predict.type_label("self contain") == "Self Contain"
    assert predict.area_label("victoria island") == "Victoria Island"
    assert predict.area_label("amuwo odofin") == "Amuwo Odofin (Festac, Satellite Town)"
    assert predict.area_label("kosofe/ikosi") == "Kosofe/Ikosi (Magodo, Alapere, Ketu)"


def test_aliases_appear_in_addresses():
    """Each alias must appear in at least 20 of that area's addresses."""
    path = ROOT / "data" / "rent.csv"
    if not path.exists():
        pytest.skip("data/rent.csv not present")
    df, _ = clean.clean(pd.read_csv(path), trim_k=None)
    text = df["Address"].str.lower().str.replace(r"[^a-z ]", " ", regex=True)
    for area, aliases in predict.AREA_ALIASES.items():
        in_area = text[df["Area"] == area]
        assert len(in_area) > 0, area
        for alias in aliases:
            hits = in_area.str.contains(rf"\b{re.escape(alias.lower())}\b").sum()
            assert hits >= 20, (area, alias, hits)
