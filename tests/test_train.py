"""Tests for src/train.py: models, metrics, the CV protocol and the saved model."""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import train  # noqa: E402

FEATURES = ["No_of_Bedrooms", "Property_Type", "Area", "Floor_area_sqm"]


def _listings(n_per_group=30, seed=42):
    """Small made-up table: three areas at different price levels, two types."""
    rng = np.random.default_rng(seed)
    rows = []
    for area, level in [("ikoyi", 6e6), ("yaba", 1e6), ("ikorodu", 4e5)]:
        for ptype, mult in [("flat", 1.0), ("duplex", 2.5)]:
            for _ in range(n_per_group):
                beds = int(rng.integers(1, 5))
                price = level * mult * (0.6 + 0.2 * beds) * rng.lognormal(0, 0.15)
                rows.append((beds, ptype, area, np.nan, price))
    return pd.DataFrame(rows, columns=FEATURES + ["Price"])


# ------------------------------------------------------------- metrics

def test_metrics_values():
    m = train.metrics([100, 200, 400], [110, 180, 400])
    assert m["mae"] == pytest.approx(10.0)
    assert m["mdape"] == pytest.approx(10.0)  # errors 10%, 10%, 0%
    assert m["r2"] == pytest.approx(1 - (100 + 400) / np.var([100, 200, 400]) / 3)


# ------------------------------------------------------------- models

def test_baseline_falls_back_to_type_then_overall():
    X = pd.DataFrame({"Property_Type": ["flat", "flat", "flat", "duplex"],
                      "Area": ["yaba", "yaba", "ikoyi", "lekki"]})
    model = train.MedianBaseline().fit(X, [100, 300, 1000, 5000])
    test = pd.DataFrame({"Property_Type": ["flat", "flat", "shop"],
                         "Area": ["yaba", "ajah", "yaba"]})
    # group median, flat-type median, overall median
    assert list(model.predict(test)) == [200, 300, 650]


def test_old_approach_ignores_unseen_area():
    df = _listings()
    model = train.OldApproach().fit(df[FEATURES], df["Price"])
    new = pd.DataFrame([(3, "flat", "badagry", np.nan)], columns=FEATURES)
    assert model.predict(new)[0] > 0


@pytest.mark.parametrize("name", ["pipeline_rf", "pipeline_lgbm", "pipeline_lgbm_floor"])
def test_pipeline_predicts_naira_and_handles_unknown_area(name):
    df = _listings()
    cols = train.features_for(name)
    model = train.candidates()[name].fit(df[cols], df["Price"])
    new = pd.DataFrame([(3, "flat", "ikoyi", np.nan), (3, "flat", "ikorodu", np.nan),
                        (3, "flat", "somewhere new", np.nan)], columns=FEATURES)[cols]
    ikoyi, ikorodu, unknown = model.predict(new)
    # predictions come back in naira (expm1 applied), not log units
    assert ikoyi > 1e6 and ikorodu > 1e5
    assert ikoyi > 5 * ikorodu
    assert unknown > 0


def test_floor_area_gets_a_missing_flag():
    df = _listings()
    df.loc[df.index[::10], "Floor_area_sqm"] = 150.0
    model = train.make_pipeline(train.rf(), floor_area=True).fit(df[FEATURES], df["Price"])
    names = model.regressor_.named_steps["prep"].get_feature_names_out()
    assert "floor__Floor_area_sqm" in names
    assert "floor__missingindicator_Floor_area_sqm" in names


def test_rare_areas_are_grouped():
    df = _listings()
    extra = pd.DataFrame([(2, "flat", "ketu", np.nan, 5e5)] * 3, columns=FEATURES + ["Price"])
    df = pd.concat([df, extra], ignore_index=True)
    model = train.make_pipeline(train.rf()).fit(df[FEATURES[:3]], df["Price"])
    enc = model.regressor_.named_steps["prep"].named_transformers_["cat"]
    area_infrequent = enc.infrequent_categories_[list(enc.feature_names_in_).index("Area")]
    assert list(area_infrequent) == ["ketu"]


# ------------------------------------------------------------- protocol

def test_trim_applies_to_training_rows_only():
    df = _listings()
    df["Price"] = df["Price"].astype(float)
    train_part, test_part = df.iloc[:150].copy(), df.iloc[150:].copy()
    train_part.iloc[0, train_part.columns.get_loc("Price")] = 1e10   # outlier in train
    test_part.iloc[0, test_part.columns.get_loc("Price")] = 1e10     # outlier in test
    _, rows = train.fit_and_score(train.MedianBaseline(), "baseline_median",
                                  train_part, test_part, k=1.5)
    overall = next(r for r in rows if r["segment"] == "all")
    assert overall["n_train"] < len(train_part)      # training outlier removed
    assert overall["n_test"] == len(test_part)       # test rows all scored


def test_cv_uses_the_same_folds_for_every_model():
    df = _listings()
    models = {k: v for k, v in train.candidates().items()
              if k in ("baseline_median", "pipeline_lgbm")}
    cv = train.cross_validate(df, models, trim_grid=[1.5, None], n_folds=3)
    sizes = cv[cv["segment"] == "all"].pivot_table(
        index="fold", columns=["model", "trim_k"], values="n_test", dropna=False)
    assert (sizes.nunique(axis=1) == 1).all()
    assert sizes.iloc[:, 0].sum() == len(df)


def test_pick_best_uses_overall_mdape():
    summary = pd.DataFrame({
        "model": ["a", "a", "b", "b"], "trim_k": ["1.5", "none", "1.5", "none"],
        "segment": ["all", "all", "all", "commercial"], "mdape_mean": [30.0, 25.0, 27.0, 1.0],
    })
    assert train.pick_best(summary) == ("a", None)


# ------------------------------------------------------------- saved model

@pytest.fixture(scope="module")
def bundle():
    path = ROOT / "models" / "model.joblib"
    if not path.exists():
        pytest.skip("models/model.joblib not built; run python src/train.py")
    return joblib.load(path)


def test_saved_bundle_has_metadata(bundle):
    for key in ["model", "model_name", "features", "trim_k", "versions", "cv_summary", "holdout"]:
        assert key in bundle
    import sklearn
    assert bundle["versions"]["sklearn"] == sklearn.__version__


def test_saved_model_responds_to_type_and_area(bundle):
    cols = bundle["features"]
    rows = pd.DataFrame([(3, "flat", "ikoyi", np.nan), (3, "flat", "ikorodu", np.nan),
                         (3, "duplex", "lekki", np.nan), (3, "shop", "yaba", np.nan)],
                        columns=FEATURES)[cols]
    pred = bundle["model"].predict(rows)
    assert (pred > 0).all()
    assert pred[0] > pred[1]                 # Ikoyi above Ikorodu
    assert len(set(np.round(pred))) == 4
