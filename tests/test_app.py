"""Run the real Streamlit app with AppTest and check what a user sees."""
import re
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "lagos_app.py"
sys.path.insert(0, str(ROOT / "src"))
import predict  # noqa: E402

if not predict.MODEL_PATH.exists():
    pytest.skip("models/model.joblib not built; run python src/train.py", allow_module_level=True)

BUNDLE = predict.load_bundle()
TYPES = predict.property_types(BUNDLE)
AREAS = predict.areas(BUNDLE)


def naira_values(text):
    return [int(x.replace(",", "")) for x in re.findall(r"₦([\d,]+)", text)]


def run(property_type, area, bedrooms=None, floor_area=None):
    # The first run loads the model, which can take over the 3s default
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    at.selectbox(key="property_type").select(property_type).run()
    at.selectbox(key="area").select(area).run()
    if bedrooms is not None:
        at.selectbox(key="bedrooms").select(bedrooms).run()
    if floor_area is not None:
        at.number_input(key="floor_area").set_value(floor_area).run()
    at.button[0].click().run()
    assert not at.exception, at.exception
    return at


def estimate_of(at):
    return naira_values(at.metric[0].value)[0]


def range_of(at):
    text = next(m.value for m in at.markdown if "Most similar listings" in m.value)
    low, high = naira_values(text)
    return low, high


def test_dropdowns_come_from_the_model():
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert at.selectbox(key="property_type").options == [predict.type_label(t) for t in TYPES]
    assert at.selectbox(key="area").options == [predict.area_label(a) for a in AREAS]
    assert "Amuwo Odofin (Festac, Satellite Town)" in at.selectbox(key="area").options
    assert "Kosofe/Ikosi (Magodo, Alapere, Ketu)" in at.selectbox(key="area").options


@pytest.mark.parametrize("property_type", TYPES)
def test_every_property_type_runs(property_type):
    at = run(property_type, "lekki")
    assert estimate_of(at) > 0


@pytest.mark.parametrize("area", AREAS)
def test_every_area_runs(area):
    at = run("flat", area, bedrooms=2)
    assert estimate_of(at) > 0


def test_area_changes_prediction():
    assert estimate_of(run("flat", "ikoyi", bedrooms=3)) > estimate_of(run("flat", "ikorodu", bedrooms=3))


def test_property_type_changes_prediction():
    assert estimate_of(run("flat", "lekki", bedrooms=3)) != estimate_of(run("duplex", "lekki", bedrooms=3))


@pytest.mark.parametrize("property_type, area", [("flat", "ikoyi"), ("self contain", "yaba"),
                                                 ("shop", "yaba"), ("office space", "ikeja")])
def test_range_contains_estimate(property_type, area):
    at = run(property_type, area, bedrooms=None if predict.is_commercial(property_type) else 2)
    low, high = range_of(at)
    assert low < estimate_of(at) < high


@pytest.mark.parametrize("property_type", sorted(predict.COMMERCIAL_TYPES))
def test_commercial_hides_bedrooms_and_shows_floor_area_and_note(property_type):
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    at.selectbox(key="property_type").select(property_type).run()
    assert "Bedrooms" not in [s.label for s in at.selectbox]
    assert len(at.number_input) == 1
    at.button[0].click().run()
    assert any("much less reliable" in w.value for w in at.warning)


def test_homes_show_bedrooms_and_no_commercial_note():
    at = run("flat", "lekki", bedrooms=3)
    assert "Bedrooms" in [s.label for s in at.selectbox]
    assert len(at.number_input) == 0
    assert not any("much less reliable" in w.value for w in at.warning)


def test_floor_area_changes_commercial_estimate():
    assert estimate_of(run("office space", "ikeja")) != estimate_of(run("office space", "ikeja", floor_area=300.0))


def test_group_median_and_small_group_warning():
    big = run("flat", "lekki", bedrooms=3)
    info = predict.group_info(BUNDLE, "flat", "lekki")
    text = next(m.value for m in big.markdown if m.value.startswith("Median rent"))
    assert f"{info['n']:,} listings" in text
    assert not any("less certain" in w.value for w in big.warning)

    gs = BUNDLE["group_stats"]
    small = gs[(gs["n"] < predict.SMALL_GROUP) & ~gs["Property_Type"].isin(predict.COMMERCIAL_TYPES)].iloc[0]
    at = run(small["Property_Type"], small["Area"], bedrooms=2)
    assert any("less certain" in w.value for w in at.warning)


def test_data_note():
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    note = " ".join(c.value for c in at.caption)
    assert predict.KAGGLE_URL in note
    assert "Date of listings unknown" in note
