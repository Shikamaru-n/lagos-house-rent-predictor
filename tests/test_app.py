"""Run the real Streamlit app and check that type and area reach the model."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "lagos_app.py"

PROPERTY_TYPES = ['flat', 'duplex', 'bungalow', 'mini flat', 'office space', 'shop',
                  'house', 'commercial property', 'self contain']
AREAS = ['ajah', 'apapa', 'festac', 'gbagada', 'ikeja', 'ikorodu', 'ikoyi', 'ilupeju',
         'isolo', 'lekki', 'maryland', 'oshodi', 'other', 'surulere', 'victoria island', 'yaba']


@pytest.fixture(autouse=True)
def run_from_repo_root(monkeypatch):
    # The app loads its .pkl files by relative path
    monkeypatch.chdir(ROOT)


def predict(bedrooms, property_type, area):
    # The first run imports sklearn and loads the model, which can take over 3s
    at = AppTest.from_file(str(APP), default_timeout=30).run()
    at.selectbox[0].select(bedrooms)
    at.selectbox[1].select(property_type)
    at.selectbox[2].select(area)
    at.button[0].click().run()
    assert not at.exception, at.exception
    return at.success[0].value


def test_area_changes_prediction():
    assert predict(3, "flat", "ikoyi") != predict(3, "flat", "ikorodu")


def test_property_type_changes_prediction():
    assert predict(3, "flat", "lekki") != predict(3, "duplex", "lekki")


@pytest.mark.parametrize("property_type", PROPERTY_TYPES)
def test_every_property_type_runs(property_type):
    # bungalow is the dropped baseline; the rest must map to a trained column
    predict(2, property_type, "lekki")


@pytest.mark.parametrize("area", AREAS)
def test_every_area_runs(area):
    # ajah is the dropped baseline; the rest must map to a trained column
    predict(2, "flat", area)
