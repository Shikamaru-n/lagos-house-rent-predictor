import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import predict  # noqa: E402


@st.cache_resource
def load_bundle():
    return predict.load_bundle()


bundle = load_bundle()

st.title("🏠 Lagos House Rent Predictor")
st.write("Estimate the annual rent for a property in Lagos from its type, area and size.")

property_type = st.selectbox(
    "Property type", predict.property_types(bundle),
    format_func=predict.type_label, key="property_type",
)
area = st.selectbox(
    "Area", predict.areas(bundle),
    format_func=predict.area_label, key="area",
)

commercial = predict.is_commercial(property_type)
bedrooms = 0
floor_area = None
if commercial:
    floor_area = st.number_input(
        "Floor area in square metres (optional)",
        min_value=1.0, max_value=100_000.0, value=None, step=10.0, key="floor_area",
    )
else:
    bedrooms = st.selectbox("Bedrooms", list(range(1, 11)), index=1, key="bedrooms")

if st.button("Estimate rent"):
    result = predict.estimate(bundle, bedrooms, property_type, area, floor_area)
    coverage = predict.range_coverage_pct(bundle, property_type)

    st.metric("Estimated annual rent", predict.naira(result["estimate"]))
    st.write(
        f"Most similar listings rent for between **{predict.naira(result['low'])}** "
        f"and **{predict.naira(result['high'])}** a year."
    )
    st.caption(
        f"This is a rough range, not a guarantee. When the model was tested on "
        f"listings it hadn't seen, about {round(coverage / 10):.0f} in 10 real rents "
        f"fell inside it."
    )

    label = f"{predict.type_label(property_type).lower()} listings in {area.title()}"
    info = predict.group_info(bundle, property_type, area)
    if info is None:
        st.warning(f"There are no {label} in the data, so the estimate leans on other areas and types.")
    else:
        listings = "listing" if info["n"] == 1 else "listings"
        st.write(
            f"Median rent for {label}: **{predict.naira(info['median'])}** a year, "
            f"from {info['n']:,} {listings}."
        )
        if info["n"] < predict.SMALL_GROUP:
            st.warning(
                f"Only {info['n']} {listings} for this type and area, "
                f"so the median and the estimate are less certain."
            )

    if commercial:
        st.warning(
            "Estimates for offices, shops and commercial property are much less reliable. "
            f"In testing, the typical error for these was about "
            f"{predict.typical_error_pct(bundle, 'commercial'):.0f}%, "
            f"against about {predict.typical_error_pct(bundle, 'homes'):.0f}% for homes."
        )

st.divider()
st.caption(
    f"Data: the Kaggle dataset [Investigating Housing Prices in Lagos, Nigeria]({predict.KAGGLE_URL}). "
    f"Date of listings unknown. The model was trained on {bundle['n_train_rows']:,} listings after cleaning. "
    "Figures are rounded to the nearest ₦10,000 below ₦1m and the nearest ₦100,000 above."
)
