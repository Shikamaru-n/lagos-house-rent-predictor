import streamlit as st
import numpy as np
import pandas as pd
import joblib

# Load model and related data
model = joblib.load('Lagos_house_price_model.pkl')
feature_columns = joblib.load('feature_columns.pkl')

property_types = ['flat', 'duplex', 'bungalow', 'mini flat', 'office space', 'shop', 'house', 'commercial property', 'self contain']

areas = ['ajah', 'apapa', 'festac', 'gbagada', 'ikeja', 'ikorodu', 'ikoyi','ilupeju', 'isolo', 'lekki', 'maryland', 'oshodi', 'other','surulere', 'victoria island', 'yaba']

bedrooms = list(range(0, 11))

# pd.get_dummies(drop_first=True) dropped these, so they are the all-zero rows
BASELINE_PROPERTY_TYPE = 'bungalow'
BASELINE_AREA = 'ajah'


def set_one_hot(x, prefix, value, baseline):
    """Set the one-hot column for value. The baseline has no column."""
    if value == baseline:
        return
    col = f'{prefix}_{value}'
    if col not in feature_columns:
        raise ValueError(f'{col!r} is not a trained feature column')
    x[feature_columns.index(col)] = 1


def build_features(n_bedrooms, property_type, area):
    """Build a one-row input that matches the training columns."""
    x = np.zeros(len(feature_columns))
    x[feature_columns.index('No_of_Bedrooms')] = n_bedrooms
    set_one_hot(x, 'Property_Type', property_type.lower(), BASELINE_PROPERTY_TYPE)
    set_one_hot(x, 'Area', area.lower(), BASELINE_AREA)
    return pd.DataFrame([x], columns=feature_columns)


st.title("🏠 Lagos House Rent Predictor")

# User inputs
selected_bedrooms = st.selectbox("Number of Bedrooms", bedrooms)
selected_property_type = st.selectbox("Property Type", property_types)
selected_area = st.selectbox("Location (Area)", areas)

if st.button("Predict Price"):
    input_df = build_features(selected_bedrooms, selected_property_type, selected_area)

    # Predict
    prediction = model.predict(input_df)[0]

    # Display result
    st.success(f"Estimated Annual Rent Price: ₦{int(prediction):,}")
