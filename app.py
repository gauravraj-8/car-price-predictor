from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from car_price_pipeline import prepare_inference_features

MODEL_PATH = Path("model/model.pkl")
METADATA_PATH = Path("model/metadata.json")


@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError(
            "Model artifacts not found. Run `python train_model.py` first."
        )

    with MODEL_PATH.open("rb") as model_file:
        model = pickle.load(model_file)

    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return model, metadata


def main() -> None:
    st.set_page_config(page_title="Car Price Predictor", page_icon="🚗", layout="centered")
    st.title("🚗 Car Price Prediction")
    st.write("Predict the selling price of a used car from its details.")

    try:
        model, metadata = load_artifacts()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    supported = metadata["supported_inputs"]
    reference_year = int(metadata["reference_year"])
    feature_columns = metadata["feature_columns"]
    metrics = metadata.get("metrics", {})
    training_info = metadata.get("training", {})
    preprocessing_state = metadata.get("preprocessing_state", {})

    with st.sidebar:
        st.header("Model Info")
        if metrics:
            st.metric("R² Score", f"{metrics['r2_score']:.4f}")
            st.metric("MAE", f"₹ {metrics['mae']:,.0f}")
        st.caption(f"Reference year for feature engineering: {reference_year}")
        if training_info.get("target_transform") == "log":
            st.caption("Target transform used during training: log(price)")

    current_year = reference_year

    with st.form("prediction_form"):
        brand = st.selectbox("Brand", supported["brands"])
        model_name = st.selectbox("Model", supported.get("models", ["Other"]))
        year = st.number_input("Manufacturing Year", min_value=1990, max_value=current_year, value=2018, step=1)
        km_driven = st.number_input("Kilometers Driven", min_value=0, max_value=2_000_000, value=50000, step=1000)
        fuel = st.selectbox("Fuel Type", supported["fuel_types"])
        seller_type = st.selectbox("Seller Type", supported["seller_types"])
        transmission = st.selectbox("Transmission", supported["transmissions"])
        owner = st.selectbox("Owner", supported["owners"])

        submitted = st.form_submit_button("Predict Price")

    if submitted:
        input_df = pd.DataFrame(
            [
                {
                    "Brand": brand,
                    "Model": model_name,
                    "Year": int(year),
                    "KM_Driven": float(km_driven),
                    "Fuel": fuel,
                    "Seller_Type": seller_type,
                    "Transmission": transmission,
                    "Owner": owner,
                }
            ]
        )

        features = prepare_inference_features(
            input_df=input_df,
            feature_columns=feature_columns,
            preprocessing_state=preprocessing_state,
            reference_year=reference_year,
        )

        raw_prediction = float(model.predict(features)[0])
        if training_info.get("target_transform") == "log":
            prediction = float(np.exp(raw_prediction))
        else:
            prediction = raw_prediction

        st.subheader("Estimated Selling Price")
        st.success(f"₹ {prediction:,.0f}")

        car_age = max(reference_year - int(year), 1)
        km_per_year = float(km_driven) / car_age if car_age else float(km_driven)

        st.write("### Derived Features Used")
        st.write(
            {
                "car_age": car_age,
                "km_per_year": round(km_per_year, 2),
                "age_km_interaction": round(car_age * float(km_driven), 2),
            }
        )


if __name__ == "__main__":
    main()
