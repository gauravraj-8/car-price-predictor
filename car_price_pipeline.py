from __future__ import annotations

from typing import Dict, Iterable, List

import pandas as pd

REFERENCE_YEAR = 2026

OWNER_MAPPING: Dict[str, int] = {
    "Test Drive Car": 0,
    "First Owner": 1,
    "Second Owner": 2,
    "Third Owner": 3,
    "Fourth & Above Owner": 4,
}

CATEGORICAL_COLUMNS: List[str] = ["Brand", "Model", "Fuel", "Seller_Type", "Transmission"]
REQUIRED_COLUMNS: List[str] = [
    "Brand",
    "Model",
    "Year",
    "KM_Driven",
    "Fuel",
    "Seller_Type",
    "Transmission",
    "Owner",
]


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned = cleaned.dropna().drop_duplicates()
    return cleaned


def build_preprocessing_state(df: pd.DataFrame) -> dict:
    if "Selling_Price" not in df.columns:
        raise ValueError("Training dataframe must contain Selling_Price")

    top_models = df["Model"].value_counts().nlargest(20).index.tolist()
    brand_avg_price = df.groupby("Brand")["Selling_Price"].mean().to_dict()
    global_avg_price = float(df["Selling_Price"].mean())

    return {
        "top_models": top_models,
        "brand_avg_price": {str(key): float(value) for key, value in brand_avg_price.items()},
        "global_avg_price": global_avg_price,
    }


def add_engineered_features(
    df: pd.DataFrame,
    reference_year: int = REFERENCE_YEAR,
    top_models: list[str] | None = None,
    brand_avg_price: dict[str, float] | None = None,
    global_avg_price: float | None = None,
) -> pd.DataFrame:
    frame = df.copy()

    for column in REQUIRED_COLUMNS:
        if column not in frame.columns:
            raise ValueError(f"Missing required column: {column}")

    frame["Year"] = pd.to_numeric(frame["Year"], errors="coerce")
    frame["KM_Driven"] = pd.to_numeric(frame["KM_Driven"], errors="coerce")
    frame = frame.dropna(subset=["Year", "KM_Driven"])

    frame["car_age"] = (reference_year - frame["Year"]).clip(lower=1)
    frame["km_per_year"] = frame["KM_Driven"] / frame["car_age"]
    frame["age_km_interaction"] = frame["car_age"] * frame["KM_Driven"]
    frame["age_squared"] = frame["car_age"] ** 2
    frame["Owner_Num"] = frame["Owner"].map(OWNER_MAPPING).fillna(1).astype(int)
    frame["is_first_owner"] = (frame["Owner_Num"] == 1).astype(int)
    if top_models is not None:
        top_model_set = set(top_models)
        frame["Model"] = frame["Model"].apply(lambda value: value if value in top_model_set else "Other")

    if brand_avg_price is not None:
        fallback_price = float(global_avg_price) if global_avg_price is not None else float(pd.Series(brand_avg_price).mean())
        frame["brand_avg_price"] = (
            frame["Brand"].map(brand_avg_price).fillna(fallback_price).astype(float)
        )

    if "Owner" in frame.columns:
        frame = frame.drop(columns=["Owner"])

    return frame


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    return pd.get_dummies(df, columns=CATEGORICAL_COLUMNS, dtype=int)


def prepare_training_features(
    df: pd.DataFrame,
    reference_year: int = REFERENCE_YEAR,
) -> tuple[pd.DataFrame, pd.Series, dict]:
    cleaned = clean_dataframe(df)

    if "Selling_Price" not in cleaned.columns:
        raise ValueError("Training dataframe must contain Selling_Price")

    preprocessing_state = build_preprocessing_state(cleaned)
    engineered = add_engineered_features(
        cleaned,
        reference_year=reference_year,
        top_models=preprocessing_state["top_models"],
        brand_avg_price=preprocessing_state["brand_avg_price"],
        global_avg_price=preprocessing_state["global_avg_price"],
    )

    y = engineered["Selling_Price"].astype(float)
    X = engineered.drop(columns=["Selling_Price"])
    X = encode_features(X)

    return X, y, preprocessing_state


def align_features(input_df: pd.DataFrame, feature_columns: Iterable[str]) -> pd.DataFrame:
    aligned = input_df.copy()
    for column in feature_columns:
        if column not in aligned.columns:
            aligned[column] = 0

    extra_columns = [column for column in aligned.columns if column not in feature_columns]
    if extra_columns:
        aligned = aligned.drop(columns=extra_columns)

    return aligned[list(feature_columns)]


def prepare_inference_features(
    input_df: pd.DataFrame,
    feature_columns: Iterable[str],
    preprocessing_state: dict,
    reference_year: int = REFERENCE_YEAR,
) -> pd.DataFrame:
    engineered = add_engineered_features(
        input_df,
        reference_year=reference_year,
        top_models=preprocessing_state.get("top_models"),
        brand_avg_price=preprocessing_state.get("brand_avg_price"),
        global_avg_price=preprocessing_state.get("global_avg_price"),
    )
    if "Selling_Price" in engineered.columns:
        engineered = engineered.drop(columns=["Selling_Price"])

    encoded = encode_features(engineered)
    return align_features(encoded, feature_columns)
