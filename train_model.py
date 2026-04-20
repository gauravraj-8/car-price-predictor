from __future__ import annotations

import json
import pickle
from pathlib import Path
from catboost import CatBoostRegressor
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from car_price_pipeline import REFERENCE_YEAR, prepare_training_features

DATA_PATH = Path("data/car_data.csv")
MODEL_DIR = Path("model")
MODEL_PATH = MODEL_DIR / "model.pkl"
METADATA_PATH = MODEL_DIR / "metadata.json"


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    raw_rows = len(df)

    df = df.drop_duplicates()
    rows_after_dedup = len(df)

    price_cap = float(df["Selling_Price"].quantile(0.95))
    df = df[df["Selling_Price"] < price_cap].copy()
    rows_after_outlier_filter = len(df)

    X, y_raw, preprocessing_state = prepare_training_features(
        df,
        reference_year=REFERENCE_YEAR,
    )
    y = np.log(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )


    cat_features = [
        X.columns.get_loc(col)
        for col in X.columns
        if col.startswith(("Brand", "Model", "Fuel", "Seller_Type", "Transmission"))
    ]
    model = CatBoostRegressor(
        iterations=3000,
        learning_rate=0.02,
        depth=8,
        l2_leaf_reg=5,
        loss_function='RMSE',
        random_seed=42,
        verbose=100
    )

    model.fit(
        X_train,
        y_train,
        cat_features=cat_features,
        eval_set=(X_test, y_test),
        early_stopping_rounds=200,
        verbose=100
    )

    log_predictions = model.predict(X_test)
    predictions = np.exp(log_predictions)
    y_test_original = np.exp(y_test)

    r2 = float(r2_score(y_test_original, predictions))
    mae = float(mean_absolute_error(y_test_original, predictions))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    with MODEL_PATH.open("wb") as model_file:
        pickle.dump(model, model_file)

    metadata = {
        "reference_year": REFERENCE_YEAR,
        "feature_columns": X.columns.tolist(),
        "metrics": {
            "r2_score": r2,
            "mae": mae,
        },
        "training": {
            "raw_dataset_rows": int(raw_rows),
            "rows_after_dedup": int(rows_after_dedup),
            "rows_after_outlier_filter": int(rows_after_outlier_filter),
            "feature_rows_after_cleaning": int(len(X)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "target_transform": "log",
            "selling_price_upper_bound_95pct": price_cap,
            "top_model_count": int(len(preprocessing_state["top_models"])),
        },
        "supported_inputs": {
            "brands": sorted(df["Brand"].dropna().unique().tolist()),
            "models": sorted(df["Model"].dropna().unique().tolist()),
            "fuel_types": sorted(df["Fuel"].dropna().unique().tolist()),
            "seller_types": sorted(df["Seller_Type"].dropna().unique().tolist()),
            "transmissions": sorted(df["Transmission"].dropna().unique().tolist()),
            "owners": sorted(df["Owner"].dropna().unique().tolist()),
        },
        "preprocessing_state": preprocessing_state,
    }

    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("Training complete")
    print(f"R2 Score: {r2:.4f}")
    print(f"MAE: {mae:.2f}")
    print(f"Saved model to: {MODEL_PATH}")
    print(f"Saved metadata to: {METADATA_PATH}")


if __name__ == "__main__":
    main()
