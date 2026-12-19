import json
import math
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = "amazon_delivery.csv"
MODEL_PATH = "best_model.pkl"
METRICS_PATH = "model_metrics.json"

CATEGORICAL_FEATURES = ["Vehicle", "Weather", "Traffic", "Area", "Category"]
NUMERIC_FEATURES = [
    "Agent_Age",
    "Agent_Rating",
    "Store_Latitude",
    "Store_Longitude",
    "Drop_Latitude",
    "Drop_Longitude",
    "Order_Month",
    "Order_Day",
    "Distance_km",
]
TARGET_COL = "Delivery_Time"


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return r * (2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a)))


def clean_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()

    # Strip whitespace and normalize string 'NaN' to actual NaN
    for col in CATEGORICAL_FEATURES:
        data[col] = data[col].astype(str).str.strip()
        data[col] = data[col].replace({"NaN": np.nan, "nan": np.nan, "": np.nan})

    # Parse dates and engineer calendar features
    order_dt = pd.to_datetime(data["Order_Date"], errors="coerce")
    data["Order_Month"] = order_dt.dt.month
    data["Order_Day"] = order_dt.dt.day

    # Distance feature
    data["Distance_km"] = haversine_km(
        data["Store_Latitude"].astype(float),
        data["Store_Longitude"].astype(float),
        data["Drop_Latitude"].astype(float),
        data["Drop_Longitude"].astype(float),
    )

    # Drop rows with missing target or invalid categorical values
    data = data.dropna(subset=[TARGET_COL] + CATEGORICAL_FEATURES)
    return data


def build_preprocessor() -> ColumnTransformer:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )


def main():
    print(f"Loading dataset from {DATA_PATH}...")
    raw_df = pd.read_csv(DATA_PATH)
    df = clean_and_engineer(raw_df)
    print(f"Rows after cleaning: {len(df)} (dropped {len(raw_df) - len(df)})")

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET_COL].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Ridge Regression": Ridge(alpha=1.0),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=150, learning_rate=0.08, max_depth=5, random_state=42
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, max_depth=14, min_samples_leaf=5, random_state=42, n_jobs=-1
        ),
    }

    results = {}
    best_name = None
    best_r2 = -math.inf
    best_pipeline = None

    for name, regressor in models.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", regressor),
            ]
        )
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        r2 = float(r2_score(y_test, preds))
        results[name] = {"MAE": round(mae, 4), "RMSE": round(rmse, 4), "R2": round(r2, 4)}
        print(f"{name:22s} | MAE: {mae:.4f} | RMSE: {rmse:.4f} | R2: {r2:.4f}")

        if r2 > best_r2:
            best_r2 = r2
            best_name = name
            best_pipeline = pipe

    print(f"\nBest model: {best_name} (R2={best_r2:.4f})")
    joblib.dump(best_pipeline, MODEL_PATH)
    print(f"Saved pipeline + model to {MODEL_PATH}")

    summary = {
        "best_model": best_name,
        "dataset_rows_raw": int(len(raw_df)),
        "dataset_rows_clean": int(len(df)),
        "metrics": results,
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved metrics summary to {METRICS_PATH}")


if __name__ == "__main__":
    main()
